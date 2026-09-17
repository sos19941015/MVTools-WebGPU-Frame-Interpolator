// SPDX-License-Identifier: GPL-2.0-or-later
// Fixed MVT_LQ Recalculate: 32x32 Analyse vectors refined onto a 16x16 grid.

import { MVT_LQ_PROFILE } from './mvt-lq-profile';
import type { MVTLqVectorLevel } from './analyse';
import type { MVTSuperPyramid } from './super-pyramid';
import { withOptionalSubgroupReduction } from './wgsl-reduction';

const RECALCULATE_SHADER = `
struct Params {
  blockWidth: u32,
  blockHeight: u32,
  oldBlockWidth: u32,
  oldBlockHeight: u32,
  thresholdSad: u32,
  lambda: u32,
  penaltyNew: u32,
  useChroma: u32,
}

@group(0) @binding(0) var sourceY: texture_2d<u32>;
@group(0) @binding(1) var sourceU: texture_2d<u32>;
@group(0) @binding(2) var sourceV: texture_2d<u32>;
@group(0) @binding(3) var referenceY: texture_2d<u32>;
@group(0) @binding(4) var referenceU: texture_2d<u32>;
@group(0) @binding(5) var referenceV: texture_2d<u32>;
@group(0) @binding(6) var<storage, read> oldVectors: array<vec4<i32>>;
@group(0) @binding(7) var<storage, read_write> vectors: array<vec4<i32>>;
@group(0) @binding(8) var<uniform> params: Params;

var<workgroup> totalSad: atomic<u32>;
var<workgroup> predictor: vec4<i32>;
var<workgroup> bestVector: vec2<i32>;
var<workgroup> bestSad: u32;
var<workgroup> bestCost: u32;
var<workgroup> searchCenter: vec2<i32>;
var<workgroup> direction: i32;
var<workgroup> lastDirection: i32;
var<workgroup> needsRefine: u32;

fn loadClamped(texture: texture_2d<u32>, position: vec2<i32>) -> u32 {
  let size = vec2<i32>(textureDimensions(texture));
  return textureLoad(texture, clamp(position, vec2<i32>(0), size - 1), 0).r;
}

fn oldAt(position: vec2<i32>) -> vec4<i32> {
  let safe = clamp(position, vec2<i32>(0), vec2<i32>(i32(params.oldBlockWidth), i32(params.oldBlockHeight)) - 1);
  return oldVectors[u32(safe.y) * params.oldBlockWidth + u32(safe.x)];
}

fn interpolatedPredictor(block: vec2<i32>) -> vec4<i32> {
  let center = block * 16 + vec2<i32>(8);
  var oldBlock = (center - vec2<i32>(16)) / 32;
  let delta = max(vec2<i32>(0), center - (vec2<i32>(16) + oldBlock * 32));
  oldBlock = clamp(oldBlock, vec2<i32>(0), vec2<i32>(i32(params.oldBlockWidth), i32(params.oldBlockHeight)) - 1);
  let nextBlock = min(oldBlock + vec2<i32>(1), vec2<i32>(i32(params.oldBlockWidth), i32(params.oldBlockHeight)) - 1);
  let old1 = oldAt(oldBlock);
  let old2 = oldAt(vec2<i32>(nextBlock.x, oldBlock.y));
  let old3 = oldAt(vec2<i32>(oldBlock.x, nextBlock.y));
  let old4 = oldAt(nextBlock);
  let row1 = old1 * 32 + delta.x * (old2 - old1);
  let row2 = old3 * 32 + delta.x * (old4 - old3);
  let value = (row1 + delta.y * (row2 - row1) / 32) / 32;
  // Recalculate normalizes the old 32x32 SAD to the new 16x16 area.
  return vec4<i32>(value.xy, value.z / 4, 0);
}

fn evaluateCandidate(candidate: vec2<i32>, origin: vec2<i32>, localIndex: u32, penalty: u32, directionValue: i32) {
  if (localIndex == 0u) { atomicStore(&totalSad, 0u); }
  workgroupBarrier();
  let offset = vec2<i32>(i32(localIndex & 15u), i32(localIndex >> 4u));
  let source = loadClamped(sourceY, origin + offset);
  let reference = loadClamped(referenceY, origin + candidate + offset);
  var sad = select(reference - source, source - reference, source > reference);

  if (params.useChroma != 0u && localIndex < 64u) {
    let chromaOffset = vec2<i32>(i32(localIndex & 7u), i32(localIndex >> 3u));
    let chromaOrigin = origin / 2;
    let chromaVector = candidate / 2;
    let sourceUValue = loadClamped(sourceU, chromaOrigin + chromaOffset);
    let referenceUValue = loadClamped(referenceU, chromaOrigin + chromaVector + chromaOffset);
    let sourceVValue = loadClamped(sourceV, chromaOrigin + chromaOffset);
    let referenceVValue = loadClamped(referenceV, chromaOrigin + chromaVector + chromaOffset);
    sad += select(referenceUValue - sourceUValue, sourceUValue - referenceUValue, sourceUValue > referenceUValue);
    sad += select(referenceVValue - sourceVValue, sourceVValue - referenceVValue, sourceVValue > referenceVValue);
  }

  atomicAdd(&totalSad, sad);
  workgroupBarrier();

  if (localIndex == 0u) {
    let rawSad = atomicLoad(&totalSad);
    let delta = candidate - predictor.xy;
    let distance = u32(delta.x * delta.x + delta.y * delta.y);
    let motionCost = (params.lambda * distance) >> 8u;
    let cost = rawSad + ((penalty * rawSad) >> 8u) + motionCost;
    if (cost < bestCost) {
      bestVector = candidate;
      bestSad = rawSad;
      bestCost = cost;
      if (directionValue != 0) { direction = directionValue; }
    }
  }
  workgroupBarrier();
}

@compute @workgroup_size(16, 16)
fn main(
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_index) localIndex: u32,
  // SUBGROUP_PARAMETER
) {
  // SUBGROUP_ASSIGN
  if (group.x >= params.blockWidth || group.y >= params.blockHeight) { return; }
  let origin = vec2<i32>(group.xy * 16u);
  if (localIndex == 0u) {
    predictor = interpolatedPredictor(vec2<i32>(group.xy));
    bestVector = predictor.xy;
    bestSad = 0xffffffffu;
    bestCost = 0xffffffffu;
    needsRefine = 0u;
  }
  workgroupBarrier();
  evaluateCandidate(predictor.xy, origin, localIndex, 0u, 0);
  if (localIndex == 0u) {
    needsRefine = select(0u, 1u, bestSad > params.thresholdSad);
    direction = 15;
  }
  workgroupBarrier();

  if (workgroupUniformLoad(&needsRefine) != 0u) {
    for (var iteration = 0; iteration < 64; iteration++) {
      if (localIndex == 0u) {
        lastDirection = direction;
        direction = 0;
        searchCenter = bestVector;
      }
      workgroupBarrier();
      let previous = workgroupUniformLoad(&lastDirection);
      if (previous == 0) { break; }
      if ((previous & 1) != 0) { evaluateCandidate(searchCenter + vec2<i32>(1, 0), origin, localIndex, params.penaltyNew, 1); }
      if ((previous & 2) != 0) { evaluateCandidate(searchCenter + vec2<i32>(-1, 0), origin, localIndex, params.penaltyNew, 2); }
      if ((previous & 4) != 0) { evaluateCandidate(searchCenter + vec2<i32>(0, 1), origin, localIndex, params.penaltyNew, 4); }
      if ((previous & 8) != 0) { evaluateCandidate(searchCenter + vec2<i32>(0, -1), origin, localIndex, params.penaltyNew, 8); }

      let moved = workgroupUniformLoad(&direction);
      if (moved != 0) {
        if (localIndex == 0u) {
          lastDirection = direction;
          searchCenter = bestVector;
        }
        workgroupBarrier();
        let axis = workgroupUniformLoad(&lastDirection);
        if ((axis & 3) != 0) {
          evaluateCandidate(searchCenter + vec2<i32>(0, 1), origin, localIndex, params.penaltyNew, 4);
          evaluateCandidate(searchCenter + vec2<i32>(0, -1), origin, localIndex, params.penaltyNew, 8);
        } else {
          evaluateCandidate(searchCenter + vec2<i32>(1, 0), origin, localIndex, params.penaltyNew, 1);
          evaluateCandidate(searchCenter + vec2<i32>(-1, 0), origin, localIndex, params.penaltyNew, 2);
        }
      } else {
        switch (previous) {
          case 1: {
            evaluateCandidate(searchCenter + vec2<i32>(1, 1), origin, localIndex, params.penaltyNew, 5);
            evaluateCandidate(searchCenter + vec2<i32>(1, -1), origin, localIndex, params.penaltyNew, 9);
          }
          case 2: {
            evaluateCandidate(searchCenter + vec2<i32>(-1, 1), origin, localIndex, params.penaltyNew, 6);
            evaluateCandidate(searchCenter + vec2<i32>(-1, -1), origin, localIndex, params.penaltyNew, 10);
          }
          case 4: {
            evaluateCandidate(searchCenter + vec2<i32>(1, 1), origin, localIndex, params.penaltyNew, 5);
            evaluateCandidate(searchCenter + vec2<i32>(-1, 1), origin, localIndex, params.penaltyNew, 6);
          }
          case 8: {
            evaluateCandidate(searchCenter + vec2<i32>(1, -1), origin, localIndex, params.penaltyNew, 9);
            evaluateCandidate(searchCenter + vec2<i32>(-1, -1), origin, localIndex, params.penaltyNew, 10);
          }
          default: {
            evaluateCandidate(searchCenter + vec2<i32>(1, 1), origin, localIndex, params.penaltyNew, 5);
            evaluateCandidate(searchCenter + vec2<i32>(-1, 1), origin, localIndex, params.penaltyNew, 6);
            evaluateCandidate(searchCenter + vec2<i32>(1, -1), origin, localIndex, params.penaltyNew, 9);
            evaluateCandidate(searchCenter + vec2<i32>(-1, -1), origin, localIndex, params.penaltyNew, 10);
          }
        }
      }
      workgroupBarrier();
    }
  }

  if (localIndex == 0u) {
    vectors[group.y * params.blockWidth + group.x] = vec4<i32>(bestVector, i32(bestSad), i32(bestCost));
  }
}
`;

export class MVTLqRecalculator {
  public readonly blockWidth: number;
  public readonly blockHeight: number;
  public readonly vectors: GPUBuffer;
  private readonly pipeline: GPUComputePipeline;
  private readonly params: GPUBuffer;

  public constructor(
    private readonly device: GPUDevice,
    width: number,
    height: number,
    useSubgroups = false,
    private readonly useChroma = true,
  ) {
    this.blockWidth = Math.floor(width / MVT_LQ_PROFILE.recalculate.blockSize);
    this.blockHeight = Math.floor(height / MVT_LQ_PROFILE.recalculate.blockSize);
    this.pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: withOptionalSubgroupReduction(RECALCULATE_SHADER, useSubgroups) }), entryPoint: 'main' },
    });
    this.vectors = device.createBuffer({
      size: this.blockWidth * this.blockHeight * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.params = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  public encode(
    encoder: GPUCommandEncoder,
    source: MVTSuperPyramid,
    reference: MVTSuperPyramid,
    old: MVTLqVectorLevel,
    sourceLevel = 0,
  ): void {
    // thsad=200 is scaled from 8x8 to 16x16 and includes both 4:2:0 chroma planes.
    const effectiveThresholdSad = MVT_LQ_PROFILE.recalculate.thsad * (this.useChroma ? 6 : 4);
    this.device.queue.writeBuffer(this.params, 0, new Uint32Array([
      this.blockWidth,
      this.blockHeight,
      old.blockWidth,
      old.blockHeight,
      effectiveThresholdSad,
      MVT_LQ_PROFILE.recalculate.lambda,
      MVT_LQ_PROFILE.recalculate.pnew,
      this.useChroma ? 1 : 0,
    ]));
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: source.levels[sourceLevel].y.createView() },
        { binding: 1, resource: source.levels[sourceLevel].u.createView() },
        { binding: 2, resource: source.levels[sourceLevel].v.createView() },
        { binding: 3, resource: reference.levels[sourceLevel].y.createView() },
        { binding: 4, resource: reference.levels[sourceLevel].u.createView() },
        { binding: 5, resource: reference.levels[sourceLevel].v.createView() },
        { binding: 6, resource: { buffer: old.vectors } },
        { binding: 7, resource: { buffer: this.vectors } },
        { binding: 8, resource: { buffer: this.params } },
      ],
    }));
    pass.dispatchWorkgroups(this.blockWidth, this.blockHeight);
    pass.end();
  }

  public destroy(): void {
    this.vectors.destroy();
    this.params.destroy();
  }
}
