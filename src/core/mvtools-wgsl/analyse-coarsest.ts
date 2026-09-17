// SPDX-License-Identifier: GPL-2.0-or-later
// Coarsest-plane exhaustive stage of MVTools Analyse for the fixed MVT_LQ profile.

import { MVT_LQ_PROFILE } from './mvt-lq-profile';
import type { MVTSuperLevel } from './super-pyramid';
import { withOptionalSubgroupReduction } from './wgsl-reduction';

const ANALYSE_COARSEST_SHADER = `
struct Params {
  blockWidth: u32,
  blockHeight: u32,
  blockSize: u32,
  searchRadius: i32,
  lambda: u32,
  penaltyNew: u32,
  penaltyZero: u32,
  padding: u32,
  useChroma: u32,
  _padding0: u32,
  _padding1: u32,
  _padding2: u32,
}

@group(0) @binding(0) var sourceY: texture_2d<u32>;
@group(0) @binding(1) var sourceU: texture_2d<u32>;
@group(0) @binding(2) var sourceV: texture_2d<u32>;
@group(0) @binding(3) var referenceY: texture_2d<u32>;
@group(0) @binding(4) var referenceU: texture_2d<u32>;
@group(0) @binding(5) var referenceV: texture_2d<u32>;
@group(0) @binding(6) var<storage, read_write> vectors: array<vec4<i32>>;
@group(0) @binding(7) var<uniform> params: Params;

var<workgroup> totalSad: atomic<u32>;
var<workgroup> bestVector: vec2<i32>;
var<workgroup> bestSad: u32;
var<workgroup> bestCost: u32;

fn loadClamped(texture: texture_2d<u32>, position: vec2<i32>) -> u32 {
  let size = vec2<i32>(textureDimensions(texture));
  return textureLoad(texture, clamp(position, vec2<i32>(0), size - 1), 0).r;
}

fn isVectorOk(candidate: vec2<i32>, origin: vec2<i32>) -> bool {
  let size = vec2<i32>(textureDimensions(referenceY));
  let padding = i32(params.padding);
  let blockSize = i32(params.blockSize);
  return all(candidate >= -origin - vec2<i32>(padding)) &&
    all(candidate <= size - origin - vec2<i32>(blockSize) + vec2<i32>(padding - 1));
}

fn evaluateCandidate(
  candidate: vec2<i32>,
  origin: vec2<i32>,
  localIndex: u32,
  penalty: u32,
) {
  let valid = isVectorOk(candidate, origin);
  if (localIndex == 0u) { atomicStore(&totalSad, 0u); }
  workgroupBarrier();
  var sad = 0u;
  let blockSize = i32(params.blockSize);
  for (var pixel = localIndex; pixel < params.blockSize * params.blockSize; pixel += 256u) {
    let offset = vec2<i32>(i32(pixel % params.blockSize), i32(pixel / params.blockSize));
    let source = loadClamped(sourceY, origin + offset);
    let reference = loadClamped(referenceY, origin + candidate + offset);
    sad += select(reference - source, source - reference, source > reference);
  }

  let chromaSize = params.blockSize >> 1u;
  if (params.useChroma != 0u && localIndex < chromaSize * chromaSize) {
    let chromaOffset = vec2<i32>(i32(localIndex % chromaSize), i32(localIndex / chromaSize));
    let chromaOrigin = origin / 2;
    let chromaVector = candidate / 2;
    let sourceChromaU = loadClamped(sourceU, chromaOrigin + chromaOffset);
    let referenceChromaU = loadClamped(referenceU, chromaOrigin + chromaVector + chromaOffset);
    let sourceChromaV = loadClamped(sourceV, chromaOrigin + chromaOffset);
    let referenceChromaV = loadClamped(referenceV, chromaOrigin + chromaVector + chromaOffset);
    sad += select(referenceChromaU - sourceChromaU, sourceChromaU - referenceChromaU, sourceChromaU > referenceChromaU);
    sad += select(referenceChromaV - sourceChromaV, sourceChromaV - referenceChromaV, sourceChromaV > referenceChromaV);
  }

  atomicAdd(&totalSad, sad);
  workgroupBarrier();

  if (localIndex == 0u) {
    let rawSad = atomicLoad(&totalSad);
    let distance = u32(candidate.x * candidate.x + candidate.y * candidate.y);
    let motionCost = (params.lambda * distance) >> 8u;
    let cost = rawSad + ((penalty * rawSad) >> 8u) + motionCost;
    if (valid && cost < bestCost) {
      bestVector = candidate;
      bestSad = rawSad;
      bestCost = cost;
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
  let origin = vec2<i32>(group.xy * params.blockSize);
  if (localIndex == 0u) {
    bestSad = 0xffffffffu;
    bestCost = 0xffffffffu;
  }
  workgroupBarrier();
  evaluateCandidate(vec2<i32>(0), origin, localIndex, params.penaltyZero);
  // At the coarsest level PseudoEPZ's global/default predictor is zero. It is
  // tested without pzero before the expanding-square search begins.
  evaluateCandidate(vec2<i32>(0), origin, localIndex, 0u);

  // MVTools exhaustive search visits expanding square sides before corners.
  for (var radius = 1; radius <= params.searchRadius; radius++) {
    for (var offset = -radius + 1; offset < radius; offset++) {
      evaluateCandidate(vec2<i32>(offset, -radius), origin, localIndex, params.penaltyNew);
      evaluateCandidate(vec2<i32>(offset, radius), origin, localIndex, params.penaltyNew);
    }
    for (var offset = -radius + 1; offset < radius; offset++) {
      evaluateCandidate(vec2<i32>(-radius, offset), origin, localIndex, params.penaltyNew);
      evaluateCandidate(vec2<i32>(radius, offset), origin, localIndex, params.penaltyNew);
    }
    evaluateCandidate(vec2<i32>(-radius, -radius), origin, localIndex, params.penaltyNew);
    evaluateCandidate(vec2<i32>(-radius, radius), origin, localIndex, params.penaltyNew);
    evaluateCandidate(vec2<i32>(radius, -radius), origin, localIndex, params.penaltyNew);
    evaluateCandidate(vec2<i32>(radius, radius), origin, localIndex, params.penaltyNew);
  }

  if (localIndex == 0u) {
    let index = group.y * params.blockWidth + group.x;
    vectors[index] = vec4<i32>(bestVector, i32(bestSad), i32(bestCost));
  }
}
`;

export class MVTLqCoarsestAnalyser {
  public readonly vectors: GPUBuffer;
  public readonly blockWidth: number;
  public readonly blockHeight: number;
  private readonly pipeline: GPUComputePipeline;
  private readonly params: GPUBuffer;

  public constructor(
    private readonly device: GPUDevice,
    level: MVTSuperLevel,
    useSubgroups = false,
    useChroma = true,
  ) {
    this.blockWidth = level.layout.blockWidth;
    this.blockHeight = level.layout.blockHeight;
    this.vectors = device.createBuffer({
      size: this.blockWidth * this.blockHeight * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.params = device.createBuffer({
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const values = new Uint32Array(12);
    values.set([
      this.blockWidth,
      this.blockHeight,
      MVT_LQ_PROFILE.analyse.blockSize,
      MVT_LQ_PROFILE.analyse.searchParam,
      MVT_LQ_PROFILE.analyse.lambda,
      MVT_LQ_PROFILE.analyse.pnew,
      MVT_LQ_PROFILE.analyse.pzero,
      Math.max(1, MVT_LQ_PROFILE.super.hpad >> level.layout.level),
      useChroma ? 1 : 0,
    ]);
    device.queue.writeBuffer(this.params, 0, values);
    this.pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: withOptionalSubgroupReduction(ANALYSE_COARSEST_SHADER, useSubgroups) }), entryPoint: 'main' },
    });
  }

  public encode(encoder: GPUCommandEncoder, source: MVTSuperLevel, reference: MVTSuperLevel): void {
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: source.y.createView() },
        { binding: 1, resource: source.u.createView() },
        { binding: 2, resource: source.v.createView() },
        { binding: 3, resource: reference.y.createView() },
        { binding: 4, resource: reference.u.createView() },
        { binding: 5, resource: reference.v.createView() },
        { binding: 6, resource: { buffer: this.vectors } },
        { binding: 7, resource: { buffer: this.params } },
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
