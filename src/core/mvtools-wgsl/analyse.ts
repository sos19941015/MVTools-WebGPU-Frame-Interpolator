// SPDX-License-Identifier: GPL-2.0-or-later
// Hierarchical Analyse orchestration for the fixed MVT_LQ profile.

import { MVT_LQ_PROFILE } from './mvt-lq-profile';
import { MVTLqCoarsestAnalyser } from './analyse-coarsest';
import type { MVTSuperLevel, MVTSuperPyramid } from './super-pyramid';
import { MVTLqSerialRefiner } from './analyse-serial-refine';
import { withOptionalSubgroupReduction } from './wgsl-reduction';

const ANALYSE_REFINEMENT_SHADER = `
struct Params {
  blockWidth: u32,
  blockHeight: u32,
  coarseBlockWidth: u32,
  coarseBlockHeight: u32,
  blockSize: u32,
  searchRadius: i32,
  lambda: u32,
  lsad: u32,
  penaltyNew: u32,
  penaltyZero: u32,
  searchMode: u32,
  padding: u32,
  sliceWidth: u32,
  useChroma: u32,
  _padding0: u32,
  _padding1: u32,
}

@group(0) @binding(0) var sourceY: texture_2d<u32>;
@group(0) @binding(1) var sourceU: texture_2d<u32>;
@group(0) @binding(2) var sourceV: texture_2d<u32>;
@group(0) @binding(3) var referenceY: texture_2d<u32>;
@group(0) @binding(4) var referenceU: texture_2d<u32>;
@group(0) @binding(5) var referenceV: texture_2d<u32>;
@group(0) @binding(6) var<storage, read> coarseVectors: array<vec4<i32>>;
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

fn loadClamped(texture: texture_2d<u32>, position: vec2<i32>) -> u32 {
  let size = vec2<i32>(textureDimensions(texture));
  return textureLoad(texture, clamp(position, vec2<i32>(0), size - 1), 0).r;
}

fn coarseAt(position: vec2<i32>) -> vec4<i32> {
  let safe = clamp(position, vec2<i32>(0), vec2<i32>(i32(params.coarseBlockWidth), i32(params.coarseBlockHeight)) - 1);
  return coarseVectors[u32(safe.y) * params.coarseBlockWidth + u32(safe.x)];
}

fn interpolatedPredictor(block: vec2<i32>) -> vec4<i32> {
  let i = min(block.x, i32(params.coarseBlockWidth * 2u) - 1);
  let j = min(block.y, i32(params.coarseBlockHeight * 2u) - 1);
  let offx = -1 + 2 * (i & 1);
  let offy = -1 + 2 * (j & 1);
  let center = vec2<i32>(i / 2, j / 2);
  var v1 = coarseAt(center);
  var v2 = v1;
  var v3 = v1;
  var v4 = v1;

  let edgeX = i == 0 || i >= i32(params.coarseBlockWidth * 2u) - 1;
  let edgeY = j == 0 || j >= i32(params.coarseBlockHeight * 2u) - 1;
  if (edgeX && !edgeY) {
    v3 = coarseAt(center + vec2<i32>(0, offy));
    v4 = v3;
  } else if (!edgeX && edgeY) {
    v3 = coarseAt(center + vec2<i32>(offx, 0));
    v4 = v3;
  } else if (!edgeX && !edgeY) {
    v2 = coarseAt(center + vec2<i32>(offx, 0));
    v3 = coarseAt(center + vec2<i32>(0, offy));
    v4 = coarseAt(center + vec2<i32>(offx, offy));
  }

  return vec4<i32>(
    (9 * v1.x + 3 * v2.x + 3 * v3.x + v4.x) >> 3,
    (9 * v1.y + 3 * v2.y + 3 * v3.y + v4.y) >> 3,
    (9 * v1.z + 3 * v2.z + 3 * v3.z + v4.z + 8) >> 4,
    0
  );
}

fn evaluateCandidate(
  candidate: vec2<i32>,
  origin: vec2<i32>,
  localIndex: u32,
  penalty: u32,
  directionValue: i32,
) {
  if (localIndex == 0u) { atomicStore(&totalSad, 0u); }
  workgroupBarrier();
  var sad = 0u;
  for (var pixel = localIndex; pixel < params.blockSize * params.blockSize; pixel += 256u) {
    let offset = vec2<i32>(i32(pixel % params.blockSize), i32(pixel / params.blockSize));
    let source = loadClamped(sourceY, origin + offset);
    let reference = loadClamped(referenceY, origin + candidate + offset);
    sad += select(reference - source, source - reference, source > reference);
  }

  let chromaSize = params.blockSize >> 1u;
  if (params.useChroma != 0u && localIndex < chromaSize * chromaSize) {
    let offset = vec2<i32>(i32(localIndex % chromaSize), i32(localIndex / chromaSize));
    let chromaOrigin = origin / 2;
    let chromaVector = candidate / 2;
    let sourceChromaU = loadClamped(sourceU, chromaOrigin + offset);
    let referenceChromaU = loadClamped(referenceU, chromaOrigin + chromaVector + offset);
    let sourceChromaV = loadClamped(sourceV, chromaOrigin + offset);
    let referenceChromaV = loadClamped(referenceV, chromaOrigin + chromaVector + offset);
    sad += select(referenceChromaU - sourceChromaU, sourceChromaU - referenceChromaU, sourceChromaU > referenceChromaU);
    sad += select(referenceChromaV - sourceChromaV, sourceChromaV - referenceChromaV, sourceChromaV > referenceChromaV);
  }

  atomicAdd(&totalSad, sad);
  workgroupBarrier();

  if (localIndex == 0u) {
    let rawSad = atomicLoad(&totalSad);
    let delta = candidate - predictor.xy;
    let distance = u32(delta.x * delta.x + delta.y * delta.y);
    let predictorSad = max(predictor.z, 0);
    let ratio = f32(params.lsad) / (f32(params.lsad) + f32(predictorSad >> 1));
    let adaptedLambda = u32(f32(params.lambda) * ratio * ratio);
    let motionCost = (adaptedLambda * distance) >> 8u;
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
  let origin = vec2<i32>(group.xy * params.blockSize);
  if (localIndex == 0u) {
    predictor = interpolatedPredictor(vec2<i32>(group.xy));
    bestVector = vec2<i32>(0);
    bestSad = 0xffffffffu;
    bestCost = 0xffffffffu;
  }
  workgroupBarrier();

  evaluateCandidate(vec2<i32>(0), origin, localIndex, params.penaltyZero, 0);
  evaluateCandidate(predictor.xy, origin, localIndex, 0u, 0);
  if (localIndex == 0u) { searchCenter = bestVector; }
  workgroupBarrier();

  if (params.searchMode == 0u) {
    // Coarse Analyse planes use MVTools' expanding-square exhaustive search.
    for (var radius = 1; radius <= params.searchRadius; radius++) {
      for (var offset = -radius + 1; offset < radius; offset++) {
        evaluateCandidate(searchCenter + vec2<i32>(offset, -radius), origin, localIndex, params.penaltyNew, 0);
        evaluateCandidate(searchCenter + vec2<i32>(offset, radius), origin, localIndex, params.penaltyNew, 0);
      }
      for (var offset = -radius + 1; offset < radius; offset++) {
        evaluateCandidate(searchCenter + vec2<i32>(-radius, offset), origin, localIndex, params.penaltyNew, 0);
        evaluateCandidate(searchCenter + vec2<i32>(radius, offset), origin, localIndex, params.penaltyNew, 0);
      }
      evaluateCandidate(searchCenter + vec2<i32>(-radius, -radius), origin, localIndex, params.penaltyNew, 0);
      evaluateCandidate(searchCenter + vec2<i32>(-radius, radius), origin, localIndex, params.penaltyNew, 0);
      evaluateCandidate(searchCenter + vec2<i32>(radius, -radius), origin, localIndex, params.penaltyNew, 0);
      evaluateCandidate(searchCenter + vec2<i32>(radius, radius), origin, localIndex, params.penaltyNew, 0);
    }
  } else {
    // Finest Analyse plane: MVTools logarithmic search with its directional
    // diamond continuation and diagonal probes, searchparam/pelsearch = 1.
    if (localIndex == 0u) { direction = 15; }
    workgroupBarrier();
    for (var iteration = 0; iteration < 64; iteration++) {
      if (localIndex == 0u) {
        lastDirection = direction;
        direction = 0;
        searchCenter = bestVector;
      }
      workgroupBarrier();
      let lastDirectionValue = workgroupUniformLoad(&lastDirection);
      if (lastDirectionValue == 0) { break; }

      if ((lastDirectionValue & 1) != 0) {
        evaluateCandidate(searchCenter + vec2<i32>(1, 0), origin, localIndex, params.penaltyNew, 1);
      }
      if ((lastDirectionValue & 2) != 0) {
        evaluateCandidate(searchCenter + vec2<i32>(-1, 0), origin, localIndex, params.penaltyNew, 2);
      }
      if ((lastDirectionValue & 4) != 0) {
        evaluateCandidate(searchCenter + vec2<i32>(0, 1), origin, localIndex, params.penaltyNew, 4);
      }
      if ((lastDirectionValue & 8) != 0) {
        evaluateCandidate(searchCenter + vec2<i32>(0, -1), origin, localIndex, params.penaltyNew, 8);
      }

      let directionValue = workgroupUniformLoad(&direction);
      if (directionValue != 0) {
        if (localIndex == 0u) {
          lastDirection = direction;
          searchCenter = bestVector;
        }
        workgroupBarrier();
        let nextLastDirection = workgroupUniformLoad(&lastDirection);
        if ((nextLastDirection & 3) != 0) {
          evaluateCandidate(searchCenter + vec2<i32>(0, 1), origin, localIndex, params.penaltyNew, 4);
          evaluateCandidate(searchCenter + vec2<i32>(0, -1), origin, localIndex, params.penaltyNew, 8);
        } else {
          evaluateCandidate(searchCenter + vec2<i32>(1, 0), origin, localIndex, params.penaltyNew, 1);
          evaluateCandidate(searchCenter + vec2<i32>(-1, 0), origin, localIndex, params.penaltyNew, 2);
        }
      } else {
        switch (lastDirectionValue) {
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

export interface MVTLqVectorLevel {
  sourceLevel: number;
  blockWidth: number;
  blockHeight: number;
  vectors: GPUBuffer;
}

interface RefinementStage extends MVTLqVectorLevel {
  params: GPUBuffer;
  globalPredictor: GPUBuffer;
  globalCounts: GPUBuffer;
  globalParams: GPUBuffer;
}

export class MVTLqAnalyser {
  public readonly levels: MVTLqVectorLevel[];
  private readonly coarsest: MVTLqCoarsestAnalyser;
  private readonly refinements: RefinementStage[] = [];
  private readonly refinementPipeline: GPUComputePipeline;
  private readonly serialRefiner: MVTLqSerialRefiner;

  public constructor(
    private readonly device: GPUDevice,
    superLevels: MVTSuperLevel[],
    private readonly sliceWidth = 0,
    useSubgroups = false,
    useChroma = true,
  ) {
    if (superLevels.length === 0) throw new Error('Analyse requires at least one Super level.');
    const coarsestSourceLevel = superLevels.length - 1;
    this.coarsest = new MVTLqCoarsestAnalyser(
      device, superLevels[coarsestSourceLevel], useSubgroups, useChroma,
    );
    this.refinementPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: withOptionalSubgroupReduction(ANALYSE_REFINEMENT_SHADER, useSubgroups) }), entryPoint: 'main' },
    });
    this.serialRefiner = new MVTLqSerialRefiner(device, useSubgroups);

    this.levels = new Array<MVTLqVectorLevel>(superLevels.length);
    this.levels[coarsestSourceLevel] = {
      sourceLevel: coarsestSourceLevel,
      blockWidth: this.coarsest.blockWidth,
      blockHeight: this.coarsest.blockHeight,
      vectors: this.coarsest.vectors,
    };

    for (let sourceLevel = coarsestSourceLevel - 1; sourceLevel >= 0; sourceLevel--) {
      const layout = superLevels[sourceLevel].layout;
      const coarse = this.levels[sourceLevel + 1];
      const vectors = device.createBuffer({
        size: layout.blockWidth * layout.blockHeight * 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const params = device.createBuffer({
        size: 64,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const globalPredictor = device.createBuffer({
        size: 8,
        usage: GPUBufferUsage.STORAGE,
      });
      const globalCounts = device.createBuffer({
        size: coarse.blockWidth * coarse.blockHeight * 8,
        usage: GPUBufferUsage.STORAGE,
      });
      const globalParams = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(globalParams, 0, new Uint32Array([coarse.blockWidth, coarse.blockHeight, 0, 0]));
      const values = new Uint32Array(16);
      values.set([
        layout.blockWidth,
        layout.blockHeight,
        coarse.blockWidth,
        coarse.blockHeight,
        MVT_LQ_PROFILE.analyse.blockSize,
        sourceLevel === 0 ? MVT_LQ_PROFILE.analyse.pelSearch : MVT_LQ_PROFILE.analyse.searchParam,
        MVT_LQ_PROFILE.analyse.lambda * (1 << sourceLevel),
        MVT_LQ_PROFILE.analyse.lsad,
        MVT_LQ_PROFILE.analyse.pnew,
        MVT_LQ_PROFILE.analyse.pzero,
        sourceLevel === 0 ? 1 : 0,
        Math.max(1, MVT_LQ_PROFILE.super.hpad >> sourceLevel),
        sliceWidth,
        useChroma ? 1 : 0,
        0,
        0,
      ]);
      device.queue.writeBuffer(params, 0, values);
      const stage = {
        sourceLevel,
        blockWidth: layout.blockWidth,
        blockHeight: layout.blockHeight,
        vectors,
        params,
        globalPredictor,
        globalCounts,
        globalParams,
      };
      this.refinements.push(stage);
      this.levels[sourceLevel] = stage;
    }
  }

  public encode(
    encoder: GPUCommandEncoder,
    source: MVTSuperPyramid,
    reference: MVTSuperPyramid,
    startLevel = 0,
  ): void {
    const coarsestLevel = this.levels.length - 1;
    this.coarsest.encode(
      encoder,
      source.levels[startLevel + coarsestLevel],
      reference.levels[startLevel + coarsestLevel],
    );

    for (const stage of this.refinements) {
      const level = stage.sourceLevel;
      const coarse = this.levels[level + 1];
      if (this.sliceWidth === 0) {
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.refinementPipeline);
        pass.setBindGroup(0, this.device.createBindGroup({
          layout: this.refinementPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: source.levels[startLevel + level].y.createView() },
            { binding: 1, resource: source.levels[startLevel + level].u.createView() },
            { binding: 2, resource: source.levels[startLevel + level].v.createView() },
            { binding: 3, resource: reference.levels[startLevel + level].y.createView() },
            { binding: 4, resource: reference.levels[startLevel + level].u.createView() },
            { binding: 5, resource: reference.levels[startLevel + level].v.createView() },
            { binding: 6, resource: { buffer: coarse.vectors } },
            { binding: 7, resource: { buffer: stage.vectors } },
            { binding: 8, resource: { buffer: stage.params } },
          ],
        }));
        pass.dispatchWorkgroups(stage.blockWidth, stage.blockHeight);
        pass.end();
      }
      this.serialRefiner.encode(
        encoder,
        source.levels[startLevel + level],
        reference.levels[startLevel + level],
        coarse.vectors,
        stage.vectors,
        stage.params,
        stage.globalPredictor,
        stage.globalCounts,
        stage.globalParams,
        this.sliceWidth,
        stage.blockWidth,
        stage.blockHeight,
      );
    }
  }

  public get finest(): MVTLqVectorLevel {
    return this.levels[0];
  }

  public destroy(): void {
    this.coarsest.destroy();
    for (const stage of this.refinements) {
      stage.vectors.destroy();
      stage.params.destroy();
      stage.globalPredictor.destroy();
      stage.globalCounts.destroy();
      stage.globalParams.destroy();
    }
  }
}
