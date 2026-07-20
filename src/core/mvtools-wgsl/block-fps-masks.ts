// SPDX-License-Identifier: GPL-2.0-or-later
// Exact small-grid occlusion masks used by MVT_LQ BlockFPS mode 3.

import { MVT_LQ_PROFILE } from './mvt-lq-profile';

const OCCLUSION_MASK_SHADER = `
struct Params {
  blockWidth: u32,
  blockHeight: u32,
  time256: u32,
  isBackward: u32,
  blockStepX: u32,
  blockStepY: u32,
  pel: u32,
  ml: u32,
}

@group(0) @binding(0) var<storage, read> vectors: array<vec4<i32>>;
@group(0) @binding(1) var<storage, read_write> mask: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> sceneCount: atomic<u32>;

fn maskValue(occlusion: i32, step: u32) -> u32 {
  // uint8_t(min(255 * occlusion * 80 / (ml * step * pel), 255))
  return min((255u * u32(occlusion) * 80u) / (params.ml * step * params.pel), 255u);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= params.blockWidth || id.y >= params.blockHeight) { return; }
  let index = id.y * params.blockWidth + id.x;
  let vector = vectors[index].xy;
  if (vectors[index].z > 2400) { atomicAdd(&sceneCount, 1u); }

  if (id.x + 1u < params.blockWidth) {
    let occlusion = vector.x - vectors[index + 1u].x;
    if (occlusion > 0) {
      let time4096 = i32(params.time256 * 16u / (params.blockStepX * params.pel));
      let span = occlusion * time4096 / 4096;
      var first = i32(id.x);
      var last = min(i32(id.x + 1u) - span, i32(params.blockWidth) - 1);
      if (params.isBackward != 0u) {
        first = max(0, i32(id.x + 1u) - span);
        last = i32(id.x + 1u);
      }
      for (var x = first; x <= last; x++) {
        atomicMax(&mask[id.y * params.blockWidth + u32(x)], maskValue(occlusion, params.blockStepX));
      }
    }
  }

  if (id.y + 1u < params.blockHeight) {
    let occlusion = vector.y - vectors[index + params.blockWidth].y;
    if (occlusion > 0) {
      let time4096 = i32(params.time256 * 16u / (params.blockStepY * params.pel));
      let span = occlusion * time4096 / 4096;
      var first = i32(id.y);
      var last = min(i32(id.y + 1u) - span, i32(params.blockHeight) - 1);
      if (params.isBackward != 0u) {
        first = max(0, i32(id.y + 1u) - span);
        last = i32(id.y + 1u);
      }
      for (var y = first; y <= last; y++) {
        atomicMax(&mask[u32(y) * params.blockWidth + id.x], maskValue(occlusion, params.blockStepY));
      }
    }
  }
}
`;

export class MVTLqBlockFpsOcclusionMask {
  public readonly buffer: GPUBuffer;
  public readonly sceneCount: GPUBuffer;
  private readonly params: GPUBuffer;
  private readonly pipeline: GPUComputePipeline;

  public constructor(
    private readonly device: GPUDevice,
    public readonly blockWidth: number,
    public readonly blockHeight: number,
  ) {
    this.buffer = device.createBuffer({
      size: blockWidth * blockHeight * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.params = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sceneCount = device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: OCCLUSION_MASK_SHADER }), entryPoint: 'main' },
    });
  }

  public encode(encoder: GPUCommandEncoder, vectors: GPUBuffer, time256: number, isBackward: boolean): void {
    encoder.clearBuffer(this.buffer);
    encoder.clearBuffer(this.sceneCount);
    this.device.queue.writeBuffer(this.params, 0, new Uint32Array([
      this.blockWidth,
      this.blockHeight,
      time256,
      isBackward ? 1 : 0,
      MVT_LQ_PROFILE.recalculate.blockSize,
      MVT_LQ_PROFILE.recalculate.blockSize,
      MVT_LQ_PROFILE.super.pel,
      MVT_LQ_PROFILE.blockFps.ml,
    ]));
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: vectors } },
        { binding: 1, resource: { buffer: this.buffer } },
        { binding: 2, resource: { buffer: this.params } },
        { binding: 3, resource: { buffer: this.sceneCount } },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(this.blockWidth / 8), Math.ceil(this.blockHeight / 8));
    pass.end();
  }

  public destroy(): void {
    this.buffer.destroy();
    this.params.destroy();
    this.sceneCount.destroy();
  }
}
