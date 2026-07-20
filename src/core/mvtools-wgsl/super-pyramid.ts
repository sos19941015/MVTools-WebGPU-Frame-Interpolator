// SPDX-License-Identifier: GPL-2.0-or-later
// WGSL translation of MVTools Super(pel=1, rfilter=2)'s integer pyramid.

import { getMvtLqSuperLayout, type MVTSuperLevelLayout } from './mvt-lq-profile';

const RGB_TO_YUV420_SHADER = `
@group(0) @binding(0) var rgba: texture_2d<f32>;
@group(0) @binding(1) var yPlane: texture_storage_2d<r32uint, write>;
@group(0) @binding(2) var uPlane: texture_storage_2d<r32uint, write>;
@group(0) @binding(3) var vPlane: texture_storage_2d<r32uint, write>;

fn rgb8(position: vec2<i32>) -> vec3<i32> {
  let size = vec2<i32>(textureDimensions(rgba));
  let value = textureLoad(rgba, clamp(position, vec2<i32>(0), size - 1), 0).rgb;
  return vec3<i32>(round(clamp(value, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0));
}

fn y8(rgb: vec3<i32>) -> u32 {
  return u32(clamp((54 * rgb.r + 183 * rgb.g + 19 * rgb.b + 128) >> 8, 0, 255));
}

fn u8(rgb: vec3<i32>) -> i32 {
  return clamp((-29 * rgb.r - 99 * rgb.g + 128 * rgb.b + 32896) >> 8, 0, 255);
}

fn v8(rgb: vec3<i32>) -> i32 {
  return clamp((128 * rgb.r - 116 * rgb.g - 12 * rgb.b + 32896) >> 8, 0, 255);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let ySize = textureDimensions(yPlane);
  if (id.x < ySize.x && id.y < ySize.y) {
    textureStore(yPlane, vec2<i32>(id.xy), vec4<u32>(y8(rgb8(vec2<i32>(id.xy))), 0, 0, 0));
  }

  let uvSize = textureDimensions(uPlane);
  if (id.x < uvSize.x && id.y < uvSize.y) {
    let origin = vec2<i32>(id.xy * 2u);
    let a = rgb8(origin);
    let b = rgb8(origin + vec2<i32>(1, 0));
    let c = rgb8(origin + vec2<i32>(0, 1));
    let d = rgb8(origin + vec2<i32>(1, 1));
    let u = (u8(a) + u8(b) + u8(c) + u8(d) + 2) >> 2;
    let v = (v8(a) + v8(b) + v8(c) + v8(d) + 2) >> 2;
    textureStore(uPlane, vec2<i32>(id.xy), vec4<u32>(u32(u), 0, 0, 0));
    textureStore(vPlane, vec2<i32>(id.xy), vec4<u32>(u32(v), 0, 0, 0));
  }
}
`;

const REDUCE_VERTICAL_SHADER = `
@group(0) @binding(0) var source: texture_2d<u32>;
@group(0) @binding(1) var destination: texture_storage_2d<r32uint, write>;

fn value(position: vec2<i32>) -> u32 {
  let size = vec2<i32>(textureDimensions(source));
  return textureLoad(source, clamp(position, vec2<i32>(0), size - 1), 0).r;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(destination);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let x = i32(id.x);
  let y = i32(id.y);
  let sourceY = y * 2;
  var result: u32;
  if (id.y == 0u || id.y + 1u == size.y) {
    result = (value(vec2<i32>(x, sourceY)) + value(vec2<i32>(x, sourceY + 1)) + 1u) >> 1u;
  } else {
    result = (
      value(vec2<i32>(x, sourceY - 1)) +
      (value(vec2<i32>(x, sourceY)) + value(vec2<i32>(x, sourceY + 1))) * 3u +
      value(vec2<i32>(x, sourceY + 2)) + 4u
    ) >> 3u;
  }
  textureStore(destination, vec2<i32>(id.xy), vec4<u32>(result, 0, 0, 0));
}
`;

const REDUCE_HORIZONTAL_SHADER = `
@group(0) @binding(0) var source: texture_2d<u32>;
@group(0) @binding(1) var destination: texture_storage_2d<r32uint, write>;

fn value(position: vec2<i32>) -> u32 {
  let size = vec2<i32>(textureDimensions(source));
  return textureLoad(source, clamp(position, vec2<i32>(0), size - 1), 0).r;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(destination);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let x = i32(id.x);
  let y = i32(id.y);
  let sourceX = x * 2;
  var result: u32;
  if (id.x == 0u || id.x + 1u == size.x) {
    result = (value(vec2<i32>(sourceX, y)) + value(vec2<i32>(sourceX + 1, y)) + 1u) >> 1u;
  } else {
    result = (
      value(vec2<i32>(sourceX - 1, y)) +
      (value(vec2<i32>(sourceX, y)) + value(vec2<i32>(sourceX + 1, y))) * 3u +
      value(vec2<i32>(sourceX + 2, y)) + 4u
    ) >> 3u;
  }
  textureStore(destination, vec2<i32>(id.xy), vec4<u32>(result, 0, 0, 0));
}
`;

const REDUCE_FUSED_SHADER = `
@group(0) @binding(0) var source: texture_2d<u32>;
@group(0) @binding(1) var destination: texture_storage_2d<r32uint, write>;

fn value(position: vec2<i32>) -> u32 {
  let size = vec2<i32>(textureDimensions(source));
  return textureLoad(source, clamp(position, vec2<i32>(0), size - 1), 0).r;
}

fn verticalValue(x: i32, y: i32, destinationHeight: i32) -> u32 {
  let sourceY = y * 2;
  if (y == 0 || y + 1 == destinationHeight) {
    return (value(vec2<i32>(x, sourceY)) + value(vec2<i32>(x, sourceY + 1)) + 1u) >> 1u;
  }
  return (
    value(vec2<i32>(x, sourceY - 1)) +
    (value(vec2<i32>(x, sourceY)) + value(vec2<i32>(x, sourceY + 1))) * 3u +
    value(vec2<i32>(x, sourceY + 2)) + 4u
  ) >> 3u;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(destination);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let x = i32(id.x);
  let y = i32(id.y);
  let sourceX = x * 2;
  let destinationHeight = i32(size.y);
  var result: u32;
  if (id.x == 0u || id.x + 1u == size.x) {
    result = (verticalValue(sourceX, y, destinationHeight) +
      verticalValue(sourceX + 1, y, destinationHeight) + 1u) >> 1u;
  } else {
    result = (
      verticalValue(sourceX - 1, y, destinationHeight) +
      (verticalValue(sourceX, y, destinationHeight) + verticalValue(sourceX + 1, y, destinationHeight)) * 3u +
      verticalValue(sourceX + 2, y, destinationHeight) + 4u
    ) >> 3u;
  }
  textureStore(destination, vec2<i32>(id.xy), vec4<u32>(result, 0, 0, 0));
}
`;

export interface MVTSuperLevel {
  layout: MVTSuperLevelLayout;
  y: GPUTexture;
  u: GPUTexture;
  v: GPUTexture;
}

interface ReductionStep {
  source: GPUTexture;
  destination: GPUTexture;
}

function createPlane(device: GPUDevice, width: number, height: number): GPUTexture {
  return device.createTexture({
    size: [Math.max(1, width), Math.max(1, height)],
    format: 'r32uint',
    usage: GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.STORAGE_BINDING |
      GPUTextureUsage.COPY_SRC,
  });
}

export class MVTSuperPyramid {
  public readonly levels: MVTSuperLevel[];
  private readonly convertPipeline: GPUComputePipeline;
  private readonly reducePipeline: GPUComputePipeline;
  private readonly reductions: ReductionStep[] = [];

  public constructor(private readonly device: GPUDevice, width: number, height: number) {
    const layouts = getMvtLqSuperLayout(width, height);
    this.levels = layouts.map(layout => ({
      layout,
      y: createPlane(device, layout.width, layout.height),
      u: createPlane(device, Math.floor(layout.width / 2), Math.floor(layout.height / 2)),
      v: createPlane(device, Math.floor(layout.width / 2), Math.floor(layout.height / 2)),
    }));

    this.convertPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: RGB_TO_YUV420_SHADER }), entryPoint: 'main' },
    });
    this.reducePipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: REDUCE_FUSED_SHADER }), entryPoint: 'main' },
    });

    for (let level = 1; level < this.levels.length; level++) {
      const source = this.levels[level - 1];
      const destination = this.levels[level];
      this.addReduction(source.y, destination.y, source.layout.width, destination.layout.height);
      this.addReduction(source.u, destination.u, Math.floor(source.layout.width / 2), Math.floor(destination.layout.height / 2));
      this.addReduction(source.v, destination.v, Math.floor(source.layout.width / 2), Math.floor(destination.layout.height / 2));
    }
  }

  private addReduction(source: GPUTexture, destination: GPUTexture, width: number, height: number): void {
    this.reductions.push({ source, destination });
  }

  public encode(encoder: GPUCommandEncoder, rgba: GPUTexture): void {
    const base = this.levels[0];
    const convert = encoder.beginComputePass();
    convert.setPipeline(this.convertPipeline);
    convert.setBindGroup(0, this.device.createBindGroup({
      layout: this.convertPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: rgba.createView() },
        { binding: 1, resource: base.y.createView() },
        { binding: 2, resource: base.u.createView() },
        { binding: 3, resource: base.v.createView() },
      ],
    }));
    convert.dispatchWorkgroups(Math.ceil(base.layout.width / 8), Math.ceil(base.layout.height / 8));
    convert.end();

    for (const reduction of this.reductions) {
      const destinationWidth = reduction.destination.width;
      const destinationHeight = reduction.destination.height;
      const reduce = encoder.beginComputePass();
      reduce.setPipeline(this.reducePipeline);
      reduce.setBindGroup(0, this.device.createBindGroup({
        layout: this.reducePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: reduction.source.createView() },
          { binding: 1, resource: reduction.destination.createView() },
        ],
      }));
      reduce.dispatchWorkgroups(Math.ceil(destinationWidth / 8), Math.ceil(destinationHeight / 8));
      reduce.end();
    }
  }

  public destroy(): void {
    for (const level of this.levels) {
      level.y.destroy();
      level.u.destroy();
      level.v.destroy();
    }
  }
}
