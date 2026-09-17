// SPDX-License-Identifier: GPL-2.0-or-later
// Experimental WebGPU implementation of the Dense Inverse Search stages.
// Algorithm reference: Kroeger et al., Fast Optical Flow using Dense Inverse Search (ECCV 2016).

const LUMA_SHADER = `
@group(0) @binding(0) var linearSampler: sampler;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var output: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(output);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
  let rgb = textureSampleLevel(source, linearSampler, uv, 0.0).rgb;
  textureStore(output, vec2<i32>(id.xy), vec4<f32>(dot(rgb, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 0.0, 1.0));
}`;

const GRADIENT_SHADER = `
@group(0) @binding(0) var luma: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(output);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let p = vec2<i32>(id.xy);
  let maxp = vec2<i32>(size) - 1;
  let left = textureLoad(luma, clamp(p + vec2<i32>(-1, 0), vec2<i32>(0), maxp), 0).r;
  let right = textureLoad(luma, clamp(p + vec2<i32>(1, 0), vec2<i32>(0), maxp), 0).r;
  let up = textureLoad(luma, clamp(p + vec2<i32>(0, -1), vec2<i32>(0), maxp), 0).r;
  let down = textureLoad(luma, clamp(p + vec2<i32>(0, 1), vec2<i32>(0), maxp), 0).r;
  textureStore(output, p, vec4<f32>((right - left) * 0.5, (down - up) * 0.5, 0.0, 1.0));
}`;

const COARSE_SEARCH_SHADER = `
@group(0) @binding(0) var linearSampler: sampler;
@group(0) @binding(1) var previousLuma: texture_2d<f32>;
@group(0) @binding(2) var nextLuma: texture_2d<f32>;
@group(0) @binding(3) var output: texture_storage_2d<rgba16float, write>;

fn sampleNext(p: vec2<f32>, size: vec2<f32>) -> f32 {
  return textureSampleLevel(nextLuma, linearSampler, (clamp(p, vec2<f32>(0.0), size - 1.0) + 0.5) / size, 0.0).r;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let coarseSize = textureDimensions(output);
  if (id.x >= coarseSize.x || id.y >= coarseSize.y) { return; }
  let denseSizeU = textureDimensions(previousLuma);
  let denseSize = vec2<f32>(denseSizeU);
  let maxp = vec2<i32>(denseSizeU) - 1;
  let origin = vec2<i32>((vec2<f32>(id.xy) + 0.5) * denseSize / vec2<f32>(coarseSize));

  // The expensive wide search only runs on a grid twelve times coarser than
  // the flow plane. Fine patches inherit this candidate and refine it below.
  var best = vec2<f32>(0.0);
  var bestCost = 1e20;
  var zeroCost = 0.0;
  for (var oy = -24; oy <= 24; oy = oy + 6) {
    for (var ox = -24; ox <= 24; ox = ox + 6) {
      var cost = 0.0;
      for (var py = -3; py <= 3; py = py + 2) {
        for (var px = -3; px <= 3; px = px + 2) {
          let q = clamp(origin + vec2<i32>(px, py), vec2<i32>(0), maxp);
          let a = textureLoad(previousLuma, q, 0).r;
          let b = sampleNext(vec2<f32>(q + vec2<i32>(ox, oy)), denseSize);
          let d = b - a;
          cost += d * d;
        }
      }
      if (ox == 0 && oy == 0) { zeroCost = cost; }
      if (cost < bestCost) { bestCost = cost; best = vec2<f32>(f32(ox), f32(oy)); }
    }
  }
  if (zeroCost <= bestCost * 0.25 || bestCost / 16.0 > 0.025) { best = vec2<f32>(0.0); bestCost = zeroCost; }
  textureStore(output, vec2<i32>(id.xy), vec4<f32>(best, bestCost / 16.0, 1.0));
}`;

const INVERSE_SEARCH_SHADER = `
@group(0) @binding(0) var linearSampler: sampler;
@group(0) @binding(1) var previousLuma: texture_2d<f32>;
@group(0) @binding(2) var nextLuma: texture_2d<f32>;
@group(0) @binding(3) var previousGradient: texture_2d<f32>;
@group(0) @binding(4) var coarseFlow: texture_2d<f32>;
@group(0) @binding(5) var output: texture_storage_2d<rgba16float, write>;

fn sampleNext(p: vec2<f32>, size: vec2<f32>) -> f32 {
  return textureSampleLevel(nextLuma, linearSampler, (clamp(p, vec2<f32>(0.0), size - 1.0) + 0.5) / size, 0.0).r;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let sparseSize = textureDimensions(output);
  if (id.x >= sparseSize.x || id.y >= sparseSize.y) { return; }
  let denseSizeU = textureDimensions(previousLuma);
  let denseSize = vec2<f32>(denseSizeU);
  let maxp = vec2<i32>(denseSizeU) - 1;
  let origin = vec2<i32>(id.xy) * 3;
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(sparseSize);

  // Patch inverse search starts from the coarse candidate instead of repeating
  // the wide 81-candidate search for every fine patch.
  var flow = textureSampleLevel(coarseFlow, linearSampler, uv, 0.0).xy;
  let initialFlow = flow;
  var finalCost = 1e20;
  for (var iteration = 0; iteration < 4; iteration++) {
    var h00 = 1e-5;
    var h01 = 0.0;
    var h11 = 1e-5;
    var b0 = 0.0;
    var b1 = 0.0;
    var cost = 0.0;
    for (var py = 0; py < 8; py = py + 2) {
      for (var px = 0; px < 8; px = px + 2) {
        let q = clamp(origin + vec2<i32>(px, py), vec2<i32>(0), maxp);
        let g = textureLoad(previousGradient, q, 0).xy;
        let residual = sampleNext(vec2<f32>(q) + flow, denseSize) - textureLoad(previousLuma, q, 0).r;
        cost += residual * residual;
        h00 += g.x * g.x; h01 += g.x * g.y; h11 += g.y * g.y;
        b0 += g.x * residual; b1 += g.y * residual;
      }
    }
    let determinant = max(h00 * h11 - h01 * h01, 1e-7);
    let delta = vec2<f32>(h11 * b0 - h01 * b1, h00 * b1 - h01 * b0) / determinant;
    flow -= clamp(delta, vec2<f32>(-2.0), vec2<f32>(2.0));
    finalCost = cost;
  }

  // Static overlays and flat UI regions must be allowed to stay still. DIS's
  // local optimiser otherwise inherits surrounding motion and bends text/HUDs.
  var zeroCost = 0.0;
  for (var py = 0; py < 8; py = py + 2) {
    for (var px = 0; px < 8; px = px + 2) {
      let q = clamp(origin + vec2<i32>(px, py), vec2<i32>(0), maxp);
      let d = sampleNext(vec2<f32>(q), denseSize) - textureLoad(previousLuma, q, 0).r;
      zeroCost += d * d;
    }
  }
  let meanCost = finalCost / 16.0;
  if (zeroCost <= finalCost * 0.25) { flow = vec2<f32>(0.0); finalCost = zeroCost; }
  if (meanCost > 0.025 || any(abs(flow) > vec2<f32>(32.0)) || any(abs(flow - initialFlow) > vec2<f32>(8.0))) {
    flow = vec2<f32>(0.0);
  }
  textureStore(output, vec2<i32>(id.xy), vec4<f32>(flow, finalCost / 16.0, 1.0));
}`;

const DENSIFY_SHADER = `
@group(0) @binding(0) var sparseFlow: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(output);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let sparseSize = vec2<i32>(textureDimensions(sparseFlow));
  let center = vec2<i32>(id.xy) / 3;
  var weightedFlow = vec2<f32>(0.0);
  var weightSum = 0.0;
  for (var oy = -1; oy <= 1; oy++) {
    for (var ox = -1; ox <= 1; ox++) {
      let q = clamp(center + vec2<i32>(ox, oy), vec2<i32>(0), sparseSize - 1);
      let candidate = textureLoad(sparseFlow, q, 0);
      let distanceWeight = 1.0 / (1.0 + f32(ox * ox + oy * oy));
      let confidence = exp(-80.0 * max(candidate.z, 0.0));
      let weight = distanceWeight * confidence;
      weightedFlow += candidate.xy * weight;
      weightSum += weight;
    }
  }
  let flow = select(vec2<f32>(0.0), weightedFlow / weightSum, weightSum > 1e-4);
  textureStore(output, vec2<i32>(id.xy), vec4<f32>(flow, 0.0, 1.0));
}`;

const INTERPOLATE_SHADER = `
struct Params { t: f32, _pad0: f32, _pad1: f32, _pad2: f32, }
@group(0) @binding(0) var linearSampler: sampler;
@group(0) @binding(1) var previousColor: texture_2d<f32>;
@group(0) @binding(2) var nextColor: texture_2d<f32>;
@group(0) @binding(3) var flowTexture: texture_2d<f32>;
@group(0) @binding(4) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(output);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
  let flowSize = vec2<f32>(textureDimensions(flowTexture));
  let flow = textureSampleLevel(flowTexture, linearSampler, uv, 0.0).xy / flowSize;
  let uv0 = clamp(uv - params.t * flow, vec2<f32>(0.0), vec2<f32>(1.0));
  let uv1 = clamp(uv + (1.0 - params.t) * flow, vec2<f32>(0.0), vec2<f32>(1.0));
  let c0 = textureSampleLevel(previousColor, linearSampler, uv0, 0.0);
  let c1 = textureSampleLevel(nextColor, linearSampler, uv1, 0.0);
  let blended = mix(c0, c1, params.t);
  let disagreement = dot(abs(c0.rgb - c1.rgb), vec3<f32>(0.333333));
  let safer = select(c0, c1, params.t >= 0.5);
  let result = mix(blended, safer, smoothstep(0.16, 0.42, disagreement));
  textureStore(output, vec2<i32>(id.xy), vec4<f32>(result.rgb, 1.0));
}`;

export class DisPipeline {
  public readonly output: GPUTexture;
  private readonly luma: [GPUTexture, GPUTexture];
  private readonly gradient: GPUTexture;
  private readonly coarseFlow: GPUTexture;
  private readonly sparseFlow: GPUTexture;
  private readonly denseFlow: GPUTexture;
  private readonly params: GPUBuffer;
  private readonly lumaPipelines: GPUComputePipeline;
  private readonly gradientPipeline: GPUComputePipeline;
  private readonly coarsePipeline: GPUComputePipeline;
  private readonly inversePipeline: GPUComputePipeline;
  private readonly densifyPipeline: GPUComputePipeline;
  private readonly interpolatePipeline: GPUComputePipeline;
  private readonly lumaGroups: [GPUBindGroup, GPUBindGroup];
  private readonly gradientGroup: GPUBindGroup;
  private readonly coarseGroup: GPUBindGroup;
  private readonly inverseGroup: GPUBindGroup;
  private readonly densifyGroup: GPUBindGroup;
  private readonly interpolateGroup: GPUBindGroup;
  private readonly flowWidth: number;
  private readonly flowHeight: number;
  private readonly sparseWidth: number;
  private readonly sparseHeight: number;
  private readonly coarseWidth: number;
  private readonly coarseHeight: number;

  constructor(
    private readonly device: GPUDevice,
    width: number,
    height: number,
    frames: [GPUTexture, GPUTexture],
    quality: 'stable' | 'exact',
  ) {
    const requestedMinSide = quality === 'exact' ? 252 : 180;
    const scale = Math.min(1, requestedMinSide / Math.min(width, height));
    this.flowWidth = Math.max(16, Math.round(width * scale));
    this.flowHeight = Math.max(16, Math.round(height * scale));
    this.sparseWidth = Math.ceil(this.flowWidth / 3);
    this.sparseHeight = Math.ceil(this.flowHeight / 3);
    this.coarseWidth = Math.ceil(this.flowWidth / 12);
    this.coarseHeight = Math.ceil(this.flowHeight / 12);

    const texture = (size: [number, number], format: GPUTextureFormat) => device.createTexture({
      size, format,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.luma = [texture([this.flowWidth, this.flowHeight], 'rgba16float'), texture([this.flowWidth, this.flowHeight], 'rgba16float')];
    this.gradient = texture([this.flowWidth, this.flowHeight], 'rgba16float');
    this.coarseFlow = texture([this.coarseWidth, this.coarseHeight], 'rgba16float');
    this.sparseFlow = texture([this.sparseWidth, this.sparseHeight], 'rgba16float');
    this.denseFlow = texture([this.flowWidth, this.flowHeight], 'rgba16float');
    this.output = texture([width, height], 'rgba8unorm');
    this.params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
    const pipeline = (code: string) => device.createComputePipeline({
      layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
    });
    this.lumaPipelines = pipeline(LUMA_SHADER);
    this.gradientPipeline = pipeline(GRADIENT_SHADER);
    this.coarsePipeline = pipeline(COARSE_SEARCH_SHADER);
    this.inversePipeline = pipeline(INVERSE_SEARCH_SHADER);
    this.densifyPipeline = pipeline(DENSIFY_SHADER);
    this.interpolatePipeline = pipeline(INTERPOLATE_SHADER);
    this.lumaGroups = frames.map((frame, index) => device.createBindGroup({
      layout: this.lumaPipelines.getBindGroupLayout(0), entries: [
        { binding: 0, resource: sampler }, { binding: 1, resource: frame.createView() },
        { binding: 2, resource: this.luma[index].createView() },
      ],
    })) as [GPUBindGroup, GPUBindGroup];
    this.gradientGroup = device.createBindGroup({
      layout: this.gradientPipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.luma[0].createView() }, { binding: 1, resource: this.gradient.createView() },
      ],
    });
    this.coarseGroup = device.createBindGroup({
      layout: this.coarsePipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: sampler }, { binding: 1, resource: this.luma[0].createView() },
        { binding: 2, resource: this.luma[1].createView() }, { binding: 3, resource: this.coarseFlow.createView() },
      ],
    });
    this.inverseGroup = device.createBindGroup({
      layout: this.inversePipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: sampler }, { binding: 1, resource: this.luma[0].createView() },
        { binding: 2, resource: this.luma[1].createView() }, { binding: 3, resource: this.gradient.createView() },
        { binding: 4, resource: this.coarseFlow.createView() }, { binding: 5, resource: this.sparseFlow.createView() },
      ],
    });
    this.densifyGroup = device.createBindGroup({
      layout: this.densifyPipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.sparseFlow.createView() }, { binding: 1, resource: this.denseFlow.createView() },
      ],
    });
    this.interpolateGroup = device.createBindGroup({
      layout: this.interpolatePipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: sampler }, { binding: 1, resource: frames[0].createView() },
        { binding: 2, resource: frames[1].createView() }, { binding: 3, resource: this.denseFlow.createView() },
        { binding: 4, resource: this.output.createView() }, { binding: 5, resource: { buffer: this.params } },
      ],
    });
  }

  encodeFlow(encoder: GPUCommandEncoder): void {
    const run = (pipeline: GPUComputePipeline, group: GPUBindGroup, width: number, height: number) => {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8)); pass.end();
    };
    run(this.lumaPipelines, this.lumaGroups[0], this.flowWidth, this.flowHeight);
    run(this.lumaPipelines, this.lumaGroups[1], this.flowWidth, this.flowHeight);
    run(this.gradientPipeline, this.gradientGroup, this.flowWidth, this.flowHeight);
    run(this.coarsePipeline, this.coarseGroup, this.coarseWidth, this.coarseHeight);
    run(this.inversePipeline, this.inverseGroup, this.sparseWidth, this.sparseHeight);
    run(this.densifyPipeline, this.densifyGroup, this.flowWidth, this.flowHeight);
  }

  encodeInterpolation(encoder: GPUCommandEncoder, phase: number, width: number, height: number): void {
    this.device.queue.writeBuffer(this.params, 0, new Float32Array([phase, 0, 0, 0]));
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.interpolatePipeline); pass.setBindGroup(0, this.interpolateGroup);
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8)); pass.end();
  }

  destroy(): void {
    this.luma.forEach(texture => texture.destroy());
    this.gradient.destroy(); this.coarseFlow.destroy(); this.sparseFlow.destroy();
    this.denseFlow.destroy(); this.output.destroy(); this.params.destroy();
  }
}
