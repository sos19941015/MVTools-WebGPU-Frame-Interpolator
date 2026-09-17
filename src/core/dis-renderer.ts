import type {
  Dimensions,
  EnhancementEffect,
  InterpolationFrameRateMode,
  MotionAnalysisQuality,
} from '../types';
import { PresentationQueue, TimedPresentation, outputPhases, OutputPhase } from './presentation-queue';
import { DisPipeline } from './dis-wgsl/dis-pipeline';

export interface DisRendererOptions {
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  effects: EnhancementEffect[];
  targetDimensions: Dimensions;
  onError?: (error: Error) => void;
  onFirstFrameRendered?: () => void;
  onProgress?: (stage: string | null) => void;
  frameRateMode?: InterpolationFrameRateMode;
  customFrameRate?: number;
  analysisQuality?: MotionAnalysisQuality;
}

const DISPLAY_SHADER = `
struct VertexOutput { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32>, }
@group(0) @binding(0) var linearSampler: sampler;
@group(0) @binding(1) var image: texture_2d<f32>;
@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOutput {
  let positions = array(vec2<f32>(-1,-1), vec2<f32>(3,-1), vec2<f32>(-1,3));
  let uvs = array(vec2<f32>(0,1), vec2<f32>(2,1), vec2<f32>(0,-1));
  var output: VertexOutput; output.position = vec4<f32>(positions[index],0,1); output.uv = uvs[index]; return output;
}
@fragment fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  return textureSample(image, linearSampler, input.uv);
}`;

export class DisRenderer {
  public readonly analysisQuality: MotionAnalysisQuality;
  private video: HTMLVideoElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly width: number;
  private readonly height: number;
  private readonly frames: [GPUTexture, GPUTexture];
  private readonly dis: DisPipeline;
  private readonly displayPipeline: GPURenderPipeline;
  private readonly originalGroups: [GPUBindGroup, GPUBindGroup];
  private readonly interpolatedGroup: GPUBindGroup;
  private readonly onError?: (error: Error) => void;
  private readonly onFirstFrameRendered?: () => void;
  private readonly onProgress?: (stage: string | null) => void;
  private videoFrameCallbackId: number | null = null;
  private animationFrameId: number | null = null;
  private frameRateMode: InterpolationFrameRateMode;
  private customFrameRate: number;
  private previousMediaTime: number | null = null;
  private previousCallbackMediaTime: number | null = null;
  private sourceFrameDurationMs = 1000 / 24;
  private previousAnimationFrameTime = 0;
  private autoFrameRate = 60;
  private refreshSamples: number[] = [];
  private destroyed = false;
  private firstFrameRendered = false;
  private flowJobsInFlight = 0;
  private latestFlowMs = 0;
  private latestSynthesisMs = 0;
  private diagnosticStartedAt = performance.now();
  private diagnosticFrames = 0;
  private diagnosticSkipped = 0;
  private diagnosticOriginals = 0;
  private diagnosticMidpoints = 0;
  private diagnosticMissed = 0;
  private latestPhaseCount = 0;
  private readonly presentations = new PresentationQueue<GPUTexture>();
  private readonly presentationTextures: GPUTexture[] = [];
  private readonly freePresentationTextures: GPUTexture[] = [];
  private presentationEpoch = 0;
  private presentationDelay = 2 / 24;
  private presentationClockStarted = false;

  private constructor(options: DisRendererOptions, device: GPUDevice) {
    this.video = options.video;
    this.canvas = options.canvas;
    this.device = device;
    this.onError = options.onError;
    this.onFirstFrameRendered = options.onFirstFrameRendered;
    this.onProgress = options.onProgress;
    this.frameRateMode = options.frameRateMode ?? '60';
    this.customFrameRate = options.customFrameRate ?? 60;
    this.analysisQuality = options.analysisQuality ?? 'stable';
    this.width = options.video.videoWidth;
    this.height = options.video.videoHeight;
    if (this.width < 32 || this.height < 32) throw new Error('DIS requires a video resolution of at least 32x32.');
    this.canvas.width = this.width;
    this.canvas.height = this.height;
    const context = this.canvas.getContext('webgpu');
    if (!context) throw new Error('Unable to create WebGPU canvas context.');
    this.context = context;
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
      device, format, alphaMode: 'opaque',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST,
    });
    const makeFrame = () => device.createTexture({
      size: [this.width, this.height], format: 'rgba8unorm',
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.frames = [makeFrame(), makeFrame()];
    this.onProgress?.('正在建立 DIS Alpha 光流管線…');
    this.dis = new DisPipeline(device, this.width, this.height, this.frames, this.analysisQuality);
    const module = device.createShaderModule({ code: DISPLAY_SHADER });
    this.displayPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vertexMain' },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
    const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
    const group = (texture: GPUTexture) => device.createBindGroup({
      layout: this.displayPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: sampler }, { binding: 1, resource: texture.createView() }],
    });
    this.originalGroups = [group(this.frames[0]), group(this.frames[1])];
    this.interpolatedGroup = group(this.dis.output);
  }

  public static async create(options: DisRendererOptions): Promise<DisRenderer> {
    if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
    options.onProgress?.('正在初始化 DIS WebGPU…');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter is available.');
    const device = await adapter.requestDevice();
    device.pushErrorScope('validation');
    let renderer: DisRenderer;
    try {
      renderer = new DisRenderer(options, device);
    } catch (error) {
      await device.popErrorScope(); device.destroy(); throw error;
    }
    const validationError = await device.popErrorScope();
    if (validationError) {
      renderer.destroy();
      throw new Error(`DIS WebGPU shader validation failed: ${validationError.message}`);
    }
    device.lost.then(info => {
      if (!renderer.destroyed) renderer.fail(new Error(`WebGPU device lost: ${info.message}`));
    });
    renderer.start();
    options.onProgress?.(null);
    return renderer;
  }

  private start(): void {
    this.video.addEventListener('seeking', this.handleSeeking);
    this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
    this.animationFrameId = requestAnimationFrame(this.renderLoop);
  }

  private handleVideoFrame = (_now: DOMHighResTimeStamp, metadata: VideoFrameCallbackMetadata): void => {
    if (this.destroyed) return;
    if (this.previousCallbackMediaTime !== null) {
      const duration = (metadata.mediaTime - this.previousCallbackMediaTime) * 1000;
      if (duration <= 0 || duration > 250) this.resetPresentations();
      if (duration > 5 && duration < 250) this.sourceFrameDurationMs = this.sourceFrameDurationMs * 0.8 + duration * 0.2;
    }
    this.previousCallbackMediaTime = metadata.mediaTime;
    if (this.flowJobsInFlight >= 3) {
      this.diagnosticSkipped++;
      this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
      return;
    }
    try {
      if (this.video.videoWidth !== this.width || this.video.videoHeight !== this.height) {
        throw new Error('Video resolution changed. Restart DIS to rebuild native-size buffers.');
      }
      const observedMs = this.previousMediaTime === null ? 0 : (metadata.mediaTime - this.previousMediaTime) * 1000;
      const continuous = this.previousMediaTime !== null && observedMs > 5 &&
        observedMs <= Math.max(this.sourceFrameDurationMs * 1.6, 20);
      if (!continuous) {
        this.device.queue.copyExternalImageToTexture({ source: this.video }, { texture: this.frames[0] }, [this.width, this.height]);
      } else {
        this.device.queue.copyExternalImageToTexture({ source: this.video }, { texture: this.frames[1] }, [this.width, this.height]);
        const phases = outputPhases(this.previousMediaTime!, metadata.mediaTime, this.getTargetFrameRate(), this.frameRateMode === 'x2');
        this.ensurePresentationTextures(phases.length);
        if (this.freePresentationTextures.length < phases.length) {
          this.diagnosticSkipped++;
          const copy = this.device.createCommandEncoder();
          copy.copyTextureToTexture({ texture: this.frames[1] }, { texture: this.frames[0] }, [this.width, this.height]);
          this.device.queue.submit([copy.finish()]);
        } else {
          const encoder = this.device.createCommandEncoder();
          const startedAt = performance.now();
          this.dis.encodeFlow(encoder);
          this.device.queue.submit([encoder.finish()]);
          const motionDone = this.device.queue.onSubmittedWorkDone().then(() => performance.now());
          this.flowJobsInFlight++;
          this.bufferPair(this.previousMediaTime!, metadata.mediaTime, phases);
          const copy = this.device.createCommandEncoder();
          copy.copyTextureToTexture({ texture: this.frames[1] }, { texture: this.frames[0] }, [this.width, this.height]);
          this.device.queue.submit([copy.finish()]);
          const allDone = this.device.queue.onSubmittedWorkDone();
          void Promise.all([motionDone, allDone]).then(([motionAt]) => {
            this.flowJobsInFlight = Math.max(0, this.flowJobsInFlight - 1);
            if (!this.destroyed) {
              this.latestFlowMs = motionAt - startedAt;
              this.latestSynthesisMs = Math.max(0, performance.now() - motionAt);
            }
          }).catch(error => this.fail(error as Error));
        }
      }
      this.previousMediaTime = metadata.mediaTime;
    } catch (error) {
      this.fail(error as Error); return;
    }
    this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
  };

  private bufferPair(start: number, end: number, phases: OutputPhase[]): void {
    if (!this.presentationClockStarted) {
      this.presentationDelay = 2 * (end - start); this.presentationClockStarted = true;
    }
    const epoch = this.presentationEpoch;
    const frames: TimedPresentation<GPUTexture>[] = [];
    this.latestPhaseCount = phases.filter(sample => sample.phase > 1e-6).length;
    for (const sample of phases) {
      const texture = this.freePresentationTextures.pop()!;
      const encoder = this.device.createCommandEncoder();
      const intermediate = sample.phase > 1e-6;
      if (intermediate) this.dis.encodeInterpolation(encoder, sample.phase, this.width, this.height);
      this.encodeDisplay(encoder, intermediate ? this.interpolatedGroup : this.originalGroups[0], texture.createView());
      this.device.queue.submit([encoder.finish()]);
      frames.push({ value: texture, time: sample.time, ready: false, midpoint: intermediate });
    }
    this.presentations.frames.push(...frames);
    void this.device.queue.onSubmittedWorkDone().then(() => {
      if (!this.destroyed && epoch === this.presentationEpoch) frames.forEach(frame => { frame.ready = true; });
    }).catch(error => this.fail(error as Error));
  }

  private renderLoop = (now: DOMHighResTimeStamp): void => {
    if (this.destroyed) return;
    if (this.previousAnimationFrameTime > 0) {
      const interval = now - this.previousAnimationFrameTime;
      if (interval > 3 && interval < 40) {
        this.refreshSamples.push(interval);
        if (this.refreshSamples.length >= 60) {
          const sorted = [...this.refreshSamples].sort((a, b) => a - b);
          this.autoFrameRate = Math.max(24, Math.min(240, Math.round(1000 / sorted[Math.floor(sorted.length / 2)])));
          this.refreshSamples.length = 0;
        }
      }
    }
    this.previousAnimationFrameTime = now;
    try {
      if (!this.video.paused && !this.video.seeking) {
        const selected = this.presentations.take(this.video.currentTime - this.presentationDelay);
        for (const frame of selected.dropped) this.freePresentationTextures.push(frame.value);
        this.diagnosticMissed += selected.dropped.length;
        if (selected.frame) {
          const encoder = this.device.createCommandEncoder();
          encoder.copyTextureToTexture({ texture: selected.frame.value }, { texture: this.context.getCurrentTexture() }, [this.width, this.height]);
          this.device.queue.submit([encoder.finish()]);
          this.freePresentationTextures.push(selected.frame.value);
          if (selected.frame.midpoint) this.diagnosticMidpoints++; else this.diagnosticOriginals++;
          this.recordDisplayedFrame();
        }
      }
    } catch (error) { this.fail(error as Error); }
    this.animationFrameId = requestAnimationFrame(this.renderLoop);
  };

  private encodeDisplay(encoder: GPUCommandEncoder, group: GPUBindGroup, view: GPUTextureView): void {
    const pass = encoder.beginRenderPass({ colorAttachments: [{
      view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 },
    }] });
    pass.setPipeline(this.displayPipeline); pass.setBindGroup(0, group); pass.draw(3); pass.end();
  }

  private recordDisplayedFrame(): void {
    this.diagnosticFrames++;
    const elapsed = performance.now() - this.diagnosticStartedAt;
    if (elapsed >= 1000) {
      const fps = this.diagnosticFrames * 1000 / elapsed;
      this.onProgress?.(
        `🟢 DIS WGSL Alpha 補幀中 · ${fps.toFixed(0)} FPS · target ${this.getTargetFrameRate().toFixed(0)} · ` +
        `src ${(1000 / this.sourceFrameDurationMs).toFixed(1)} · flow ${this.latestFlowMs.toFixed(0)} ms · ` +
        `synth ${this.latestSynthesisMs.toFixed(0)} ms · cache ${this.latestPhaseCount} · skip ${this.diagnosticSkipped} · ` +
        `orig ${this.diagnosticOriginals} · mid ${this.diagnosticMidpoints} · miss ${this.diagnosticMissed}`,
      );
      this.diagnosticFrames = this.diagnosticSkipped = 0;
      this.diagnosticOriginals = this.diagnosticMidpoints = this.diagnosticMissed = 0;
      this.diagnosticStartedAt = performance.now();
    }
    if (!this.firstFrameRendered) {
      this.firstFrameRendered = true;
      this.onProgress?.('🟢 DIS WGSL Alpha 補幀中');
      this.onFirstFrameRendered?.();
    }
  }

  private getTargetFrameRate(): number {
    if (this.frameRateMode === 'auto') return this.autoFrameRate;
    if (this.frameRateMode === 'x2') return Math.max(24, Math.min(240, 2000 / this.sourceFrameDurationMs));
    if (this.frameRateMode === 'custom') return Math.max(24, Math.min(240, this.customFrameRate));
    return Number(this.frameRateMode);
  }

  private ensurePresentationTextures(required: number): void {
    const capacity = Math.max(4, Math.min(64, Math.floor(192 * 1024 * 1024 / (this.width * this.height * 4))));
    while (this.freePresentationTextures.length < required && this.presentationTextures.length < capacity) {
      const texture = this.device.createTexture({
        size: [this.width, this.height], format: navigator.gpu.getPreferredCanvasFormat(),
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      this.presentationTextures.push(texture); this.freePresentationTextures.push(texture);
    }
  }

  private resetPresentations(): void {
    this.presentationEpoch++; this.presentationClockStarted = false; this.presentations.clear();
    this.freePresentationTextures.length = 0; this.freePresentationTextures.push(...this.presentationTextures);
    this.previousMediaTime = null; this.latestPhaseCount = 0;
  }

  private handleSeeking = (): void => { this.resetPresentations(); };

  public updateConfiguration(options: {
    effects: EnhancementEffect[];
    targetDimensions: Dimensions;
    frameRateMode: InterpolationFrameRateMode;
    customFrameRate: number;
  }): void {
    if (this.frameRateMode !== options.frameRateMode || this.customFrameRate !== options.customFrameRate) this.resetPresentations();
    this.frameRateMode = options.frameRateMode; this.customFrameRate = options.customFrameRate;
  }

  public updateVideoSource(video: HTMLVideoElement): void {
    this.video.removeEventListener('seeking', this.handleSeeking);
    if (this.videoFrameCallbackId !== null) this.video.cancelVideoFrameCallback(this.videoFrameCallbackId);
    this.video = video; this.resetPresentations(); this.previousCallbackMediaTime = null;
    this.video.addEventListener('seeking', this.handleSeeking);
    this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true; this.video.removeEventListener('seeking', this.handleSeeking); this.resetPresentations();
    if (this.videoFrameCallbackId !== null) this.video.cancelVideoFrameCallback(this.videoFrameCallbackId);
    if (this.animationFrameId !== null) cancelAnimationFrame(this.animationFrameId);
    this.presentationTextures.forEach(texture => texture.destroy()); this.frames.forEach(texture => texture.destroy());
    this.dis.destroy(); this.context.unconfigure(); this.device.destroy();
  }

  private fail(error: Error): void { if (!this.destroyed) this.onError?.(error); }
}
