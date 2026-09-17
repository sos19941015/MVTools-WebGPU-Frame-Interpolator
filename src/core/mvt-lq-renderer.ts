import {
  Dimensions,
  EnhancementEffect,
  InterpolationFrameRateMode,
  MotionAnalysisQuality,
} from '../types';
import { MVTSuperPyramid } from './mvtools-wgsl/super-pyramid';
import { MVTLqAnalyser } from './mvtools-wgsl/analyse';
import { MVTLqRecalculator } from './mvtools-wgsl/recalculate';
import { MVTLqBlockFps } from './mvtools-wgsl/block-fps';
import { PresentationQueue, TimedPresentation, outputPhases, OutputPhase } from './presentation-queue';

interface MVToolsRendererOptions {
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
struct VertexOutput { @builtin(position) position: vec4<f32>, }
@group(0) @binding(0) var yPlane: texture_2d<u32>;
@group(0) @binding(1) var uPlane: texture_2d<u32>;
@group(0) @binding(2) var vPlane: texture_2d<u32>;
@vertex fn vertexMain(@builtin(vertex_index) index:u32)->VertexOutput{
  let positions=array(vec2<f32>(-1,-1),vec2<f32>(3,-1),vec2<f32>(-1,3));
  var output:VertexOutput;output.position=vec4<f32>(positions[index],0,1);return output;
}
@fragment fn fragmentMain(@builtin(position) position:vec4<f32>)->@location(0) vec4<f32>{
  let pixel=vec2<i32>(position.xy);
  let y=f32(textureLoad(yPlane,pixel,0).r);
  let chromaPixel=pixel/2;
  let u=f32(textureLoad(uPlane,chromaPixel,0).r)-128.0;
  let v=f32(textureLoad(vPlane,chromaPixel,0).r)-128.0;
  let rgb=vec3<f32>(y+1.5748*v,y-0.1873*u-0.4681*v,y+1.8556*u)/255.0;
  return vec4<f32>(clamp(rgb,vec3<f32>(0),vec3<f32>(1)),1);
}
`;

class MVTMotionPipeline {
  public readonly backwardAnalyser: MVTLqAnalyser;
  public readonly forwardAnalyser: MVTLqAnalyser;
  public readonly backwardRecalculator: MVTLqRecalculator;
  public readonly forwardRecalculator: MVTLqRecalculator;
  private blockFpsInstance: MVTLqBlockFps | null = null;

  public constructor(
    device: GPUDevice,
    private readonly outputWidth: number,
    private readonly outputHeight: number,
    public readonly analysisLevel: number,
    public readonly analysisWidth: number,
    public readonly analysisHeight: number,
    superLevels: MVTSuperPyramid['levels'],
    sliceWidth: number,
    useSubgroups: boolean,
  ) {
    const levels = superLevels.slice(analysisLevel);
    const useChroma = analysisLevel === 0;
    this.backwardAnalyser = new MVTLqAnalyser(device, levels, sliceWidth, useSubgroups, useChroma);
    this.forwardAnalyser = new MVTLqAnalyser(device, levels, sliceWidth, useSubgroups, useChroma);
    this.backwardRecalculator = new MVTLqRecalculator(
      device, analysisWidth, analysisHeight, useSubgroups, useChroma,
    );
    this.forwardRecalculator = new MVTLqRecalculator(
      device, analysisWidth, analysisHeight, useSubgroups, useChroma,
    );
  }

  public ensureBlockFps(device: GPUDevice): MVTLqBlockFps {
    if (!this.blockFpsInstance) {
      this.blockFpsInstance = new MVTLqBlockFps(
        device, this.outputWidth, this.outputHeight, this.analysisWidth, this.analysisHeight,
      );
    }
    return this.blockFpsInstance;
  }

  public encodeFlow(
    encoder: GPUCommandEncoder,
    source: MVTSuperPyramid,
    reference: MVTSuperPyramid,
  ): void {
    this.backwardAnalyser.encode(encoder, source, reference, this.analysisLevel);
    this.backwardRecalculator.encode(
      encoder, source, reference, this.backwardAnalyser.finest, this.analysisLevel,
    );
    this.forwardAnalyser.encode(encoder, reference, source, this.analysisLevel);
    this.forwardRecalculator.encode(
      encoder, reference, source, this.forwardAnalyser.finest, this.analysisLevel,
    );
  }

  public destroy(): void {
    this.backwardAnalyser.destroy();
    this.forwardAnalyser.destroy();
    this.backwardRecalculator.destroy();
    this.forwardRecalculator.destroy();
    this.blockFpsInstance?.destroy();
  }
}

export class MVToolsRenderer {

  private video: HTMLVideoElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly width: number;
  private readonly height: number;
  private readonly rgbaFrames: [GPUTexture, GPUTexture];
  private readonly pyramids: [MVTSuperPyramid, MVTSuperPyramid];
  private readonly motionPipelines: MVTMotionPipeline[];
  private activeMotionPipelineIndex = 0;
  private calibrationInProgress = false;
  private calibrated = false;
  private pendingMotionPipelineIndex: number | null = null;
  private overBudgetSamples = 0;
  private underBudgetSamples = 0;

  private readonly displayPipeline: GPURenderPipeline;
  private activeBlockFps: MVTLqBlockFps | null = null;
  private activeBlockFpsDisplayGroup: GPUBindGroup | null = null;
  private readonly originalDisplayGroups: [GPUBindGroup, GPUBindGroup];
  private readonly onError?: (error: Error) => void;
  private readonly onFirstFrameRendered?: () => void;
  private readonly onProgress?: (stage: string | null) => void;
  private videoFrameCallbackId: number | null = null;
  private animationFrameId: number | null = null;
  private currentFrameIndex: 0 | 1 = 0;
  private pairPreviousIndex: 0 | 1 = 0;
  private pairCurrentIndex: 0 | 1 = 1;
  private frameCount = 0;

  private previousMediaTime: number | null = null;
  private previousCallbackMediaTime: number | null = null;
  private sourceFrameDurationMs = 1000 / 24;
  private frameRateMode: InterpolationFrameRateMode;
  private customFrameRate: number;

  private previousAnimationFrameTime = 0;
  public readonly analysisQuality: MotionAnalysisQuality;
  private latestFlowMs = 0;
  private latestSynthesisMs = 0;

  private flowJobsInFlight = 0;

  private firstFrameRendered = false;
  private diagnosticStartedAt = performance.now();
  private diagnosticFrames = 0;
  private diagnosticSkippedSourceFrames = 0;
  private destroyed = false;
  private readonly presentations = new PresentationQueue<GPUTexture>();
  private readonly presentationTextures: GPUTexture[] = [];
  private readonly freePresentationTextures: GPUTexture[] = [];
  private presentationEpoch = 0;
  private diagnosticOriginals = 0;
  private diagnosticMidpoints = 0;
  private diagnosticMissed = 0;
  private presentationDelay = 2 / 24;
  private presentationClockStarted = false;
  private autoFrameRate = 60;
  private refreshSamples: number[] = [];
  private latestPhaseCount = 0;

  private constructor(options: MVToolsRendererOptions, device: GPUDevice, useSubgroups: boolean) {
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
    if (this.width < 32 || this.height < 32 || (this.width & 1) !== 0 || (this.height & 1) !== 0) {
      throw new Error('MVT_LQ requires an even video resolution of at least 32x32.');
    }
    this.canvas.width = this.width;
    this.canvas.height = this.height;
    const context = this.canvas.getContext('webgpu');
    if (!context) throw new Error('Unable to create WebGPU canvas context.');
    this.context = context;
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'opaque',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST });

    const createFrame = () => device.createTexture({
      size: [this.width, this.height],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.COPY_DST |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.rgbaFrames = [createFrame(), createFrame()];
    this.pyramids = [
      new MVTSuperPyramid(device, this.width, this.height),
      new MVTSuperPyramid(device, this.width, this.height),
    ];
    this.onProgress?.('正在建立 MVT_LQ 自動分析管線…');
    const sliceWidth = this.analysisQuality === 'exact' ? 0 : 1;
    const candidateLevels = this.pyramids[0].levels
      .map((level, index) => ({ level, index }))
      .filter(({ level, index }) => index <= 2 &&
        (index === 0 || (level.layout.width >= 96 && level.layout.height >= 64)));
    this.motionPipelines = candidateLevels.map(({ level, index }) => new MVTMotionPipeline(
      device,
      this.width,
      this.height,
      index,
      level.layout.width,
      level.layout.height,
      this.pyramids[0].levels,
      sliceWidth,
      useSubgroups,
    ));
    const module = device.createShaderModule({ code: DISPLAY_SHADER });
    this.displayPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vertexMain' },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
    this.originalDisplayGroups = this.pyramids.map(pyramid => {
      const level = pyramid.levels[0];
      return this.createDisplayGroup(level.y, level.u, level.v);
    }) as [GPUBindGroup, GPUBindGroup];
  }

  public static async create(options: MVToolsRendererOptions): Promise<MVToolsRenderer> {
    if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
    options.onProgress?.('正在初始化 MVT_LQ WebGPU…');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter is available.');
    // Keep the portable workgroup-atomic reduction path enabled on every GPU.
    // Chromium/Dawn may expose `subgroups` on NVIDIA adapters while producing
    // incorrect motion results on the subgroup shader variant.
    const useSubgroups = false;
    const device = await adapter.requestDevice({
      requiredFeatures: useSubgroups ? ['subgroups' as GPUFeatureName] : [],
    });
    device.pushErrorScope('validation');
    let renderer: MVToolsRenderer;
    try {
      renderer = new MVToolsRenderer(options, device, useSubgroups);
    } catch (error) {
      await device.popErrorScope();
      device.destroy();
      throw error;
    }
    const validationError = await device.popErrorScope();
    if (validationError) {
      renderer.destroy();
      throw new Error(`MVT_LQ WebGPU shader validation failed: ${validationError.message}`);
    }
    device.lost.then(info => {
      if (!renderer.destroyed) renderer.fail(new Error(`WebGPU device lost: ${info.message}`));
    });
    renderer.start();
    options.onProgress?.(null);
    return renderer;
  }

  private createDisplayGroup(y: GPUTexture, u: GPUTexture, v: GPUTexture): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.displayPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: y.createView() },
        { binding: 1, resource: u.createView() },
        { binding: 2, resource: v.createView() },
      ],
    });
  }

  private start(): void {
    this.video.addEventListener('seeking', this.handleSeeking);
    this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
    this.animationFrameId = requestAnimationFrame(this.renderLoop);
  }

  private handleVideoFrame = (now: DOMHighResTimeStamp, metadata: VideoFrameCallbackMetadata): void => {
    if (this.destroyed) return;
    if (this.calibrationInProgress) {
      this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
      return;
    }
    if (this.pendingMotionPipelineIndex !== null && this.flowJobsInFlight === 0) {
      this.activateMotionPipeline(this.pendingMotionPipelineIndex);
      this.pendingMotionPipelineIndex = null;
      this.overBudgetSamples = 0;
      this.underBudgetSamples = 0;
      this.resetPresentations();
      const pipeline = this.activeMotionPipeline;
      this.onProgress?.(`🟡 已調整光流分析為 ${pipeline.analysisWidth}×${pipeline.analysisHeight}`);
    }
    if (this.previousCallbackMediaTime !== null) {
      const callbackDuration = (metadata.mediaTime - this.previousCallbackMediaTime) * 1000;
      if (callbackDuration <= 0 || callbackDuration > 250) this.resetPresentations();
      if (callbackDuration > 5 && callbackDuration < 250) {
        this.sourceFrameDurationMs = this.sourceFrameDurationMs * 0.8 + callbackDuration * 0.2;
      }
    }
    this.previousCallbackMediaTime = metadata.mediaTime;
    // WebGPU preserves submission order, so two queued source pairs can safely
    // reuse the ping-pong textures. Keep a third slot as short jitter headroom;
    // dropping every frame that exceeds one source interval creates visible 12 Hz stalls.
    if (this.frameCount > 0 && this.flowJobsInFlight >= 3) {
      this.diagnosticSkippedSourceFrames++;
      this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
      return;
    }
    try {
      if (this.video.videoWidth !== this.width || this.video.videoHeight !== this.height) {
        throw new Error('Video resolution changed. Restart MVT_LQ to rebuild native-size buffers.');
      }
      const nextIndex = (1 - this.currentFrameIndex) as 0 | 1;
      this.device.queue.copyExternalImageToTexture(
        { source: this.video },
        { texture: this.rgbaFrames[nextIndex] },
        [this.width, this.height],
      );
      const encoder = this.device.createCommandEncoder();
      let flowTiming: { startedAt: number } | null = null;
      let phases: OutputPhase[] = [];
      this.pyramids[nextIndex].encode(encoder, this.rgbaFrames[nextIndex]);
      const observedPairDurationMs = this.previousMediaTime === null
        ? 0
        : (metadata.mediaTime - this.previousMediaTime) * 1000;
      const continuousPair = this.previousMediaTime !== null &&
        observedPairDurationMs > 5 &&
        observedPairDurationMs <= Math.max(this.sourceFrameDurationMs * 1.6, 20);
      if (this.frameCount > 0 && continuousPair) {
        const previousIndex = this.currentFrameIndex;
        if (!this.calibrated) {
          this.device.queue.submit([encoder.finish()]);
          this.previousMediaTime = metadata.mediaTime;
          this.currentFrameIndex = nextIndex;
          this.frameCount++;
          this.calibrationInProgress = true;
          void this.calibrateMotionPipeline(previousIndex, nextIndex).catch(error => this.fail(error as Error));
          this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
          return;
        }
        phases = outputPhases(this.previousMediaTime!, metadata.mediaTime,
          this.getTargetFrameRate(), this.frameRateMode === 'x2');
        this.ensurePresentationTextures(phases.length);
        if (this.freePresentationTextures.length < phases.length) {
          this.diagnosticSkippedSourceFrames++;
          this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
          return;
        }
        this.activeMotionPipeline.encodeFlow(
          encoder, this.pyramids[previousIndex], this.pyramids[nextIndex],
        );
        this.pairPreviousIndex = previousIndex;
        this.pairCurrentIndex = nextIndex;
        flowTiming = { startedAt: performance.now() };
        this.flowJobsInFlight++;
      }
      this.device.queue.submit([encoder.finish()]);
      if (flowTiming) {
        const { startedAt } = flowTiming;
        // Fence the motion submission before cached synthesis is queued so the
        // diagnostic can distinguish the two costs without stalling either.
        const motionDone = this.device.queue.onSubmittedWorkDone().then(() => performance.now());
        this.bufferPair(this.previousMediaTime!, metadata.mediaTime, phases);
        const allDone = this.device.queue.onSubmittedWorkDone();
        void Promise.all([motionDone, allDone]).then(([motionCompletedAt]) => {
          this.flowJobsInFlight = Math.max(0, this.flowJobsInFlight - 1);
          if (!this.destroyed) {
            const allCompletedAt = performance.now();
            this.latestFlowMs = motionCompletedAt - startedAt;
            this.latestSynthesisMs = Math.max(0, allCompletedAt - motionCompletedAt);
            this.updateAdaptiveAnalysis(this.latestFlowMs);
          }
        }).catch(error => this.fail(error as Error));
      }
      this.previousMediaTime = metadata.mediaTime;
      this.currentFrameIndex = nextIndex;
      this.frameCount++;
    } catch (error) {
      this.fail(error as Error);
      return;
    }
    this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
  };

  private get activeMotionPipeline(): MVTMotionPipeline {
    return this.motionPipelines[this.activeMotionPipelineIndex];
  }

  private activateMotionPipeline(index: number): void {
    this.activeMotionPipelineIndex = index;
    this.activeBlockFps = this.activeMotionPipeline.ensureBlockFps(this.device);
    this.activeBlockFpsDisplayGroup = this.createDisplayGroup(
      this.activeBlockFps.y, this.activeBlockFps.u, this.activeBlockFps.v,
    );
  }

  private async calibrateMotionPipeline(previousIndex: 0 | 1, currentIndex: 0 | 1): Promise<void> {
    try {
      // Exclude the pyramid upload queued by handleVideoFrame from the motion benchmark.
      await this.device.queue.onSubmittedWorkDone();
      const budgetMs = Math.max(8, this.sourceFrameDurationMs * 0.78);
      let selectedIndex = this.motionPipelines.length - 1;
      let selectedMs = Number.POSITIVE_INFINITY;

      for (let index = 0; index < this.motionPipelines.length; index++) {
        const pipeline = this.motionPipelines[index];
        this.onProgress?.(
          `🔵 正在測速 ${pipeline.analysisWidth}×${pipeline.analysisHeight}（預算 ${budgetMs.toFixed(0)} ms）`,
        );
        const samples: number[] = [];
        for (let sample = 0; sample < 2; sample++) {
          const encoder = this.device.createCommandEncoder();
          pipeline.encodeFlow(encoder, this.pyramids[previousIndex], this.pyramids[currentIndex]);
          const startedAt = performance.now();
          this.device.queue.submit([encoder.finish()]);
          await this.device.queue.onSubmittedWorkDone();
          samples.push(performance.now() - startedAt);
        }
        const conservativeMs = Math.max(...samples);
        selectedIndex = index;
        selectedMs = conservativeMs;
        if (conservativeMs <= budgetMs) break;
      }

      this.activateMotionPipeline(selectedIndex);
      this.latestFlowMs = selectedMs;
      this.calibrated = true;
      this.previousMediaTime = null;
      this.resetPresentations();
      const selected = this.activeMotionPipeline;
      const scale = Math.round(selected.analysisWidth * 100 / this.width);
      this.onProgress?.(
        `🟢 MVT 自動測速完成 · 分析 ${selected.analysisWidth}×${selected.analysisHeight} (${scale}%) · ${selectedMs.toFixed(0)} ms`,
      );
    } finally {
      this.calibrationInProgress = false;
    }
  }

  private updateAdaptiveAnalysis(flowMs: number): void {
    if (!this.calibrated || this.pendingMotionPipelineIndex !== null) return;
    const budgetMs = Math.max(8, this.sourceFrameDurationMs * 0.78);
    if (flowMs > budgetMs * 1.08) {
      this.overBudgetSamples++;
      this.underBudgetSamples = 0;
      if (this.overBudgetSamples >= 3 && this.activeMotionPipelineIndex + 1 < this.motionPipelines.length) {
        this.pendingMotionPipelineIndex = this.activeMotionPipelineIndex + 1;
      }
      return;
    }
    this.overBudgetSamples = 0;
    if (flowMs < budgetMs * 0.55 && this.activeMotionPipelineIndex > 0) {
      this.underBudgetSamples++;
      if (this.underBudgetSamples >= 240) {
        this.pendingMotionPipelineIndex = this.activeMotionPipelineIndex - 1;
      }
    } else {
      this.underBudgetSamples = 0;
    }
  }

  private renderLoop = (now: DOMHighResTimeStamp): void => {
    if (this.destroyed) return;
    if (this.previousAnimationFrameTime > 0) {
      const interval = now - this.previousAnimationFrameTime;
      if (interval > 3 && interval < 40) {
        this.refreshSamples.push(interval);
        if (this.refreshSamples.length >= 60) {
          const sorted = [...this.refreshSamples].sort((a, b) => a - b);
          const median = sorted[Math.floor(sorted.length / 2)];
          // Change auto's output grid only after a sustained refresh-rate change.
          const measured = Math.max(24, Math.min(240, Math.round(1000 / median)));
          if (Math.abs(measured - this.autoFrameRate) >= 2) {
            this.autoFrameRate = measured;
            if (this.frameRateMode === 'auto') this.resetPresentations();
          }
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
          encoder.copyTextureToTexture(
            { texture: selected.frame.value }, { texture: this.context.getCurrentTexture() },
            [this.width, this.height],
          );
          this.device.queue.submit([encoder.finish()]);
          this.freePresentationTextures.push(selected.frame.value);
          if (selected.frame.midpoint) this.diagnosticMidpoints++;
          else this.diagnosticOriginals++;
          this.recordDisplayedFrame();
        }
      }
    } catch (error) { this.fail(error as Error); }
    this.animationFrameId = requestAnimationFrame(this.renderLoop);
  };

  private getTargetFrameRate(): number {
    if (this.frameRateMode === 'auto') return this.autoFrameRate;
    if (this.frameRateMode === 'x2') {
      return Math.max(24, Math.min(240, 2000 / this.sourceFrameDurationMs));
    }
    if (this.frameRateMode === 'custom') {
      return Math.max(24, Math.min(240, this.customFrameRate));
    }
    return Number(this.frameRateMode);
  }

  private encodeDisplay(encoder: GPUCommandEncoder, group: GPUBindGroup, view?: GPUTextureView): void {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: view ?? this.context.getCurrentTexture().createView(),
        loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(this.displayPipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
  }

  private recordDisplayedFrame(): void {
    this.diagnosticFrames++;
    const elapsed = performance.now() - this.diagnosticStartedAt;
    if (elapsed >= 1000) {
      const fps = this.diagnosticFrames * 1000 / elapsed;
      const sourceFps = 1000 / this.sourceFrameDurationMs;
      const targetFps = this.getTargetFrameRate();
      const targetLabel = targetFps.toFixed(0);
      const cachedFrameCount = this.latestPhaseCount;
      const analysis = this.activeMotionPipeline;
      const analysisScale = Math.round(analysis.analysisWidth * 100 / this.width);
      this.diagnosticFrames = 0;
      this.onProgress?.(
        `🟢 MVT_LQ WGSL 補幀中 · ${fps.toFixed(0)} FPS · target ${targetLabel} · src ${sourceFps.toFixed(1)} · ` +
        `analyse ${analysisScale}% ${analysis.analysisWidth}×${analysis.analysisHeight} · ` +
        `flow ${this.latestFlowMs.toFixed(0)} ms · synth ${this.latestSynthesisMs.toFixed(0)} ms · ` +
        `cache ${cachedFrameCount} · skip ${this.diagnosticSkippedSourceFrames}` +
        ` · orig ${this.diagnosticOriginals} · mid ${this.diagnosticMidpoints} · miss ${this.diagnosticMissed}`,
      );
      this.diagnosticSkippedSourceFrames = 0;
      this.diagnosticOriginals = this.diagnosticMidpoints = this.diagnosticMissed = 0;
      this.diagnosticStartedAt = performance.now();
    }
    if (!this.firstFrameRendered) {
      this.firstFrameRendered = true;
      this.onProgress?.('🟢 MVT_LQ WGSL 補幀中');
      this.onFirstFrameRendered?.();
    }
  }

  public updateConfiguration(options: {
    effects: EnhancementEffect[];
    targetDimensions: Dimensions;
    frameRateMode: InterpolationFrameRateMode;
    customFrameRate: number;
  }): void {
    if (this.frameRateMode !== options.frameRateMode || this.customFrameRate !== options.customFrameRate) {
      this.resetPresentations();
    }
    this.frameRateMode = options.frameRateMode;
    this.customFrameRate = options.customFrameRate;

  }
  private handleSeeking = (): void => { this.resetPresentations(); };

  public updateVideoSource(video: HTMLVideoElement): void {
    this.video.removeEventListener('seeking', this.handleSeeking);
    if (this.videoFrameCallbackId !== null) this.video.cancelVideoFrameCallback(this.videoFrameCallbackId);
    this.video = video;
    this.resetPresentations();
    this.previousCallbackMediaTime = null;
    this.video.addEventListener('seeking', this.handleSeeking);
    this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.video.removeEventListener('seeking', this.handleSeeking);
    this.resetPresentations();
    this.presentationTextures.forEach(texture => texture.destroy());
    if (this.videoFrameCallbackId !== null) this.video.cancelVideoFrameCallback(this.videoFrameCallbackId);
    if (this.animationFrameId !== null) cancelAnimationFrame(this.animationFrameId);
    this.rgbaFrames.forEach(texture => texture.destroy());
    this.pyramids.forEach(pyramid => pyramid.destroy());
    this.motionPipelines.forEach(pipeline => pipeline.destroy());

    this.context.unconfigure();
    this.device.destroy();
  }

  private fail(error: Error): void { if (!this.destroyed) this.onError?.(error); }

  private ensurePresentationTextures(required: number): void {
    // Allocate only what this pair needs. Bound snapshot storage to 192 MiB,
    // allowing at least four native-size textures for high-resolution inputs.
    const capacity = Math.max(4, Math.min(64, Math.floor(192 * 1024 * 1024 / (this.width * this.height * 4))));
    while (this.freePresentationTextures.length < required && this.presentationTextures.length < capacity) {
      const texture = this.device.createTexture({
        size: [this.width, this.height], format: navigator.gpu.getPreferredCanvasFormat(),
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      this.presentationTextures.push(texture);
      this.freePresentationTextures.push(texture);
    }
  }

  private resetPresentations(): void {
    this.presentationEpoch++;
    this.presentationClockStarted = false;
    this.presentations.clear();
    this.freePresentationTextures.length = 0;
    this.freePresentationTextures.push(...this.presentationTextures);
    this.previousMediaTime = null;
    this.latestPhaseCount = 0;
  }

  private bufferPair(start: number, end: number, phases: OutputPhase[]): void {
    // Two source intervals of fixed media-time delay give the GPU one full
    // source interval to finish. Snapshots survive subsequent ping-pong writes.
    if (!this.presentationClockStarted) {
      this.presentationDelay = 2 * (end - start);
      this.presentationClockStarted = true;
    }
    const epoch = this.presentationEpoch;
    const frames: TimedPresentation<GPUTexture>[] = [];
    this.latestPhaseCount = phases.filter(sample => sample.phase > 1e-6).length;
    for (const sample of phases) {
      const texture = this.freePresentationTextures.pop()!;
      const encoder = this.device.createCommandEncoder();
      const intermediate = sample.phase > 1e-6;
      if (intermediate) {
        if (!this.activeBlockFps || !this.activeBlockFpsDisplayGroup) {
          throw new Error('MVT BlockFPS was used before automatic calibration completed.');
        }
        this.activeBlockFps.encode(
          encoder, this.pyramids[this.pairPreviousIndex], this.pyramids[this.pairCurrentIndex],
          this.activeMotionPipeline.backwardRecalculator.vectors,
          this.activeMotionPipeline.forwardRecalculator.vectors,
          Math.max(1, Math.min(255, Math.round(sample.phase * 256))),
        );
      }
      this.encodeDisplay(encoder, intermediate ? this.activeBlockFpsDisplayGroup!
        : this.originalDisplayGroups[this.pairPreviousIndex], texture.createView());
      // Submit before the next encode writes the shared BlockFPS uniforms.
      // Each output is copied into its own snapshot before scratch textures are reused.
      this.device.queue.submit([encoder.finish()]);
      frames.push({ value: texture, time: sample.time, ready: false, midpoint: intermediate });
    }
    this.presentations.frames.push(...frames);
    void this.device.queue.onSubmittedWorkDone().then(() => {
      if (!this.destroyed && epoch === this.presentationEpoch) frames.forEach(frame => { frame.ready = true; });
    }).catch(error => this.fail(error as Error));
  }
}
