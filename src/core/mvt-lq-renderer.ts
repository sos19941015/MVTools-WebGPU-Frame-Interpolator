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
import { AnimationCadenceDetector } from './animation-cadence-detector';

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

export class MVToolsRenderer {
  private static readonly PHASE_CACHE_SIZE = 4;
  private video: HTMLVideoElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly width: number;
  private readonly height: number;
  private readonly rgbaFrames: [GPUTexture, GPUTexture];
  private readonly pyramids: [MVTSuperPyramid, MVTSuperPyramid];
  private readonly backwardAnalyser: MVTLqAnalyser;
  private readonly forwardAnalyser: MVTLqAnalyser;
  private readonly backwardRecalculator: MVTLqRecalculator;
  private readonly forwardRecalculator: MVTLqRecalculator;
  private readonly blockFps: MVTLqBlockFps;
  private readonly phaseCache: Array<{ blockFps: MVTLqBlockFps; displayGroup: GPUBindGroup }>;
  private readonly displayPipeline: GPURenderPipeline;
  private readonly blockFpsDisplayGroup: GPUBindGroup;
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
  private pairDurationMs = 1000 / 24;
  private pairCurrentMediaTime = 0;
  private pairCurrentDisplayTimeMs = 0;
  private pairReady = false;
  private previousMediaTime: number | null = null;
  private previousCallbackMediaTime: number | null = null;
  private sourceFrameDurationMs = 1000 / 24;
  private frameRateMode: InterpolationFrameRateMode;
  private customFrameRate: number;
  private nextRenderAt = 0;
  private previousAnimationFrameTime = 0;
  private displayRefreshIntervalMs = 1000 / 60;
  public readonly analysisQuality: MotionAnalysisQuality;
  private latestFlowMs = 0;
  private latestSynthesisMs = 0;
  private flowGeneration = 0;
  private x2MidpointGeneration = -1;
  private x2PresentedGeneration = -1;
  private x2PresentedSlot = -1;
  private cachedPairGeneration = -1;
  private cachedPhases: Array<{ phase: number; time256: number; cacheIndex: number }> = [];
  private flowJobsInFlight = 0;
  private displayInFlight = false;
  private firstFrameRendered = false;
  private diagnosticStartedAt = performance.now();
  private diagnosticFrames = 0;
  private diagnosticSkippedSourceFrames = 0;
  private diagnosticDuplicateSourceFrames = 0;
  private latestCadenceLength = 1;
  private readonly cadenceDetector = new AnimationCadenceDetector();
  private destroyed = false;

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
    context.configure({ device, format, alphaMode: 'opaque' });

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
    this.onProgress?.('正在建立 MVT_LQ Analyse…');
    const sliceWidth = this.analysisQuality === 'exact' ? 0 : 1;
    this.backwardAnalyser = new MVTLqAnalyser(device, this.pyramids[0].levels, sliceWidth, useSubgroups);
    this.forwardAnalyser = new MVTLqAnalyser(device, this.pyramids[0].levels, sliceWidth, useSubgroups);
    this.onProgress?.('正在建立 MVT_LQ Recalculate…');
    this.backwardRecalculator = new MVTLqRecalculator(device, this.width, this.height, useSubgroups);
    this.forwardRecalculator = new MVTLqRecalculator(device, this.width, this.height, useSubgroups);
    this.onProgress?.('正在建立 MVT_LQ BlockFPS…');
    this.blockFps = new MVTLqBlockFps(device, this.width, this.height);
    const module = device.createShaderModule({ code: DISPLAY_SHADER });
    this.displayPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vertexMain' },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
    this.blockFpsDisplayGroup = this.createDisplayGroup(this.blockFps.y, this.blockFps.u, this.blockFps.v);
    this.phaseCache = Array.from({ length: MVToolsRenderer.PHASE_CACHE_SIZE }, () => {
      const blockFps = new MVTLqBlockFps(device, this.width, this.height);
      return {
        blockFps,
        displayGroup: this.createDisplayGroup(blockFps.y, blockFps.u, blockFps.v),
      };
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
    this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
    this.animationFrameId = requestAnimationFrame(this.renderLoop);
  }

  private handleVideoFrame = (now: DOMHighResTimeStamp, metadata: VideoFrameCallbackMetadata): void => {
    if (this.destroyed) return;
    let callbackDuration = 0;
    if (this.previousCallbackMediaTime !== null) {
      callbackDuration = (metadata.mediaTime - this.previousCallbackMediaTime) * 1000;
      if (callbackDuration > 5 && callbackDuration < 250) {
        this.sourceFrameDurationMs = this.sourceFrameDurationMs * 0.8 + callbackDuration * 0.2;
      } else {
        this.cadenceDetector.reset();
      }
    }
    this.previousCallbackMediaTime = metadata.mediaTime;

    // Animation authored on twos/threes repeats decoded frames on a 24 fps
    // timeline. Keep the last distinct drawing in the GPU ping-pong pair and
    // let its full hold duration become the interpolation interval.
    const cadenceFrame = this.cadenceDetector.classify(this.video);
    if (cadenceFrame === 'duplicate' && this.frameCount > 0) {
      this.diagnosticDuplicateSourceFrames++;
      this.videoFrameCallbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
      return;
    }
    // WebGPU preserves submission order, so two queued source pairs can safely
    // reuse the ping-pong textures. Keep a third slot as short jitter headroom;
    // dropping every frame that exceeds one source interval creates visible 12 Hz stalls.
    if (this.frameCount > 0 && this.flowJobsInFlight >= 3) {
      this.diagnosticSkippedSourceFrames++;
      // The sampled frame was not admitted to the GPU pair. Re-prime the
      // detector so its reference cannot diverge from the accepted GPU frame.
      this.cadenceDetector.reset();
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
      let synthesisEncoder: GPUCommandEncoder | null = null;
      let flowTiming: { generation: number; startedAt: number } | null = null;
      this.pyramids[nextIndex].encode(encoder, this.rgbaFrames[nextIndex]);
      const observedPairDurationMs = this.previousMediaTime === null
        ? 0
        : (metadata.mediaTime - this.previousMediaTime) * 1000;
      const continuousPair = this.previousMediaTime !== null &&
        observedPairDurationMs > 5 &&
        observedPairDurationMs <= Math.max(this.sourceFrameDurationMs * 3.6, 20);
      if (this.frameCount > 0 && continuousPair) {
        const previousIndex = this.currentFrameIndex;
        this.pairDurationMs = observedPairDurationMs;
        this.latestCadenceLength = Math.max(1, Math.min(
          3,
          Math.round(observedPairDurationMs / this.sourceFrameDurationMs),
        ));
        this.backwardAnalyser.encode(encoder, this.pyramids[previousIndex], this.pyramids[nextIndex]);
        this.backwardRecalculator.encode(
          encoder,
          this.pyramids[previousIndex],
          this.pyramids[nextIndex],
          this.backwardAnalyser.finest,
        );
        this.forwardAnalyser.encode(encoder, this.pyramids[nextIndex], this.pyramids[previousIndex]);
        this.forwardRecalculator.encode(
          encoder,
          this.pyramids[nextIndex],
          this.pyramids[previousIndex],
          this.forwardAnalyser.finest,
        );
        this.pairPreviousIndex = previousIndex;
        this.pairCurrentIndex = nextIndex;
        this.pairCurrentMediaTime = metadata.mediaTime;
        this.pairCurrentDisplayTimeMs = metadata.expectedDisplayTime || now;
        this.pairReady = true;
        const generation = ++this.flowGeneration;
        if (this.frameRateMode === 'x2') {
          synthesisEncoder = this.device.createCommandEncoder();
          this.blockFps.encode(
            synthesisEncoder,
            this.pyramids[previousIndex],
            this.pyramids[nextIndex],
            this.backwardRecalculator.vectors,
            this.forwardRecalculator.vectors,
            128,
          );
          this.x2MidpointGeneration = generation;
          // Source-lock slot 0 in the video callback itself. rVFC and rAF may
          // run in either order during the same refresh; leaving both slots to
          // rAF intermittently skips A and produces only 24-48 distinct frames.
          this.renderOriginal(previousIndex);
          this.x2PresentedGeneration = generation;
          this.x2PresentedSlot = 0;
          this.cachedPairGeneration = -1;
          this.cachedPhases = [];
        } else {
          const targetFps = this.getTargetFrameRate();
          const desiredCachedPhases = targetFps === null
            ? 0
            : Math.max(0, Math.ceil(targetFps * observedPairDurationMs / 1000) - 1);
          // Cache the whole cadence interval or synthesize on demand. Keeping
          // only a subset would repeat cached phases and reintroduce judder.
          const maximumCachedPhases = desiredCachedPhases <= MVToolsRenderer.PHASE_CACHE_SIZE
            ? desiredCachedPhases
            : 0;
          const phases = targetFps === null || targetFps > 120 || this.previousMediaTime === null
            ? []
            : this.getCachedPhases(
              this.previousMediaTime,
              metadata.mediaTime,
              targetFps,
              maximumCachedPhases,
            );
          this.cachedPhases = phases.map((phase, cacheIndex) => ({
            phase,
            time256: Math.max(1, Math.min(255, Math.round(phase * 256))),
            cacheIndex,
          }));
          if (this.cachedPhases.length > 0) synthesisEncoder = this.device.createCommandEncoder();
          for (const cached of this.cachedPhases) {
            this.phaseCache[cached.cacheIndex].blockFps.encode(
              synthesisEncoder!,
              this.pyramids[previousIndex],
              this.pyramids[nextIndex],
              this.backwardRecalculator.vectors,
              this.forwardRecalculator.vectors,
              cached.time256,
            );
          }
          this.cachedPairGeneration = phases.length > 0 ? generation : -1;
        }
        flowTiming = { generation, startedAt: performance.now() };
        this.flowJobsInFlight++;
      } else if (this.frameCount > 0) {
        // Do not analyse across dropped source frames. Large temporal gaps trigger
        // bad-range searches and create a self-amplifying skip/load loop.
        this.pairReady = false;
        this.cachedPairGeneration = -1;
        this.cachedPhases = [];
        this.x2MidpointGeneration = -1;
        this.x2PresentedGeneration = -1;
        this.latestCadenceLength = 1;
      }
      this.device.queue.submit([encoder.finish()]);
      if (flowTiming) {
        const { generation, startedAt } = flowTiming;
        // Fence the motion submission before cached synthesis is queued so the
        // diagnostic can distinguish the two costs without stalling either.
        const motionDone = this.device.queue.onSubmittedWorkDone().then(() => performance.now());
        if (synthesisEncoder) this.device.queue.submit([synthesisEncoder.finish()]);
        const allDone = this.device.queue.onSubmittedWorkDone();
        void Promise.all([motionDone, allDone]).then(([motionCompletedAt]) => {
          this.flowJobsInFlight = Math.max(0, this.flowJobsInFlight - 1);
          if (!this.destroyed) {
            const allCompletedAt = performance.now();
            this.latestFlowMs = motionCompletedAt - startedAt;
            this.latestSynthesisMs = Math.max(0, allCompletedAt - motionCompletedAt);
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

  private renderLoop = (now: DOMHighResTimeStamp): void => {
    if (this.destroyed) return;
    if (this.previousAnimationFrameTime > 0) {
      const refreshInterval = now - this.previousAnimationFrameTime;
      if (refreshInterval > 4 && refreshInterval < 40) {
        this.displayRefreshIntervalMs = this.displayRefreshIntervalMs * 0.8 + refreshInterval * 0.2;
      }
    }
    this.previousAnimationFrameTime = now;
    // x2 is source-locked below: each source pair presents exactly A then A/B.
    // Applying an independently-phased 48 Hz limiter here can skip the midpoint
    // window entirely on a 60 Hz requestAnimationFrame clock.
    if (this.frameRateMode !== 'x2' && !this.shouldRenderAt(now)) {
      this.animationFrameId = requestAnimationFrame(this.renderLoop);
      return;
    }
    // The x2 path only presents cached original/midpoint textures. Waiting for
    // queue.onSubmittedWorkDone() here also waits for the preceding flow pass,
    // which unnecessarily drops the midpoint rAF even when flow meets its
    // 20.8 ms deadline. Other modes still need backpressure because they run a
    // fresh BlockFPS synthesis for every displayed phase.
    if (this.displayInFlight && this.frameRateMode !== 'x2' && !this.hasCachedPresentation()) {
      this.animationFrameId = requestAnimationFrame(this.renderLoop);
      return;
    }
    try {
      if (this.frameCount === 1 || !this.pairReady) {
        if (this.frameRateMode !== 'x2' ||
          this.x2PresentedGeneration !== this.flowGeneration ||
          this.x2PresentedSlot !== 2) {
          this.renderOriginal(this.currentFrameIndex);
          this.x2PresentedGeneration = this.flowGeneration;
          this.x2PresentedSlot = 2;
        }
      } else if (this.frameCount >= 2) {
        // Present one source frame behind real time. video.currentTime is the playback
        // clock, so this remains stable across callback jitter and playbackRate changes.
        const elapsedMediaMs = (this.video.currentTime - this.pairCurrentMediaTime) * 1000;
        const phase = Math.max(0, Math.min(1, elapsedMediaMs / this.pairDurationMs));
        if (this.frameRateMode === 'x2') {
          const elapsedDisplayMs = Math.max(0, now - this.pairCurrentDisplayTimeMs);
          // Pick the rAF nearest to the temporal midpoint. The half-refresh
          // look-ahead is essential for 24 fps sources whose callbacks alternate
          // between two and three refresh intervals on a 60 Hz display.
          const midpointDue = elapsedDisplayMs + this.displayRefreshIntervalMs * 0.5 >=
            this.pairDurationMs * 0.5;
          const slot = this.x2PresentedGeneration !== this.flowGeneration
            ? 0
            : midpointDue ? 1 : 0;
          if (this.x2PresentedGeneration !== this.flowGeneration || this.x2PresentedSlot !== slot) {
            if (slot === 0) {
              this.renderOriginal(this.pairPreviousIndex);
            } else if (this.x2MidpointGeneration === this.flowGeneration) {
              this.submitDisplay(this.blockFpsDisplayGroup);
            } else {
              this.renderInterpolated(128);
            }
            this.x2PresentedGeneration = this.flowGeneration;
            this.x2PresentedSlot = slot;
          }
        } else if (this.hasCachedPresentation()) {
          this.renderNearestCachedPhase(phase);
        } else if (phase <= 0) this.renderOriginal(this.pairPreviousIndex);
        else if (phase >= 1) this.renderOriginal(this.pairCurrentIndex);
        else this.renderInterpolated(Math.max(1, Math.min(255, Math.round(phase * 256))));
      }
    } catch (error) {
      this.fail(error as Error);
      return;
    }
    this.animationFrameId = requestAnimationFrame(this.renderLoop);
  };

  private shouldRenderAt(now: DOMHighResTimeStamp): boolean {
    const targetFps = this.getTargetFrameRate();
    if (targetFps === null) return true;
    const interval = 1000 / targetFps;
    if (this.nextRenderAt === 0 || now - this.nextRenderAt > interval * 4) {
      this.nextRenderAt = now;
    }
    if (now + 0.25 < this.nextRenderAt) return false;
    do {
      this.nextRenderAt += interval;
    } while (this.nextRenderAt <= now);
    return true;
  }

  private getTargetFrameRate(): number | null {
    if (this.frameRateMode === 'auto') return null;
    if (this.frameRateMode === 'x2') {
      return Math.max(24, Math.min(240, 2000 / this.sourceFrameDurationMs));
    }
    if (this.frameRateMode === 'custom') {
      return Math.max(24, Math.min(240, this.customFrameRate));
    }
    return Number(this.frameRateMode);
  }

  private getCachedPhases(
    previousMediaTime: number,
    currentMediaTime: number,
    targetFps: number,
    maximumPhases: number,
  ): number[] {
    if (targetFps <= 0 || maximumPhases <= 0 || currentMediaTime <= previousMediaTime) return [];
    const targetInterval = 1 / targetFps;
    const pairDuration = currentMediaTime - previousMediaTime;
    const firstTick = Math.floor(previousMediaTime / targetInterval + 1e-6) + 1;
    const phases: number[] = [];
    for (let tick = firstTick; phases.length < maximumPhases; tick++) {
      const timestamp = tick * targetInterval;
      if (timestamp >= currentMediaTime - 1e-6) break;
      const phase = (timestamp - previousMediaTime) / pairDuration;
      if (phase > 0 && phase < 1) phases.push(phase);
    }
    return phases;
  }

  private hasCachedPresentation(): boolean {
    return this.frameRateMode !== 'x2' &&
      this.cachedPairGeneration === this.flowGeneration &&
      this.cachedPhases.length > 0;
  }

  private renderNearestCachedPhase(phase: number): void {
    let nearestDistance = phase;
    let nearestGroup = this.originalDisplayGroups[this.pairPreviousIndex];
    for (const cached of this.cachedPhases) {
      const distance = Math.abs(phase - cached.phase);
      if (distance < nearestDistance) {
        nearestDistance = distance;
        nearestGroup = this.phaseCache[cached.cacheIndex].displayGroup;
      }
    }
    if (1 - phase < nearestDistance) {
      nearestGroup = this.originalDisplayGroups[this.pairCurrentIndex];
    }
    this.submitDisplay(nearestGroup);
  }

  private renderOriginal(index: 0 | 1): void {
    this.submitDisplay(this.originalDisplayGroups[index]);
  }

  private renderInterpolated(time256: number): void {
    const encoder = this.device.createCommandEncoder();
    this.blockFps.encode(
      encoder,
      this.pyramids[this.pairPreviousIndex],
      this.pyramids[this.pairCurrentIndex],
      this.backwardRecalculator.vectors,
      this.forwardRecalculator.vectors,
      time256,
    );
    this.encodeDisplay(encoder, this.blockFpsDisplayGroup);
    this.device.queue.submit([encoder.finish()]);
    this.trackDisplaySubmission();
    this.recordDisplayedFrame();
  }

  private submitDisplay(group: GPUBindGroup): void {
    const encoder = this.device.createCommandEncoder();
    this.encodeDisplay(encoder, group);
    this.device.queue.submit([encoder.finish()]);
    // Cached paths only read prepared output textures and all later overwrites
    // remain queue-ordered. Per-frame completion promises add main-thread jitter and
    // make source-frame admission depend on presentation callbacks.
    if (this.frameRateMode !== 'x2' && !this.hasCachedPresentation()) {
      this.trackDisplaySubmission();
    }
    this.recordDisplayedFrame();
  }

  private trackDisplaySubmission(): void {
    this.displayInFlight = true;
    void this.device.queue.onSubmittedWorkDone().then(() => {
      if (!this.destroyed) this.displayInFlight = false;
    }).catch(error => this.fail(error as Error));
  }

  private encodeDisplay(encoder: GPUCommandEncoder, group: GPUBindGroup): void {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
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
      const targetLabel = targetFps === null ? 'auto' : targetFps.toFixed(0);
      const cachedFrameCount = this.frameRateMode === 'x2' &&
        this.x2MidpointGeneration === this.flowGeneration ? 1 : this.cachedPhases.length;
      this.diagnosticFrames = 0;
      this.onProgress?.(
        `🟢 MVT_LQ WGSL 補幀中 · ${fps.toFixed(0)} FPS · target ${targetLabel} · src ${sourceFps.toFixed(1)} · ` +
        `flow ${this.latestFlowMs.toFixed(0)} ms · synth ${this.latestSynthesisMs.toFixed(0)} ms · ` +
        `cache ${cachedFrameCount} · hold x${this.latestCadenceLength} · ` +
        `dup ${this.diagnosticDuplicateSourceFrames} · skip ${this.diagnosticSkippedSourceFrames}`,
      );
      this.diagnosticSkippedSourceFrames = 0;
      this.diagnosticDuplicateSourceFrames = 0;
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
    if (this.frameRateMode !== options.frameRateMode) {
      this.x2PresentedGeneration = -1;
      this.x2PresentedSlot = -1;
    }
    this.frameRateMode = options.frameRateMode;
    this.customFrameRate = options.customFrameRate;
    this.nextRenderAt = 0;
  }
  public updateVideoSource(video: HTMLVideoElement): void {
    this.video = video;
    this.cadenceDetector.reset();
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    if (this.videoFrameCallbackId !== null) this.video.cancelVideoFrameCallback(this.videoFrameCallbackId);
    if (this.animationFrameId !== null) cancelAnimationFrame(this.animationFrameId);
    this.rgbaFrames.forEach(texture => texture.destroy());
    this.pyramids.forEach(pyramid => pyramid.destroy());
    this.backwardAnalyser.destroy();
    this.forwardAnalyser.destroy();
    this.backwardRecalculator.destroy();
    this.forwardRecalculator.destroy();
    this.blockFps.destroy();
    this.phaseCache.forEach(cache => cache.blockFps.destroy());
    this.context.unconfigure();
    this.device.destroy();
  }

  private fail(error: Error): void { if (!this.destroyed) this.onError?.(error); }
}
