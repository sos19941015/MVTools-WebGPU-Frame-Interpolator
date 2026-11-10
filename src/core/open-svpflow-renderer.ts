import type { Dimensions, EnhancementEffect, InterpolationFrameRateMode, MotionAnalysisQuality } from '../types';

interface OpenSvpflowRendererOptions {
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

/**
 * Browser adapter for open-svpflow's public WASM API.
 *
 * The analysis and interpolation algorithms live in the vendored Apache-2.0
 * project. This adapter intentionally owns only browser-frame capture, YUV
 * conversion, timing, and canvas presentation; it contains no legacy engine code.
 */
export class OpenSvpflowRenderer {
  public readonly analysisQuality: MotionAnalysisQuality;
  public readonly frameRateMode: InterpolationFrameRateMode;
  public readonly customFrameRate: number;

  private video: HTMLVideoElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly output: CanvasRenderingContext2D;
  private readonly capture: HTMLCanvasElement;
  private readonly captureContext: CanvasRenderingContext2D;
  private readonly width: number;
  private readonly height: number;
  private readonly sourceWidth: number;
  private readonly sourceHeight: number;
  private readonly targetFps: number;
  private readonly onError?: (error: Error) => void;
  private readonly onFirstFrameRendered?: () => void;
  private readonly onProgress?: (stage: string | null) => void;

  private worker!: MessagePort;
  private workerHost?: HTMLIFrameElement;
  private workerTimeout?: number;
  private workerReady = false;
  private workerBusy = false;
  private callbackId: number | null = null;
  private destroyed = false;
  private firstFrameRendered = false;
  private startedAt = performance.now();
  private renderedFrames = 0;
  private skippedPairs = 0;
  private latePairs = 0;
  private workerMs = 0;
  private workerSamples = 0;
  private pendingSource?: Uint8ClampedArray;
  private lastMediaTime?: number;
  private midpointTime = 0;
  private sourceGaps = 0;
  private lastPresentedFrames?: number;
  private submittedFrame?: number;
  private frameDeadline = 0;
  private midpointTimer?: number;

  private constructor(options: OpenSvpflowRendererOptions) {
    this.video = options.video;
    this.canvas = options.canvas;
    this.sourceWidth = options.video.videoWidth;
    this.sourceHeight = options.video.videoHeight;
    ({ width: this.width, height: this.height } = analysisDimensions(
      this.sourceWidth, this.sourceHeight, options.analysisQuality ?? 'stable',
    ));
    if ((this.width & 1) !== 0 || (this.height & 1) !== 0 || this.width < 32 || this.height < 32) {
      throw new Error('open-svpflow needs an even video resolution of at least 32×32.');
    }
    this.canvas.width = this.width;
    this.canvas.height = this.height;
    const output = this.canvas.getContext('2d', { alpha: false });
    const capture = document.createElement('canvas');
    capture.width = this.width;
    capture.height = this.height;
    const captureContext = capture.getContext('2d', { willReadFrequently: true, alpha: false });
    if (!output || !captureContext) throw new Error('Unable to create the canvas contexts required by open-svpflow.');
    this.output = output;
    this.capture = capture;
    this.captureContext = captureContext;
    this.analysisQuality = options.analysisQuality ?? 'stable';
    this.frameRateMode = options.frameRateMode ?? 'x2';
    this.customFrameRate = options.customFrameRate ?? 60;
    this.targetFps = targetFrameRate(this.frameRateMode, this.customFrameRate, 24);
    this.onError = options.onError;
    this.onFirstFrameRendered = options.onFirstFrameRendered;
    this.onProgress = options.onProgress;
  }

  public static async create(options: OpenSvpflowRendererOptions): Promise<OpenSvpflowRenderer> {
    options.onProgress?.('正在載入 open-svpflow WASM…');
    const renderer = new OpenSvpflowRenderer(options);
    void renderer.initializeWorker().catch(error => renderer.fail(error as Error));
    renderer.start();
    options.onProgress?.(null);
    return renderer;
  }

  private async initializeWorker(): Promise<void> {
    const url = chrome.runtime.getURL('open-svpflow-host.html');
    const host = document.createElement('iframe');
    host.hidden = true;
    host.src = url;
    this.workerHost = host;
    const channel = new MessageChannel();
    this.worker = channel.port1;
    await new Promise<void>((resolve, reject) => {
      const timeout = this.workerTimeout = window.setTimeout(() => reject(new Error(
        'open-svpflow Worker 初始化逾時；請重新載入擴充套件後再試。',
      )), 8_000);
      this.worker.onmessage = (event: MessageEvent<{ type: string; rgba?: ArrayBuffer; message?: string; workMs?: number }>) => {
        if (event.data.type === 'ready') { window.clearTimeout(timeout); this.workerReady = true; resolve(); return; }
        if (event.data.type === 'idle') {
          this.workerBusy = false;
          if (event.data.workMs !== undefined) {
            this.workerMs += event.data.workMs;
            this.workerSamples++;
          }
          return;
        }
        if (event.data.type === 'frame' && event.data.rgba) {
          if (this.frameDeadline > performance.now() && !this.video.paused && !this.video.seeking) {
            const rgba = new Uint8ClampedArray(event.data.rgba);
            this.midpointTimer = window.setTimeout(() => {
              this.midpointTimer = undefined;
              if (performance.now() >= this.frameDeadline) { this.latePairs++; return; }
              if (this.video.paused || this.video.seeking) return;
              this.drawRgba(rgba);
              this.renderedFrames++;
            }, Math.max(0, this.midpointTime - performance.now()));
          } else {
            if (this.frameDeadline) this.latePairs++;
          }
          return;
        }
        this.workerBusy = false;
        window.clearTimeout(timeout);
        const error = new Error(event.data.message || 'open-svpflow worker failed.');
        if (this.workerReady) this.fail(error);
        else reject(error);
      };
      host.addEventListener('load', () => {
        if (!this.destroyed) {
          host.contentWindow?.postMessage('open-svpflow:connect', new URL(url).origin, [channel.port2]);
        }
      }, { once: true });
      this.worker.postMessage({ type: 'init', width: this.width, height: this.height,
        targetFps: this.targetFps, exact: this.analysisQuality === 'exact' });
      document.documentElement.append(host);
    });
  }

  private start(): void {
    this.video.addEventListener('seeking', this.handleSeeking);
    this.video.addEventListener('pause', this.flushSource);
    this.video.addEventListener('ended', this.flushSource);
    this.callbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
  }

  private handleVideoFrame = (_now: DOMHighResTimeStamp, metadata: VideoFrameCallbackMetadata): void => {
    if (this.destroyed) return;
    try {
      if (this.video.videoWidth !== this.sourceWidth || this.video.videoHeight !== this.sourceHeight) {
        throw new Error('Video resolution changed. Restart open-svpflow to rebuild its frame buffers.');
      }
      const rgba = this.captureRgba();
      if (this.frameDeadline && (this.workerBusy || this.midpointTimer !== undefined)) this.latePairs++;
      window.clearTimeout(this.midpointTimer);
      this.midpointTimer = undefined;
      this.frameDeadline = 0;
      const interval = this.lastMediaTime === undefined ? 0 :
        (metadata.mediaTime - this.lastMediaTime) * 1000 / this.video.playbackRate;
      const previousFrame = this.lastPresentedFrames;
      const frameAdvance = previousFrame === undefined ? 0 : metadata.presentedFrames - previousFrame;
      if (previousFrame !== undefined && frameAdvance !== 1) this.sourceGaps++;
      // A single missed callback still leaves a usable pair. Estimate the
      // next display slot from one source frame, not the entire gap.
      const frameInterval = interval / Math.max(1, frameAdvance);
      const usablePair = frameAdvance >= 1 && frameAdvance <= 2 &&
        frameInterval >= 12 && frameInterval <= 80 && interval <= 100;
      const canInterpolate = this.workerReady && !this.video.paused && !this.video.seeking;
      this.drawRgba(canInterpolate && usablePair ? this.pendingSource ?? rgba : rgba);
      this.pendingSource = canInterpolate ? rgba : undefined;
      this.lastMediaTime = metadata.mediaTime;
      this.lastPresentedFrames = metadata.presentedFrames;
      if (this.workerReady && !this.workerBusy) {
        if (canInterpolate && usablePair && this.submittedFrame === previousFrame) {
          const displayTime = Math.max(_now, metadata.expectedDisplayTime);
          this.midpointTime = displayTime + frameInterval / 2;
          this.frameDeadline = displayTime + frameInterval - 5;
        }
        this.submittedFrame = metadata.presentedFrames;
        // Keep the original pixels for the delayed source frame on the page.
        const pixels = rgba.slice();
        this.workerBusy = true;
        this.worker.postMessage({ type: 'frame', rgba: pixels.buffer, mediaTime: metadata.mediaTime,
          interpolate: this.frameDeadline > 0 }, [pixels.buffer]);
      } else {
        this.skippedPairs++;
      }
      this.reportProgress();
    } catch (error) {
      this.fail(error as Error);
      return;
    }
    this.callbackId = this.video.requestVideoFrameCallback(this.handleVideoFrame);
  };

  private captureRgba(): Uint8ClampedArray {
    this.captureContext.drawImage(this.video, 0, 0, this.width, this.height);
    const rgba = this.captureContext.getImageData(0, 0, this.width, this.height).data;
    return rgba;
  }

  private drawRgba(rgba: Uint8ClampedArray): void {
    this.output.putImageData(new ImageData(rgba, this.width, this.height), 0, 0);
    if (!this.firstFrameRendered) { this.firstFrameRendered = true; this.onFirstFrameRendered?.(); }
  }

  private reportProgress(): void {
    const elapsed = performance.now() - this.startedAt;
    if (elapsed < 1000) return;
    const fps = this.renderedFrames * 1000 / elapsed;
    const target = this.frameRateMode === 'x2' ? '×2' : this.targetFps;
    const work = this.workerSamples ? (this.workerMs / this.workerSamples).toFixed(1) + ' ms' : '—';
    if (this.workerReady) this.onProgress?.(`🟢 open-svpflow 補幀中 · ${fps.toFixed(0)} 補幀/秒 · target ${target} · Worker ${work} · busy ${this.skippedPairs} · late ${this.latePairs} · gap ${this.sourceGaps}`);
    this.startedAt = performance.now();
    this.renderedFrames = 0;
    this.skippedPairs = 0;
    this.latePairs = 0;
    this.sourceGaps = 0;
    this.workerMs = 0;
    this.workerSamples = 0;
  }

  private handleSeeking = (): void => this.resetTimeline();

  private flushSource = (): void => {
    if (this.pendingSource) this.drawRgba(this.pendingSource);
    this.resetTimeline();
  };

  private resetTimeline(): void {
    window.clearTimeout(this.midpointTimer);
    this.midpointTimer = undefined;
    this.frameDeadline = 0;
    this.pendingSource = undefined;
    this.lastMediaTime = undefined;
    this.lastPresentedFrames = undefined;
    this.submittedFrame = undefined;
  }

  public updateConfiguration(_options: { effects: EnhancementEffect[]; targetDimensions: Dimensions; frameRateMode: InterpolationFrameRateMode; customFrameRate: number }): void {
    // Smoother configuration is immutable. VideoEnhancer recreates this renderer on setting changes.
  }

  public updateVideoSource(video: HTMLVideoElement): void {
    this.video.removeEventListener('seeking', this.handleSeeking);
    this.video.removeEventListener('pause', this.flushSource);
    this.video.removeEventListener('ended', this.flushSource);
    if (this.callbackId !== null) this.video.cancelVideoFrameCallback(this.callbackId);
    this.video = video;
    this.resetTimeline();
    this.start();
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.video.removeEventListener('seeking', this.handleSeeking);
    this.video.removeEventListener('pause', this.flushSource);
    this.video.removeEventListener('ended', this.flushSource);
    this.resetTimeline();
    if (this.callbackId !== null) this.video.cancelVideoFrameCallback(this.callbackId);
    window.clearTimeout(this.workerTimeout);
    this.worker?.close();
    this.workerHost?.remove();
  }

  private fail(error: Error): void { if (!this.destroyed) this.onError?.(error); }
}

function targetFrameRate(mode: InterpolationFrameRateMode, custom: number, sourceFps: number): number {
  if (mode === 'x2') return Math.round(sourceFps * 2);
  if (mode === 'auto') return 60;
  if (mode === 'custom') return Math.max(24, Math.min(240, Math.round(custom)));
  return Number(mode);
}

function analysisDimensions(width: number, height: number, quality: MotionAnalysisQuality): Dimensions {
  const longest = quality === 'exact' ? 480 : 320;
  const scale = Math.min(1, longest / Math.max(width, height));
  return {
    width: Math.max(32, Math.floor(width * scale / 2) * 2),
    height: Math.max(32, Math.floor(height * scale / 2) * 2),
  };
}
