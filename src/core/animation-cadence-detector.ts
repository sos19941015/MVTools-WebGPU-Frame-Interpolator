export type CadenceFrameKind = 'unique' | 'duplicate' | 'unavailable';

const SAMPLE_WIDTH = 64;
const SAMPLE_HEIGHT = 36;
const MAX_MEAN_LUMA_DELTA = 0.45;
const MAX_RMS_LUMA_DELTA = 1.2;
const MAX_SINGLE_LUMA_DELTA = 8;

/**
 * Conservatively identifies exact/near-exact animation holds after scaling the
 * decoded frame to a tiny image. The strict thresholds favour a missed hold
 * over incorrectly removing real motion such as a blink or lip movement.
 */
export function areAnimationFramesEquivalent(previous: Uint8Array, current: Uint8Array): boolean {
  if (previous.length !== current.length || previous.length === 0) return false;

  let absoluteDelta = 0;
  let squaredDelta = 0;
  let maximumDelta = 0;
  for (let index = 0; index < previous.length; index++) {
    const delta = Math.abs(previous[index] - current[index]);
    absoluteDelta += delta;
    squaredDelta += delta * delta;
    maximumDelta = Math.max(maximumDelta, delta);
  }

  const meanDelta = absoluteDelta / previous.length;
  const rmsDelta = Math.sqrt(squaredDelta / previous.length);
  return meanDelta <= MAX_MEAN_LUMA_DELTA &&
    rmsDelta <= MAX_RMS_LUMA_DELTA &&
    maximumDelta <= MAX_SINGLE_LUMA_DELTA;
}

export class AnimationCadenceDetector {
  private readonly context: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
  private previousLuma: Uint8Array | null = null;
  private disabled = false;

  public constructor() {
    const canvas = typeof OffscreenCanvas !== 'undefined'
      ? new OffscreenCanvas(SAMPLE_WIDTH, SAMPLE_HEIGHT)
      : Object.assign(document.createElement('canvas'), { width: SAMPLE_WIDTH, height: SAMPLE_HEIGHT });
    this.context = canvas.getContext('2d', { willReadFrequently: true }) as
      CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
  }

  public classify(video: HTMLVideoElement): CadenceFrameKind {
    if (this.disabled || !this.context) return 'unavailable';

    try {
      this.context.drawImage(video, 0, 0, SAMPLE_WIDTH, SAMPLE_HEIGHT);
      const rgba = this.context.getImageData(0, 0, SAMPLE_WIDTH, SAMPLE_HEIGHT).data;
      const luma = new Uint8Array(SAMPLE_WIDTH * SAMPLE_HEIGHT);
      for (let pixel = 0, rgbaIndex = 0; pixel < luma.length; pixel++, rgbaIndex += 4) {
        luma[pixel] = (77 * rgba[rgbaIndex] + 150 * rgba[rgbaIndex + 1] + 29 * rgba[rgbaIndex + 2]) >> 8;
      }

      if (this.previousLuma && areAnimationFramesEquivalent(this.previousLuma, luma)) {
        return 'duplicate';
      }
      this.previousLuma = luma;
      return 'unique';
    } catch (error) {
      // Cross-origin/DRM media can prohibit pixel readback even when the regular
      // WebGPU presentation path remains usable. Disable cadence detection only.
      this.disabled = true;
      this.previousLuma = null;
      console.warn('[MVToolsWebGPU] Animation cadence detection is unavailable:', error);
      return 'unavailable';
    }
  }

  public reset(): void {
    this.previousLuma = null;
  }
}
