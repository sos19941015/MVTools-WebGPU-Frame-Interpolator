import init, { WasmAnalyser, WasmSmoother, WasmSuper, type WasmSuperFrame } from '../wasm/open_svpflow';

const workerScope = self as unknown as { postMessage(message: unknown, transfer: Transferable[]): void };

type InitMessage = { type: 'init'; width: number; height: number; targetFps: number; exact: boolean };
type FrameMessage = { type: 'frame'; rgba: ArrayBuffer; mediaTime: number; interpolate?: boolean };

let superBuilder: WasmSuper;
let analyser: WasmAnalyser;
let smoother: WasmSmoother;
let previous: WasmSuperFrame | null = null;
let previousTime: number | null = null;
let sourceIndex = 0;
const sourceRate = 24;
let targetRate = 60;

self.onmessage = async (event: MessageEvent<InitMessage | FrameMessage>) => {
  try {
    if (event.data.type === 'init') {
      await init();
      const { width, height, targetFps, exact } = event.data;
      targetRate = targetFps;
      superBuilder = new WasmSuper(width, height, 1);
      const block = exact ? 16 : 32;
      analyser = new WasmAnalyser(superBuilder, block, block, 0, 3);
      smoother = new WasmSmoother(analyser, width, height, sourceRate, 1, 1_000_000,
        `{rate:{abs:true,num:${targetFps},den:1},algo:13}`);
      self.postMessage({ type: 'ready' });
      return;
    }

    const started = performance.now();
    let workMs: number | undefined;
    const width = superBuilder.width();
    const height = superBuilder.height();
    const yuv = rgbaToYuv420(new Uint8ClampedArray(event.data.rgba), width, height);
    const current = superBuilder.build(yuv);
    if (previous && previousTime !== null) {
      const duration = (event.data.mediaTime - previousTime) * 1000;
      if (event.data.interpolate !== false && duration > 5 && duration < 250) {
        const vectors = analyser.analyse(previous, current);
        smoother.set_vectors(sourceIndex - 1, vectors);
        smoother.set_source(sourceIndex, yuv);
        // Use the same fixed time base as WasmSmoother. Wall-clock gaps
        // between submitted frames must not move the output into a future pair.
        const start = (sourceIndex - 1) * targetRate / sourceRate;
        const end = sourceIndex * targetRate / sourceRate;
        const outputFrame = Math.max(Math.floor(start) + 1, Math.min(
          Math.ceil(end) - 1, Math.round((start + end) / 2),
        ));
        if (outputFrame < end) {
          smoother.render(outputFrame);
          const output = yuv420ToRgba(smoother.output(), width, height);
          workerScope.postMessage({ type: 'frame', rgba: output.buffer }, [output.buffer]);
        }
        smoother.forget_before(Math.max(0, sourceIndex - 2));
        workMs = performance.now() - started;
      } else {
        smoother.forget_before(sourceIndex);
        smoother.set_source(sourceIndex, yuv);
      }
      previous.free();
    } else {
      smoother.set_source(0, yuv);
    }
    previous = current;
    previousTime = event.data.mediaTime;
    sourceIndex++;
    self.postMessage({ type: 'idle', workMs });
  } catch (error) {
    self.postMessage({ type: 'error', message: error instanceof Error ? error.message : String(error) });
  }
};

function rgbaToYuv420(rgba: Uint8ClampedArray, width: number, height: number): Uint8Array {
  const luma = width * height;
  const output = new Uint8Array(luma + luma / 2);
  const u = output.subarray(luma, luma + luma / 4);
  const v = output.subarray(luma + luma / 4);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = (y * width + x) * 4;
    output[y * width + x] = clampByte(0.257 * rgba[i] + 0.504 * rgba[i + 1] + 0.098 * rgba[i + 2] + 16);
    if ((x & 1) === 0 && (y & 1) === 0) {
      let cb = 0; let cr = 0;
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
        const p = ((y + dy) * width + x + dx) * 4;
        cb += -0.148 * rgba[p] - 0.291 * rgba[p + 1] + 0.439 * rgba[p + 2] + 128;
        cr += 0.439 * rgba[p] - 0.368 * rgba[p + 1] - 0.071 * rgba[p + 2] + 128;
      }
      const c = (y / 2) * (width / 2) + x / 2;
      u[c] = clampByte(cb / 4); v[c] = clampByte(cr / 4);
    }
  }
  return output;
}

function yuv420ToRgba(yuv: Uint8Array, width: number, height: number): Uint8ClampedArray {
  const luma = width * height;
  const u = yuv.subarray(luma, luma + luma / 4);
  const v = yuv.subarray(luma + luma / 4);
  const rgba = new Uint8ClampedArray(luma * 4);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const p = y * width + x; const c = (y >> 1) * (width >> 1) + (x >> 1);
    const yy = 1.164 * (yuv[p] - 16); const cb = u[c] - 128; const cr = v[c] - 128;
    rgba[p * 4] = clampByte(yy + 1.596 * cr);
    rgba[p * 4 + 1] = clampByte(yy - 0.392 * cb - 0.813 * cr);
    rgba[p * 4 + 2] = clampByte(yy + 2.017 * cb);
    rgba[p * 4 + 3] = 255;
  }
  return rgba;
}

function clampByte(value: number): number { return Math.max(0, Math.min(255, Math.round(value))); }
