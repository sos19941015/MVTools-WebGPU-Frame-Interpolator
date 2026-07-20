import { MVTSuperPyramid } from '../src/core/mvtools-wgsl/super-pyramid';
import { MVTLqAnalyser } from '../src/core/mvtools-wgsl/analyse';
import { MVTLqRecalculator } from '../src/core/mvtools-wgsl/recalculate';
import { MVTLqBlockFps } from '../src/core/mvtools-wgsl/block-fps';

const HD_TEST = new URLSearchParams(location.search).has('hd');
const SLICE_WIDTH = Math.max(1, Number(new URLSearchParams(location.search).get('slice') ?? 8));
const WIDTH = HD_TEST ? 1920 : 640;
const HEIGHT = HD_TEST ? 1080 : 360;
const status = document.querySelector<HTMLElement>('#status')!;
const video = document.querySelector<HTMLVideoElement>('#video')!;

function nextVideoFrame(): Promise<void> {
  return new Promise(resolve => video.requestVideoFrameCallback(() => resolve()));
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  video.src = HD_TEST ? 'mvt-runtime-1080.webm' : 'mvt-runtime-640.webm';
  await video.play();
  await nextVideoFrame();
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter');
  const subgroupSupport = adapter.features.has('subgroups' as GPUFeatureName);
  const device = await adapter.requestDevice({
    requiredFeatures: subgroupSupport ? ['subgroups' as GPUFeatureName] : [],
  });
  device.pushErrorScope('validation');
  const createFrame = () => device.createTexture({
    size: [WIDTH, HEIGHT],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const frames = [createFrame(), createFrame()];
  const pyramids = [new MVTSuperPyramid(device, WIDTH, HEIGHT), new MVTSuperPyramid(device, WIDTH, HEIGHT)];
  const backwardAnalyse = new MVTLqAnalyser(device, pyramids[0].levels, SLICE_WIDTH, subgroupSupport);
  const forwardAnalyse = new MVTLqAnalyser(device, pyramids[0].levels, SLICE_WIDTH, subgroupSupport);
  const backwardRecalculate = new MVTLqRecalculator(device, WIDTH, HEIGHT, subgroupSupport);
  const forwardRecalculate = new MVTLqRecalculator(device, WIDTH, HEIGHT, subgroupSupport);
  const blockFps = new MVTLqBlockFps(device, WIDTH, HEIGHT);
  const timings: string[] = [];

  const measure = async (name: string, encode: (encoder: GPUCommandEncoder) => void): Promise<void> => {
    const encoder = device.createCommandEncoder();
    encode(encoder);
    const startedAt = performance.now();
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    timings.push(`${name} ${(performance.now() - startedAt).toFixed(2)} ms`);
    status.textContent = timings.join('\n');
  };

  device.queue.copyExternalImageToTexture({ source: video }, { texture: frames[0] }, [WIDTH, HEIGHT]);
  await measure('Super A', encoder => pyramids[0].encode(encoder, frames[0]));
  await nextVideoFrame();
  device.queue.copyExternalImageToTexture({ source: video }, { texture: frames[1] }, [WIDTH, HEIGHT]);
  await measure('Super B', encoder => pyramids[1].encode(encoder, frames[1]));
  await measure('Analyse backward', encoder => backwardAnalyse.encode(encoder, pyramids[0], pyramids[1]));
  await measure('Recalculate backward', encoder => backwardRecalculate.encode(encoder, pyramids[0], pyramids[1], backwardAnalyse.finest));
  await measure('Analyse forward', encoder => forwardAnalyse.encode(encoder, pyramids[1], pyramids[0]));
  await measure('Recalculate forward', encoder => forwardRecalculate.encode(encoder, pyramids[1], pyramids[0], forwardAnalyse.finest));
  await measure('BlockFPS', encoder => blockFps.encode(
    encoder, pyramids[0], pyramids[1], backwardRecalculate.vectors, forwardRecalculate.vectors, 128,
  ));
  await measure('Full flow combined', encoder => {
    pyramids[1].encode(encoder, frames[1]);
    backwardAnalyse.encode(encoder, pyramids[0], pyramids[1]);
    backwardRecalculate.encode(encoder, pyramids[0], pyramids[1], backwardAnalyse.finest);
    forwardAnalyse.encode(encoder, pyramids[1], pyramids[0]);
    forwardRecalculate.encode(encoder, pyramids[1], pyramids[0], forwardAnalyse.finest);
  });
  const validationError = await device.popErrorScope();
  if (validationError) throw new Error(`WebGPU validation: ${validationError.message}`);
  status.textContent = `PASS\nsubgroups ${subgroupSupport}\nslice ${SLICE_WIDTH}\n${timings.join('\n')}`;
}

void run().catch(error => {
  status.textContent = `FAIL: ${(error as Error).message}`;
});
