import { MVToolsRenderer } from '../src/core/mvt-lq-renderer';

const query = new URLSearchParams(location.search);
const HD_TEST = query.has('hd');
const CAPTURE_STREAM_TEST = query.has('capture');
const WIDTH = HD_TEST ? 1920 : 640;
const HEIGHT = HD_TEST ? 1080 : 360;
const SOURCE_FPS = 24;
const PIXELS_PER_FRAME = HD_TEST ? 24 : 8;
const FRAME_RATE_MODE = query.get('fps') === 'x2' ? 'x2' : '60';

const source = document.querySelector<HTMLCanvasElement>('#source')!;
const output = document.querySelector<HTMLCanvasElement>('#output')!;
const video = document.querySelector<HTMLVideoElement>('#video')!;
const status = document.querySelector<HTMLElement>('#status')!;
const probe = document.querySelector<HTMLElement>('#probe')!;
source.width = output.width = WIDTH;
source.height = output.height = HEIGHT;

const context = source.getContext('2d')!;
let frame = 0;

function drawFrame(): void {
  const x = (frame * PIXELS_PER_FRAME) % (WIDTH + 160) - 160;
  const pan = (frame * 4) % 64;
  context.fillStyle = '#87ceeb';
  context.fillRect(0, 0, WIDTH, HEIGHT);
  context.fillStyle = '#ffffff';
  for (let cloud = -64; cloud < WIDTH; cloud += 96) {
    context.fillRect(cloud + pan, 32, 48, 20);
  }
  context.fillStyle = '#4b7f39';
  context.fillRect(0, 230, WIDTH, 130);
  context.fillStyle = '#ffffff';
  for (let column = -64; column < WIDTH; column += 32) {
    context.fillRect(column + pan, 250, 16, 16);
  }
  context.fillStyle = '#e84a5f';
  context.fillRect(x, 90, 160, 120);
  context.fillStyle = '#111111';
  context.font = '32px sans-serif';
  context.fillText(String(frame), x + 55, 160);
  frame++;
}

drawFrame();
video.addEventListener('loadedmetadata', () => {
  const startedAt = performance.now();
  void MVToolsRenderer.create({
    video,
    canvas: output,
    effects: [],
    targetDimensions: { width: WIDTH, height: HEIGHT },
    frameRateMode: FRAME_RATE_MODE,
    customFrameRate: 60,
    analysisQuality: 'stable',
    onProgress: stage => {
      if (stage) status.textContent = `${stage} · runtime ${((performance.now() - startedAt) / 1000).toFixed(1)} s`;
    },
    onFirstFrameRendered: () => status.dataset.firstFrame = 'true',
    onError: error => {
      status.textContent = `ERROR: ${error.message}`;
    },
  }).then(renderer => {
    window.setTimeout(() => void probeBaseLuma(renderer), 2000);
  }).catch(error => {
    status.textContent = `CREATE ERROR: ${(error as Error).message}`;
});

async function probeBaseLuma(renderer: MVToolsRenderer): Promise<void> {
  const debug = renderer as unknown as {
    device: GPUDevice;
    currentFrameIndex: 0 | 1;
    rgbaFrames: [GPUTexture, GPUTexture];
    pyramids: [{ levels: [{ y: GPUTexture }] }, { levels: [{ y: GPUTexture }] }];
  };
  const buffer = debug.device.createBuffer({
    size: 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = debug.device.createCommandEncoder();
  encoder.copyTextureToBuffer(
    { texture: debug.pyramids[debug.currentFrameIndex].levels[0].y, origin: [WIDTH >> 1, HEIGHT >> 1] },
    { buffer, bytesPerRow: 256 },
    [1, 1],
  );
  const rgbaBuffer = debug.device.createBuffer({
    size: 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  encoder.copyTextureToBuffer(
    { texture: debug.rgbaFrames[debug.currentFrameIndex], origin: [WIDTH >> 1, HEIGHT >> 1] },
    { buffer: rgbaBuffer, bytesPerRow: 256 },
    [1, 1],
  );
  debug.device.queue.submit([encoder.finish()]);
  await Promise.all([buffer.mapAsync(GPUMapMode.READ), rgbaBuffer.mapAsync(GPUMapMode.READ)]);
  const rgba = new Uint8Array(rgbaBuffer.getMappedRange()).slice(0, 4);
  probe.textContent = `RGBA sample: ${rgba.join(',')} · Base Y sample: ${new Uint32Array(buffer.getMappedRange())[0]}`;
  buffer.unmap();
  buffer.destroy();
  rgbaBuffer.unmap();
  rgbaBuffer.destroy();
}
}, { once: true });

if (CAPTURE_STREAM_TEST) {
  const stream = source.captureStream(SOURCE_FPS);
  video.srcObject = stream;
  setInterval(drawFrame, 1000 / SOURCE_FPS);
} else {
  video.src = HD_TEST ? 'mvt-runtime-1080.webm' : 'mvt-runtime-640.webm';
  video.loop = true;
}
void video.play();
