import { DisRenderer } from '../src/core/dis-renderer';

const WIDTH = 640;
const HEIGHT = 360;
const SOURCE_FPS = 24;
const source = document.querySelector<HTMLCanvasElement>('#source')!;
const output = document.querySelector<HTMLCanvasElement>('#output')!;
const video = document.querySelector<HTMLVideoElement>('#video')!;
const status = document.querySelector<HTMLElement>('#status')!;
source.width = output.width = WIDTH;
source.height = output.height = HEIGHT;
const context = source.getContext('2d')!;
let frame = 0;

function drawFrame(): void {
  const x = (frame * 8) % (WIDTH + 120) - 120;
  const pan = (frame * 3) % 96;
  context.fillStyle = '#72bce8'; context.fillRect(0, 0, WIDTH, HEIGHT);
  context.fillStyle = '#fff';
  for (let cloud = -96; cloud < WIDTH; cloud += 120) context.fillRect(cloud + pan, 35, 64, 22);
  context.fillStyle = '#6b8e3f'; context.fillRect(0, 235, WIDTH, 125);
  context.fillStyle = '#ef596f'; context.fillRect(x, 92, 120, 110);
  context.fillStyle = '#111'; context.font = '28px sans-serif'; context.fillText(String(frame), x + 40, 155);
  frame++;
}

drawFrame();
video.srcObject = source.captureStream(SOURCE_FPS);
video.addEventListener('loadedmetadata', () => {
  void DisRenderer.create({
    video, canvas: output, effects: [], targetDimensions: { width: WIDTH, height: HEIGHT },
    frameRateMode: 'x2', customFrameRate: 48, analysisQuality: 'stable',
    onProgress: stage => { if (stage) status.textContent = stage; },
    onFirstFrameRendered: () => { status.dataset.firstFrame = 'true'; },
    onError: error => { status.textContent = `ERROR: ${error.message}`; status.dataset.error = 'true'; },
  }).catch(error => { status.textContent = `CREATE ERROR: ${(error as Error).message}`; status.dataset.error = 'true'; });
}, { once: true });
setInterval(drawFrame, 1000 / SOURCE_FPS);
void video.play();
