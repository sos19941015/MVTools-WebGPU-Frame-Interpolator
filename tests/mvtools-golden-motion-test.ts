import { MVTSuperPyramid } from '../src/core/mvtools-wgsl/super-pyramid';
import { MVTLqAnalyser } from '../src/core/mvtools-wgsl/analyse';
import { MVTLqRecalculator } from '../src/core/mvtools-wgsl/recalculate';
import { MVTLqBlockFps } from '../src/core/mvtools-wgsl/block-fps';

const WIDTH = 256;
const HEIGHT = 256;
const status = document.querySelector<HTMLElement>('#status')!;

interface GoldenLevel {
  level: number;
  vectors: Array<[number, number, number]>;
}

interface GoldenData {
  analyse: GoldenLevel[];
  recalculate: GoldenLevel[];
  blockFps: { file: string; bytes: number };
}

function motionShift(x: number, y: number): number {
  if (y < HEIGHT / 2) return x < WIDTH / 2 ? 9 : -7;
  return x < WIDTH / 2 ? 5 : 0;
}

function createRgba(pattern: 'source' | 'piecewise' | 'cut' | 'bad-source' | 'bad'): Uint8Array {
  const data = new Uint8Array(WIDTH * HEIGHT * 4);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const sourceX = pattern === 'piecewise' ? Math.max(0, Math.min(WIDTH - 1, x - motionShift(x, y))) : x;
      const index = (y * WIDTH + x) * 4;
      const badValue = pattern === 'bad' && x < 80 ? 255 : 0;
      const red = pattern === 'bad' || pattern === 'bad-source' ? badValue : (sourceX * 7 + y * 3) & 255;
      const green = pattern === 'bad' || pattern === 'bad-source' ? badValue : (sourceX * 2 + y * 11) & 255;
      const blue = pattern === 'bad' || pattern === 'bad-source' ? badValue : (sourceX * 13 + y * 5) & 255;
      data[index] = pattern === 'cut' ? (x * 17 + y * 19 + 37) & 255 : red;
      data[index + 1] = pattern === 'cut' ? (x * 23 + y * 7 + 91) & 255 : green;
      data[index + 2] = pattern === 'cut' ? (x * 5 + y * 29 + 13) & 255 : blue;
      data[index + 3] = 255;
    }
  }
  return data;
}

function createTexture(device: GPUDevice, data: Uint8Array): GPUTexture {
  const texture = device.createTexture({
    size: [WIDTH, HEIGHT],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture }, data, { bytesPerRow: WIDTH * 4 }, [WIDTH, HEIGHT]);
  return texture;
}

async function run(): Promise<void> {
  const requestedPattern = new URLSearchParams(location.search).get('pattern');
  const pattern = requestedPattern === 'cut' || requestedPattern === 'bad' ? requestedPattern : 'piecewise';
  const golden = await fetch(`golden/mvt-lq-${pattern}-v29.json`).then(response => response.json()) as GoldenData;
  const goldenFrameBuffer = await fetch(`golden/${golden.blockFps.file}`).then(response => response.arrayBuffer()) as ArrayBuffer;
  const goldenFrame = new Uint8Array(goldenFrameBuffer);
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  device.pushErrorScope('validation');
  const sourceTexture = createTexture(device, createRgba(pattern === 'bad' ? 'bad-source' : 'source'));
  const referenceTexture = createTexture(device, createRgba(pattern));
  const source = new MVTSuperPyramid(device, WIDTH, HEIGHT);
  const reference = new MVTSuperPyramid(device, WIDTH, HEIGHT);
  const analyser = new MVTLqAnalyser(device, source.levels);
  const recalculator = new MVTLqRecalculator(device, WIDTH, HEIGHT);
  const forwardAnalyser = new MVTLqAnalyser(device, reference.levels);
  const forwardRecalculator = new MVTLqRecalculator(device, WIDTH, HEIGHT);
  const blockFps = new MVTLqBlockFps(device, WIDTH, HEIGHT);
  const encoder = device.createCommandEncoder();
  source.encode(encoder, sourceTexture);
  reference.encode(encoder, referenceTexture);
  analyser.encode(encoder, source, reference);
  recalculator.encode(encoder, source, reference, analyser.finest);
  forwardAnalyser.encode(encoder, reference, source);
  forwardRecalculator.encode(encoder, reference, source, forwardAnalyser.finest);
  blockFps.encode(encoder, source, reference, recalculator.vectors, forwardRecalculator.vectors, 128);

  const byteLength = [...golden.analyse, ...golden.recalculate]
    .reduce((total, level) => total + level.vectors.length * 16, 0);
  const output = device.createBuffer({ size: byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  let byteOffset = 0;
  for (const level of golden.analyse) {
    const levelBytes = level.vectors.length * 16;
    encoder.copyBufferToBuffer(analyser.levels[level.level].vectors, 0, output, byteOffset, levelBytes);
    byteOffset += levelBytes;
  }
  for (const level of golden.recalculate) {
    const levelBytes = level.vectors.length * 16;
    encoder.copyBufferToBuffer(recalculator.vectors, 0, output, byteOffset, levelBytes);
    byteOffset += levelBytes;
  }
  const planeLayouts = [
    { texture: blockFps.y, width: WIDTH, height: HEIGHT, goldenOffset: 0 },
    { texture: blockFps.u, width: WIDTH / 2, height: HEIGHT / 2, goldenOffset: WIDTH * HEIGHT },
    { texture: blockFps.v, width: WIDTH / 2, height: HEIGHT / 2, goldenOffset: WIDTH * HEIGHT + WIDTH * HEIGHT / 4 },
  ];
  const planeOutputs = planeLayouts.map(plane => {
    const bytesPerRow = Math.ceil(plane.width * 4 / 256) * 256;
    const buffer = device.createBuffer({ size: bytesPerRow * plane.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    encoder.copyTextureToBuffer({ texture: plane.texture }, { buffer, bytesPerRow }, [plane.width, plane.height]);
    return { ...plane, buffer, bytesPerRow };
  });
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  const validationError = await device.popErrorScope();
  if (validationError) throw new Error(`WebGPU validation: ${validationError.message}`);
  await Promise.all([output.mapAsync(GPUMapMode.READ), ...planeOutputs.map(plane => plane.buffer.mapAsync(GPUMapMode.READ))]);
  const actual = new Int32Array(output.getMappedRange());
  let vectorIndex = 0;
  const vectorMismatches: string[] = [];
  for (const [stage, levels] of [['Analyse', golden.analyse], ['Recalculate', golden.recalculate]] as const) {
    for (const level of levels) {
      let levelMismatch = '';
      for (let block = 0; block < level.vectors.length; block++, vectorIndex++) {
        const expected = level.vectors[block];
        const offset = vectorIndex * 4;
        if (!levelMismatch && (actual[offset] !== expected[0] || actual[offset + 1] !== expected[1] || actual[offset + 2] !== expected[2])) {
          levelMismatch = `${stage} L${level.level} block ${block}: expected (${expected.join(',')}), ` +
            `got (${actual[offset]},${actual[offset + 1]},${actual[offset + 2]})`;
        }
      }
      if (levelMismatch) vectorMismatches.push(levelMismatch);
    }
  }
  if (vectorMismatches.length) throw new Error(vectorMismatches.join(' | '));
  output.unmap();
  let checkedPixels = 0;
  for (const plane of planeOutputs) {
    const bytes = new Uint8Array(plane.buffer.getMappedRange());
    for (let y = 0; y < plane.height; y++) {
      const row = new Uint32Array(bytes.buffer, bytes.byteOffset + y * plane.bytesPerRow, plane.width);
      for (let x = 0; x < plane.width; x++, checkedPixels++) {
        const expected = goldenFrame[plane.goldenOffset + y * plane.width + x];
        if (row[x] !== expected) throw new Error(`BlockFPS plane pixel ${checkedPixels}: expected ${expected}, got ${row[x]}`);
      }
    }
    plane.buffer.unmap();
    plane.buffer.destroy();
  }
  output.destroy();
  analyser.destroy();
  recalculator.destroy();
  forwardAnalyser.destroy();
  forwardRecalculator.destroy();
  blockFps.destroy();
  source.destroy();
  reference.destroy();
  sourceTexture.destroy();
  referenceTexture.destroy();
  device.destroy();
  status.textContent = `PASS: ${pattern} ${vectorIndex} vectors and ${checkedPixels} BlockFPS YUV pixels match MVTools v29.`;
}

void run().catch(error => {
  status.textContent = `FAIL: ${(error as Error).message}`;
  throw error;
});
