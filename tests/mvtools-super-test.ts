import { MVTSuperPyramid } from '../src/core/mvtools-wgsl/super-pyramid';
import { MVTLqAnalyser } from '../src/core/mvtools-wgsl/analyse';
import { MVTLqRecalculator } from '../src/core/mvtools-wgsl/recalculate';
import { MVTLqBlockFpsOcclusionMask } from '../src/core/mvtools-wgsl/block-fps-masks';

const WIDTH = 256;
const HEIGHT = 256;
const SHIFT = 9;
const status = document.querySelector<HTMLElement>('#status')!;

interface GoldenVectorLevel {
  level: number;
  blockWidth: number;
  blockHeight: number;
  vectors: Array<[number, number, number]>;
}

interface MvtGoldenData {
  analyse: GoldenVectorLevel[];
  recalculate: GoldenVectorLevel[];
}

function rgbToY(red: number, green: number, blue: number): number {
  return Math.max(0, Math.min(255, (54 * red + 183 * green + 19 * blue + 128) >> 8));
}

function rgbToU(red: number, green: number, blue: number): number {
  return Math.max(0, Math.min(255, (-29 * red - 99 * green + 128 * blue + 32896) >> 8));
}

function rgbToV(red: number, green: number, blue: number): number {
  return Math.max(0, Math.min(255, (128 * red - 116 * green - 12 * blue + 32896) >> 8));
}

function reduceVertical(source: Uint32Array, width: number, height: number): Uint32Array {
  const destinationHeight = Math.floor(height / 2);
  const destination = new Uint32Array(width * destinationHeight);
  const at = (x: number, y: number) => source[Math.max(0, Math.min(height - 1, y)) * width + x];
  for (let y = 0; y < destinationHeight; y++) {
    for (let x = 0; x < width; x++) {
      const sourceY = y * 2;
      destination[y * width + x] = y === 0 || y === destinationHeight - 1
        ? (at(x, sourceY) + at(x, sourceY + 1) + 1) >> 1
        : (at(x, sourceY - 1) + 3 * (at(x, sourceY) + at(x, sourceY + 1)) + at(x, sourceY + 2) + 4) >> 3;
    }
  }
  return destination;
}

function reduceHorizontal(source: Uint32Array, width: number, height: number): Uint32Array {
  const destinationWidth = Math.floor(width / 2);
  const destination = new Uint32Array(destinationWidth * height);
  const at = (x: number, y: number) => source[y * width + Math.max(0, Math.min(width - 1, x))];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < destinationWidth; x++) {
      const sourceX = x * 2;
      destination[y * destinationWidth + x] = x === 0 || x === destinationWidth - 1
        ? (at(sourceX, y) + at(sourceX + 1, y) + 1) >> 1
        : (at(sourceX - 1, y) + 3 * (at(sourceX, y) + at(sourceX + 1, y)) + at(sourceX + 2, y) + 4) >> 3;
    }
  }
  return destination;
}

async function run(): Promise<void> {
  const golden = await fetch('golden/mvt-lq-shift9-v29.json').then(response => response.json()) as MvtGoldenData;
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();

  const rgba = new Uint8Array(WIDTH * HEIGHT * 4);
  const baseY = new Uint32Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const index = (y * WIDTH + x) * 4;
      const red = (x * 7 + y * 3) & 255;
      const green = (x * 2 + y * 11) & 255;
      const blue = (x * 13 + y * 5) & 255;
      rgba.set([red, green, blue, 255], index);
      baseY[y * WIDTH + x] = rgbToY(red, green, blue);
    }
  }
  const chromaWidth = WIDTH / 2;
  const chromaHeight = HEIGHT / 2;
  const baseU = new Uint32Array(chromaWidth * chromaHeight);
  const baseV = new Uint32Array(chromaWidth * chromaHeight);
  for (let y = 0; y < chromaHeight; y++) {
    for (let x = 0; x < chromaWidth; x++) {
      let u = 0;
      let v = 0;
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const index = ((y * 2 + dy) * WIDTH + x * 2 + dx) * 4;
          u += rgbToU(rgba[index], rgba[index + 1], rgba[index + 2]);
          v += rgbToV(rgba[index], rgba[index + 1], rgba[index + 2]);
        }
      }
      baseU[y * chromaWidth + x] = (u + 2) >> 2;
      baseV[y * chromaWidth + x] = (v + 2) >> 2;
    }
  }

  const input = device.createTexture({
    size: [WIDTH, HEIGHT],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture: input }, rgba, { bytesPerRow: WIDTH * 4 }, [WIDTH, HEIGHT]);
  const shiftedRgba = new Uint8Array(rgba.length);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const sourceX = Math.max(0, x - SHIFT);
      const sourceIndex = (y * WIDTH + sourceX) * 4;
      shiftedRgba.set(rgba.subarray(sourceIndex, sourceIndex + 4), (y * WIDTH + x) * 4);
    }
  }
  const shiftedInput = device.createTexture({
    size: [WIDTH, HEIGHT],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture: shiftedInput }, shiftedRgba, { bytesPerRow: WIDTH * 4 }, [WIDTH, HEIGHT]);

  const superPyramid = new MVTSuperPyramid(device, WIDTH, HEIGHT);
  const shiftedSuperPyramid = new MVTSuperPyramid(device, WIDTH, HEIGHT);
  const encoder = device.createCommandEncoder();
  superPyramid.encode(encoder, input);
  shiftedSuperPyramid.encode(encoder, shiftedInput);
  const coarsestLevel = superPyramid.levels.length - 1;
  const analyser = new MVTLqAnalyser(device, superPyramid.levels);
  analyser.encode(encoder, superPyramid, shiftedSuperPyramid);
  const recalculator = new MVTLqRecalculator(device, WIDTH, HEIGHT);
  recalculator.encode(encoder, superPyramid, shiftedSuperPyramid, analyser.finest);
  const forwardMask = new MVTLqBlockFpsOcclusionMask(device, recalculator.blockWidth, recalculator.blockHeight);
  forwardMask.encode(encoder, recalculator.vectors, 128, false);
  const discontinuityVectors = device.createBuffer({
    size: 4 * 3 * 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const discontinuityData = new Int32Array(4 * 3 * 4);
  for (let y = 0; y < 3; y++) {
    for (let x = 0; x < 4; x++) {
      const index = (y * 4 + x) * 4;
      discontinuityData[index] = x === 0 ? 10 : 2;
      discontinuityData[index + 1] = x === 2 && y === 0 ? 9 : 1;
    }
  }
  device.queue.writeBuffer(discontinuityVectors, 0, discontinuityData);
  const discontinuityForwardMask = new MVTLqBlockFpsOcclusionMask(device, 4, 3);
  const discontinuityBackwardMask = new MVTLqBlockFpsOcclusionMask(device, 4, 3);
  discontinuityForwardMask.encode(encoder, discontinuityVectors, 128, false);
  discontinuityBackwardMask.encode(encoder, discontinuityVectors, 128, true);
  const vectorOutput = device.createBuffer({
    size: 48,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  encoder.copyBufferToBuffer(analyser.levels[coarsestLevel].vectors, 0, vectorOutput, 0, 16);
  const centerBlock = Math.floor(analyser.finest.blockHeight / 2) * analyser.finest.blockWidth +
    Math.floor(analyser.finest.blockWidth / 2);
  encoder.copyBufferToBuffer(analyser.finest.vectors, centerBlock * 16, vectorOutput, 16, 16);
  const recalculateCenterBlock = Math.floor(recalculator.blockHeight / 2) * recalculator.blockWidth +
    Math.floor(recalculator.blockWidth / 2);
  encoder.copyBufferToBuffer(recalculator.vectors, recalculateCenterBlock * 16, vectorOutput, 32, 16);
  const goldenVectorBytes = [...golden.analyse, ...golden.recalculate]
    .reduce((total, level) => total + level.vectors.length * 16, 0);
  const goldenVectorOutput = device.createBuffer({
    size: goldenVectorBytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  let goldenVectorOffset = 0;
  for (const level of golden.analyse) {
    const byteLength = level.vectors.length * 16;
    encoder.copyBufferToBuffer(analyser.levels[level.level].vectors, 0, goldenVectorOutput, goldenVectorOffset, byteLength);
    goldenVectorOffset += byteLength;
  }
  for (const level of golden.recalculate) {
    const byteLength = level.vectors.length * 16;
    encoder.copyBufferToBuffer(recalculator.vectors, 0, goldenVectorOutput, goldenVectorOffset, byteLength);
    goldenVectorOffset += byteLength;
  }
  const maskOutput = device.createBuffer({
    size: recalculator.blockWidth * recalculator.blockHeight * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  encoder.copyBufferToBuffer(forwardMask.buffer, 0, maskOutput, 0, maskOutput.size);
  const discontinuityMaskOutput = device.createBuffer({
    size: 4 * 3 * 4 * 2,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  encoder.copyBufferToBuffer(discontinuityForwardMask.buffer, 0, discontinuityMaskOutput, 0, 4 * 3 * 4);
  encoder.copyBufferToBuffer(discontinuityBackwardMask.buffer, 0, discontinuityMaskOutput, 4 * 3 * 4, 4 * 3 * 4);
  const expectedLevels: Uint32Array[] = [baseY];
  const expectedULevels: Uint32Array[] = [baseU];
  const expectedVLevels: Uint32Array[] = [baseV];
  for (let level = 1; level < superPyramid.levels.length; level++) {
    const previous = superPyramid.levels[level - 1].layout;
    expectedLevels.push(reduceHorizontal(
      reduceVertical(expectedLevels[level - 1], previous.width, previous.height),
      previous.width,
      Math.floor(previous.height / 2),
    ));
    const previousChromaWidth = Math.floor(previous.width / 2);
    const previousChromaHeight = Math.floor(previous.height / 2);
    expectedULevels.push(reduceHorizontal(
      reduceVertical(expectedULevels[level - 1], previousChromaWidth, previousChromaHeight),
      previousChromaWidth,
      Math.floor(previousChromaHeight / 2),
    ));
    expectedVLevels.push(reduceHorizontal(
      reduceVertical(expectedVLevels[level - 1], previousChromaWidth, previousChromaHeight),
      previousChromaWidth,
      Math.floor(previousChromaHeight / 2),
    ));
  }
  const outputs = superPyramid.levels.map(level => {
    const bytesPerRow = Math.ceil(level.layout.width * 4 / 256) * 256;
    const buffer = device.createBuffer({
      size: bytesPerRow * level.layout.height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    encoder.copyTextureToBuffer(
      { texture: level.y },
      { buffer, bytesPerRow, rowsPerImage: level.layout.height },
      [level.layout.width, level.layout.height],
    );
    return { buffer, bytesPerRow };
  });
  const chromaOutputs = superPyramid.levels.flatMap(level => [level.u, level.v].map(texture => {
    const width = Math.floor(level.layout.width / 2);
    const height = Math.floor(level.layout.height / 2);
    const bytesPerRow = Math.ceil(width * 4 / 256) * 256;
    const buffer = device.createBuffer({
      size: bytesPerRow * height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    encoder.copyTextureToBuffer(
      { texture },
      { buffer, bytesPerRow, rowsPerImage: height },
      [width, height],
    );
    return { buffer, bytesPerRow, width, height };
  }));
  device.queue.submit([encoder.finish()]);
  await Promise.all([
    ...outputs.map(output => output.buffer.mapAsync(GPUMapMode.READ)),
    ...chromaOutputs.map(output => output.buffer.mapAsync(GPUMapMode.READ)),
    vectorOutput.mapAsync(GPUMapMode.READ),
    maskOutput.mapAsync(GPUMapMode.READ),
    discontinuityMaskOutput.mapAsync(GPUMapMode.READ),
    goldenVectorOutput.mapAsync(GPUMapMode.READ),
  ]);

  let mismatches = 0;
  let maximumError = 0;
  let checkedPixels = 0;
  for (let level = 0; level < superPyramid.levels.length; level++) {
    const layout = superPyramid.levels[level].layout;
    const output = outputs[level];
    const gpuBytes = new Uint8Array(output.buffer.getMappedRange());
    for (let y = 0; y < layout.height; y++) {
      const row = new Uint32Array(gpuBytes.buffer, gpuBytes.byteOffset + y * output.bytesPerRow, layout.width);
      for (let x = 0; x < layout.width; x++) {
        const error = Math.abs(row[x] - expectedLevels[level][y * layout.width + x]);
        if (error !== 0) mismatches++;
        maximumError = Math.max(maximumError, error);
        checkedPixels++;
      }
    }
    output.buffer.unmap();
  }
  for (let level = 0; level < superPyramid.levels.length; level++) {
    for (let plane = 0; plane < 2; plane++) {
      const output = chromaOutputs[level * 2 + plane];
      const expected = plane === 0 ? expectedULevels[level] : expectedVLevels[level];
      const gpuBytes = new Uint8Array(output.buffer.getMappedRange());
      for (let y = 0; y < output.height; y++) {
        const row = new Uint32Array(gpuBytes.buffer, gpuBytes.byteOffset + y * output.bytesPerRow, output.width);
        for (let x = 0; x < output.width; x++) {
          const error = Math.abs(row[x] - expected[y * output.width + x]);
          if (error !== 0) mismatches++;
          maximumError = Math.max(maximumError, error);
          checkedPixels++;
        }
      }
      output.buffer.unmap();
    }
  }
  const vector = new Int32Array(vectorOutput.getMappedRange());
  if (vector[0] !== 1 || vector[1] !== 0) {
    throw new Error(`coarsest Analyse expected vector (1, 0), got (${vector[0]}, ${vector[1]})`);
  }
  if (vector[4] !== SHIFT || vector[5] !== 0) {
    throw new Error(`finest Analyse expected vector (${SHIFT}, 0), got (${vector[4]}, ${vector[5]})`);
  }
  if (vector[8] !== SHIFT || vector[9] !== 0) {
    throw new Error(`Recalculate expected vector (${SHIFT}, 0), got (${vector[8]}, ${vector[9]})`);
  }
  const mask = new Uint32Array(maskOutput.getMappedRange());
  if (mask.some(value => value !== 0)) {
    throw new Error('BlockFPS constant-flow occlusion mask expected all zeroes.');
  }
  maskOutput.unmap();
  const discontinuityMasks = new Uint32Array(discontinuityMaskOutput.getMappedRange());
  const expectedForwardMask = [102, 102, 102, 0, 102, 102, 102, 0, 102, 102, 0, 0];
  const expectedBackwardMask = [0, 102, 0, 0, 0, 102, 102, 0, 0, 102, 0, 0];
  for (let i = 0; i < 12; i++) {
    if (discontinuityMasks[i] !== expectedForwardMask[i]) {
      throw new Error(`BlockFPS forward mask mismatch at ${i}: ${discontinuityMasks[i]} != ${expectedForwardMask[i]}`);
    }
    if (discontinuityMasks[12 + i] !== expectedBackwardMask[i]) {
      throw new Error(`BlockFPS backward mask mismatch at ${i}: ${discontinuityMasks[12 + i]} != ${expectedBackwardMask[i]}`);
    }
  }
  discontinuityMaskOutput.unmap();
  const gpuGoldenVectors = new Int32Array(goldenVectorOutput.getMappedRange());
  let goldenIndex = 0;
  for (const [stage, levels] of [['Analyse', golden.analyse], ['Recalculate', golden.recalculate]] as const) {
    for (const level of levels) {
      for (let block = 0; block < level.vectors.length; block++, goldenIndex++) {
        const expected = level.vectors[block];
        const actualOffset = goldenIndex * 4;
        if (gpuGoldenVectors[actualOffset] !== expected[0] ||
            gpuGoldenVectors[actualOffset + 1] !== expected[1] ||
            gpuGoldenVectors[actualOffset + 2] !== expected[2]) {
          throw new Error(`${stage} L${level.level} block ${block} expected (${expected.join(',')}), got (` +
            `${gpuGoldenVectors[actualOffset]},${gpuGoldenVectors[actualOffset + 1]},${gpuGoldenVectors[actualOffset + 2]})`);
        }
      }
    }
  }
  goldenVectorOutput.unmap();
  vectorOutput.unmap();
  superPyramid.destroy();
  shiftedSuperPyramid.destroy();
  analyser.destroy();
  recalculator.destroy();
  forwardMask.destroy();
  discontinuityForwardMask.destroy();
  discontinuityBackwardMask.destroy();
  discontinuityVectors.destroy();
  input.destroy();
  shiftedInput.destroy();
  for (const output of outputs) output.buffer.destroy();
  for (const output of chromaOutputs) output.buffer.destroy();
  vectorOutput.destroy();
  maskOutput.destroy();
  discontinuityMaskOutput.destroy();
  goldenVectorOutput.destroy();
  device.destroy();

  if (mismatches !== 0) throw new Error(`${mismatches} mismatches; max error ${maximumError}`);
  status.textContent = `PASS: Super YUV420 bit-exact (${checkedPixels}); all Analyse/Recalculate vectors match MVTools v29 golden data; BlockFPS masks match golden data.`;
}

void run().catch(error => {
  status.textContent = `FAIL: ${(error as Error).message}`;
  throw error;
});
