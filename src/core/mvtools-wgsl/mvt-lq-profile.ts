// SPDX-License-Identifier: GPL-2.0-or-later
// Fixed-profile WebGPU port of the VapourSynth MVTools MVT_LQ pipeline.

export const MVT_LQ_PROFILE = Object.freeze({
  super: {
    hpad: 16,
    vpad: 16,
    pel: 1,
    sharp: 0,
    rfilter: 2,
    chroma: true,
  },
  analyse: {
    blockSize: 32,
    overlap: 0,
    search: 2,
    searchParam: 2,
    pelSearch: 1,
    chroma: true,
    trueMotion: true,
    lambda: 16000,
    lsad: 19200,
    pnew: 50,
    pzero: 50,
    pglobal: 0,
    badSad: 160000,
    badRange: 24,
    meander: true,
  },
  recalculate: {
    thsad: 200,
    smooth: 1,
    blockSize: 16,
    overlap: 0,
    search: 2,
    searchParam: 1,
    chroma: true,
    trueMotion: true,
    lambda: 4000,
    pnew: 50,
    meander: true,
  },
  blockFps: {
    mode: 3,
    ml: 100,
    blend: true,
    thscd1: 400,
    thscd2: 130,
  },
});

export interface MVTSuperLevelLayout {
  level: number;
  width: number;
  height: number;
  blockWidth: number;
  blockHeight: number;
}

/** Matches Analyse's default level-count calculation for MVT_LQ's no-overlap blocks. */
export function getMvtLqSuperLayout(width: number, height: number): MVTSuperLevelLayout[] {
  const blockSize = MVT_LQ_PROFILE.analyse.blockSize;
  const coveredWidth = Math.floor(width / blockSize) * blockSize;
  const coveredHeight = Math.floor(height / blockSize) * blockSize;
  const levels: MVTSuperLevelLayout[] = [];

  for (let level = 0; ; level++) {
    const levelWidth = Math.max(1, width >> level);
    const levelHeight = Math.max(1, height >> level);
    const blockWidth = Math.floor((coveredWidth >> level) / blockSize);
    const blockHeight = Math.floor((coveredHeight >> level) / blockSize);
    if (blockWidth < 1 || blockHeight < 1) break;
    levels.push({ level, width: levelWidth, height: levelHeight, blockWidth, blockHeight });
  }

  if (levels.length === 0) {
    throw new Error(`MVT_LQ requires at least ${blockSize}x${blockSize} video.`);
  }
  return levels;
}
