import { areAnimationFramesEquivalent } from '../src/core/animation-cadence-detector';

function assert(value: boolean, message: string): void {
  if (!value) throw new Error(message);
}

const heldDrawing = new Uint8Array(64 * 36).fill(96);
assert(
  areAnimationFramesEquivalent(heldDrawing, heldDrawing.slice()),
  'An exact animation hold must be detected as a duplicate.',
);

const tinyCodecDifference = heldDrawing.slice();
tinyCodecDifference[100] += 4;
assert(
  areAnimationFramesEquivalent(heldDrawing, tinyCodecDifference),
  'A sparse low-amplitude codec difference should remain a duplicate.',
);

const smallIntentionalMotion = heldDrawing.slice();
smallIntentionalMotion[100] += 24;
assert(
  !areAnimationFramesEquivalent(heldDrawing, smallIntentionalMotion),
  'A localized drawing change must not be removed as a duplicate.',
);

const slowFullFrameChange = heldDrawing.slice();
slowFullFrameChange.fill(97);
assert(
  !areAnimationFramesEquivalent(heldDrawing, slowFullFrameChange),
  'A real low-amplitude full-frame change must not be removed.',
);

console.log('Animation cadence detector tests passed.');
