import { PresentationQueue, outputPhases } from '../src/core/presentation-queue';

function assert(ok: boolean, message: string): void { if (!ok) throw new Error(message); }

// Exercise source callback jitter independently of display refresh and GPU completion.
for (const refresh of [60, 120, 144]) {
  for (const source of [24, 24000 / 1001, 30]) {
    const queue = new PresentationQueue<number>();
    const completion = new Map<number, number>();
    const displayed: number[] = [];
    const duration = 1 / source;
    let pair = 1;
    for (let wall = 0; wall < 5; wall += 1 / refresh) {
      while (pair < 100 && pair * duration + ((pair % 3) * 0.002) <= wall) {
        for (let slot = 0; slot < 2; slot++) {
          const id = (pair - 1) * 2 + slot;
          queue.frames.push({ time: (pair - 1 + slot / 2) * duration, value: id,
            midpoint: slot === 1, ready: false });
          completion.set(id, pair * duration + 0.015);
        }
        pair++;
      }
      for (const frame of queue.frames) frame.ready = completion.get(frame.value)! <= wall;
      const selected = queue.take(wall - 2 * duration);
      assert(selected.dropped.length === 0, `Dropped phase at ${source}/${refresh}`);
      if (selected.frame) displayed.push(selected.frame.value);
    }
    assert(displayed.length === 198, `Missing phases at ${source}/${refresh}: ${displayed.length}`);
    assert(displayed.every((id, index) => id === index), 'Phases repeated or reordered');
  }
}

const queue = new PresentationQueue<number>();
queue.frames.push({time: 0, value: 0, ready: false, midpoint: false},
  {time: 1, value: 1, ready: true, midpoint: true});
assert(!queue.take(2).frame, 'An unfinished original must not be overtaken');
queue.frames[0].ready = true;
const late = queue.take(2);
assert(late.frame?.value === 1 && late.dropped.length === 1, 'Late phases must be counted');
queue.clear();
assert(!queue.take(100).frame, 'Seek must clear stale frames');
console.log('Presentation queue tests passed (24/23.976/30 fps at 60/120/144 Hz, readiness, late frames, reset).');

for (const source of [24, 24000 / 1001, 30, 60]) {
  for (const target of [24, 48, 60, 90, 120, 144, 240]) {
    // Nonzero starting timestamp also models enabling interpolation mid-video.
    const start = 123.125;
    const generated = Array.from({length: 120}, (_, i) =>
      outputPhases(start + i / source, start + (i + 1) / source, target)).flat();
    const firstTick = Math.ceil((start - 1e-7) * target);
    const expected = Math.ceil((start + 120 / source - 1e-7) * target) - firstTick;
    assert(generated.length === expected, `Wrong tick count ${source}->${target}`);
    generated.forEach((frame, i) => {
      assert(Math.abs(frame.time - (firstTick + i) / target) < 1e-8, 'Output timeline has a gap or duplicate');
      assert(frame.phase >= 0 && frame.phase < 1, 'Phase escaped its source interval');
    });
  }
}
const first60 = outputPhases(0, 1 / 24, 60);
const second60 = outputPhases(1 / 24, 2 / 24, 60);
assert(first60.length === 3 && second60.length === 2, '24->60 must alternate 3/2 output samples');
[0, 0.4, 0.8, 0.2, 0.6].forEach((phase, i) => {
  assert(Math.abs([...first60, ...second60][i].phase - phase) < 1e-8, 'Wrong 24->60 interpolation fraction');
});
assert(outputPhases(0, 1 / 24, 48, true)[1].phase === 0.5, 'x2 midpoint changed');
assert(outputPhases(1, 1, 60).length === 0, 'Zero duration must not schedule work');

// All fixed-rate modes must remain ordered through jittered producer callbacks.
for (const target of [60, 90, 120, 144, 240]) {
  const pending = new PresentationQueue<number>();
  const complete = new Map<number, number>();
  const presented: number[] = [];
  let pair = 1;
  let count = 0;
  for (let wall = 0; wall < 2.2; wall += 1 / target) {
    while (pair <= 48 && pair / 24 + (pair % 3) * 0.002 <= wall) {
      for (const sample of outputPhases((pair - 1) / 24, pair / 24, target)) {
        pending.frames.push({time: sample.time, value: count, ready: false, midpoint: sample.phase > 0});
        complete.set(count++, pair / 24 + 0.013);
      }
      pair++;
    }
    for (const frame of pending.frames) frame.ready = complete.get(frame.value)! <= wall;
    const result = pending.take(wall - 2 / 24);
    assert(result.dropped.length === 0, `Unexpected output drop at ${target} Hz`);
    if (result.frame) presented.push(result.frame.value);
  }
  assert(presented.length === target * 2, `Missing fixed-rate outputs at ${target}`);
  assert(presented.every((value, i) => value === i), 'Fixed-rate ordering failed');
}
console.log('Fixed output timeline tests passed (24–240 FPS, fractional sources, nonzero timestamps, 3/2 phases).');
