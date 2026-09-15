export interface TimedPresentation<T> {
  time: number;
  value: T;
  ready: boolean;
  midpoint: boolean;
}

export interface OutputPhase { time: number; phase: number; }

/** Half-open source interval: every output tick belongs to exactly one pair. */
export function outputPhases(start: number, end: number, fps: number, doubled = false): OutputPhase[] {
  if (!Number.isFinite(start + end + fps) || end <= start || fps <= 0) return [];
  if (doubled) return [{ time: start, phase: 0 }, { time: (start + end) / 2, phase: 0.5 }];
  const result: OutputPhase[] = [];
  const first = Math.ceil((start - 1e-7) * fps);
  for (let tick = first; tick / fps < end - 1e-7; tick++) {
    const time = tick / fps;
    result.push({ time, phase: Math.max(0, Math.min(1, (time - start) / (end - start))) });
  }
  return result;
}

/** Select once per refresh; never let an unfinished frame overtake earlier work. */
export class PresentationQueue<T> {
  public readonly frames: TimedPresentation<T>[] = [];

  public take(time: number): { frame?: TimedPresentation<T>; dropped: TimedPresentation<T>[] } {
    const dropped: TimedPresentation<T>[] = [];
    let frame: TimedPresentation<T> | undefined;
    while (this.frames.length && this.frames[0].ready && this.frames[0].time <= time + 1e-6) {
      if (frame) dropped.push(frame);
      frame = this.frames.shift();
    }
    return { frame, dropped };
  }

  public clear(): void { this.frames.length = 0; }
}
