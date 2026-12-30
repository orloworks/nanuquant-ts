import { InsufficientDataError, MetricsError } from '../exceptions';
import { horizonInputs, weightedTail, windowLosses } from './horizon';
import { stressInterval } from './exact';

export interface ReverseStressOptions {
  horizon: number;
  lossBudget: number;
  confidence?: number;
  offsets?: boolean;
}

interface StressSample {
  baselineWindows: number;
  stressWindows: number;
  baselineSkipped: number;
  stressSkipped: number;
  baselineEs: number | null;
  stressEs: number | null;
  interval: [number, number] | null;
  firstWeight: number | null;
}

export interface StressOffset extends StressSample {
  offset: number;
  reason: 'no_complete_windows' | null;
}

export interface ReverseStressResult extends StressSample {
  horizon: number;
  lossBudget: number;
  confidence: number;
  baselineEs: number;
  stressEs: number;
  offsets: StressOffset[];
  offsetRange: [number, number] | null;
}

function intervalFor(base: Float64Array, stress: Float64Array, budget: number, confidence: number) {
  return stressInterval(base.sort(), stress.sort(), budget, confidence);
}

function sample(
  x: Float64Array, y: Float64Array, budget: number, confidence: number,
): StressSample {
  const base = x.filter(Number.isFinite), stress = y.filter(Number.isFinite);
  const counts = {
    baselineWindows: base.length, stressWindows: stress.length,
    baselineSkipped: x.length - base.length, stressSkipped: y.length - stress.length,
  };
  if (!base.length || !stress.length) {
    return { ...counts, baselineEs: null, stressEs: null, interval: null, firstWeight: null };
  }
  // Match the daily horizon API's summation order before sorting private buffers.
  const baselineEs = weightedTail(base, undefined, confidence).expectedShortfall;
  const stressEs = weightedTail(stress, undefined, confidence).expectedShortfall;
  const interval = intervalFor(base, stress, budget, confidence);
  return {
    ...counts, interval, firstWeight: interval?.[0] ?? null,
    baselineEs, stressEs,
  };
}

// Slice before dropping gaps. Across all offsets every start is visited once.
function stride(data: Float64Array, offset: number, step: number): Float64Array {
  const result = new Float64Array(Math.ceil((data.length - offset) / step));
  for (let j = 0; j < result.length; j++) result[j] = data[offset + j * step];
  return result;
}

/**
 * Find the full closed interval of stress weights where ES reaches the loss
 * budget. Weight is uniform within each sample of complete windows. Optional
 * offsets resample original starts every horizon observations. The offset
 * range spans the available first weights. Mixture shares are hypothetical.
 */
export function reverseStressTest(
  baseline: number[], stress: number[], options: ReverseStressOptions,
): ReverseStressResult {
  const { horizon, lossBudget, confidence = 0.95, offsets = false } = options;
  if (!Number.isFinite(lossBudget) || lossBudget < 0) {
    throw new MetricsError('Loss budget must be finite and nonnegative');
  }
  if (typeof offsets !== 'boolean') throw new MetricsError('Offsets must be boolean');
  const spec = { horizons: [horizon], confidence };
  const base = horizonInputs(baseline, spec).data;
  const crisis = horizonInputs(stress, spec).data;
  const x = windowLosses(base, horizon), y = windowLosses(crisis, horizon);
  const row = sample(x, y, lossBudget, confidence);
  const { baselineEs, stressEs } = row;
  if (baselineEs === null || stressEs === null) {
    const group = row.baselineWindows ? 'stress' : 'baseline';
    throw new InsufficientDataError(1, 0, `complete ${group} windows of length ${horizon}`);
  }
  const rows: StressOffset[] = [];
  let range: [number, number] | null = null;
  if (offsets) {
    for (let i = 0; i < horizon; i++) {
      const part = sample(stride(x, i, horizon), stride(y, i, horizon), lossBudget, confidence);
      rows.push({ ...part, offset: i, reason: part.baselineEs === null ? 'no_complete_windows' : null });
      const w = part.firstWeight;
      if (w !== null) {
        if (!range) range = [w, w];
        else { range[0] = Math.min(range[0], w); range[1] = Math.max(range[1], w); }
      }
    }
  }
  return { ...row, baselineEs, stressEs, horizon, lossBudget, confidence, offsets: rows, offsetRange: range };
}
