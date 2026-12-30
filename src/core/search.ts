import { MetricsError } from '../exceptions';
import { horizonInputs, type HorizonRiskOptions } from './horizon';
import {
  outside, pathData, pathSensitivity, profile, recovery, type PathMetrics, type PathSensitivity,
} from './paths';

export interface CounterexampleOptions extends HorizonRiskOptions {
  maxCandidates: number;
  moveIndex?: number;
}

export interface CounterexampleResult {
  status: 'found' | 'budget_exhausted' | 'no_match';
  moveIndex: number;
  maxCandidates: number;
  eligible: number;
  attempts: number;
  accepted: number;
  complete: boolean;
  move: [number, number] | null;
  order: number[] | null;
  comparison: PathSensitivity | null;
}

function score(data: number[]): [number, number] {
  const { deepest, longestUnderwater } = recovery(data);
  return [deepest?.depth ?? 0, longestUnderwater];
}

function search(data: number[], source: number, attempts: number) {
  let best = score(data)[1];
  const reference = profile(data);
  const keys = Object.keys(reference) as (keyof PathMetrics)[];
  let accepted = 0;
  let winner: number | null = null;
  const work = data.slice();
  for (let dest = source + 1; dest <= source + attempts; dest++) {
    // Slide the observation one place, preserving all other relative positions.
    work[dest - 1] = work[dest];
    work[dest] = data[source];
    const [depth, longest] = score(work);
    if (outside(depth, reference.maxDrawdown)) continue;
    const metrics = profile(work);
    if (keys.some(key => outside(metrics[key], reference[key]))) continue;
    accepted++;
    if (longest > best) {
      best = longest;
      winner = dest;
    }
  }
  return { accepted, winner, best };
}

/**
 * Delay the earliest largest positive return or a specified observation.
 * Count all candidates preserving the daily metrics within replay tolerance.
 * Require a strictly longer underwater spell, breaking ties by earliest
 * destination. Horizons describe the winner and do not affect selection.
 */
export function counterexampleSearch(
  returns: number[], options: CounterexampleOptions,
): CounterexampleResult {
  const data = pathData(returns);
  const { horizons, confidence } = horizonInputs(data, options);
  const { maxCandidates, moveIndex } = options;
  if (!Number.isSafeInteger(maxCandidates) || maxCandidates <= 0) {
    throw new MetricsError('Expected a positive integer candidate budget');
  }
  let source = moveIndex;
  if (source === undefined) {
    source = 0;
    for (let i = 1; i < data.length; i++) if (data[i] > data[source]) source = i;
    if (data[source] <= 0) throw new MetricsError('Expected a positive return for automatic selection');
  } else if (!Number.isSafeInteger(source) || source < 0 || source >= data.length) {
    throw new MetricsError('Expected a valid zero-based move index');
  }
  if (!data.some(x => x < 0)) throw new MetricsError('Search requires a finite daily profile with a loss');
  const eligible = data.length - source - 1;
  const attempts = Math.min(maxCandidates, eligible);
  const { accepted, winner, best } = search(data, source, attempts);
  const counts = { moveIndex: source, maxCandidates, eligible, attempts, accepted, complete: attempts === eligible };
  if (winner === null) {
    return {
      ...counts, status: counts.complete ? 'no_match' : 'budget_exhausted',
      move: null, order: null, comparison: null,
    };
  }
  const order = data.map((_, i) => i);
  order.splice(source, 1);
  order.splice(winner, 0, source);
  const comparison = pathSensitivity(data, order, { horizons, confidence });
  if (comparison.changedMetrics.length || comparison.after.longestUnderwater !== best ||
      best <= comparison.before.longestUnderwater) {
    throw new MetricsError('Search winner failed replay verification');
  }
  return { ...counts, status: 'found', move: [source, winner], order, comparison };
}
