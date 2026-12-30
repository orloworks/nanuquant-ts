import { getConfig } from '../config';
import { MetricsError } from '../exceptions';
import { dailyMetrics } from './daily';
import { horizonRisk, type HorizonRisk, type HorizonRiskOptions } from './horizon';
import { toDrawdownSeries } from './risk';
import { validateMinLength, validateReturns } from './validation';

export type PathMetrics = ReturnType<typeof dailyMetrics>;

/** A null peak denotes starting capital. Recovery is measured from the trough. */
export interface PathEpisode {
  peakIndex: number | null;
  troughIndex: number;
  recoveryIndex: number | null;
  recoveryPeriods: number | null;
  open: boolean;
  depth: number;
}

export interface PathSummary {
  metrics: PathMetrics;
  deepest: PathEpisode | null;
  longestUnderwater: number;
  horizons: HorizonRisk[];
}

export interface PathSensitivity {
  before: PathSummary;
  after: PathSummary;
  deltas: PathMetrics;
  changedMetrics: (keyof PathMetrics)[];
}

export function pathData(returns: number[]): number[] {
  if (!Array.isArray(returns)) {
    throw new TypeError('Expected an array of returns');
  }
  const data = validateReturns(returns, { dropNaN: false });
  validateMinLength(data, 4, 'pathSensitivity');
  if (data.some(r => !Number.isFinite(r) || r <= -1)) {
    throw new MetricsError('Replay requires finite simple returns above -1');
  }
  const config = getConfig();
  if (config.periodsPerYear !== 252 || config.riskFreeRate !== 0 || config.ddof !== 1) {
    throw new MetricsError('Replay requires default daily settings');
  }
  return data;
}

export function outside(value: number, reference: number): boolean {
  return Math.abs(value - reference) > 1e-12 + 1e-9 * Math.abs(reference);
}

export function recovery(data: number[]) {
  const dd = toDrawdownSeries(data);
  let deepest: PathEpisode | null = null;
  let peak = -1;
  let longestUnderwater = 0;
  for (let i = 0; i < dd.length; i++) {
    const depth = dd[i];
    if (!Number.isFinite(depth) || depth <= -1) {
      throw new MetricsError('Cannot resolve drawdown at this wealth scale');
    }
    if (depth === 0) {
      peak = i;
      if (deepest?.open) {
        deepest.recoveryIndex = i;
        deepest.recoveryPeriods = i - deepest.troughIndex;
        deepest.open = false;
      }
    } else {
      longestUnderwater = Math.max(longestUnderwater, i - peak);
      // Strict comparison keeps the earliest trough on tied depths.
      if (!deepest || depth < deepest.depth) {
        deepest = {
          peakIndex: peak < 0 ? null : peak,
          troughIndex: i,
          recoveryIndex: null,
          recoveryPeriods: null,
          open: true,
          depth,
        };
      }
    }
  }
  return { deepest, longestUnderwater };
}

export function profile(data: number[]): PathMetrics {
  const metrics = dailyMetrics(data);
  for (const [name, value] of Object.entries(metrics)) {
    if (!Number.isFinite(value)) throw new MetricsError(`Nonfinite daily metric: ${name}`);
  }
  return metrics;
}

function summary(data: number[], options?: HorizonRiskOptions): PathSummary {
  const horizons = options === undefined ? [] : horizonRisk(data, options);
  const { deepest, longestUnderwater } = recovery(data);
  const metrics = profile(data);
  return { metrics, deepest, longestUnderwater, horizons };
}

/**
 * Compare daily returns with a supplied zero-based permutation.
 * Position j in the replay takes returns[order[j]]. Require at least four
 * complete simple returns above -1, default daily settings and finite reports.
 * Durations count observations. Recovery is the first return to the peak or
 * higher. An unrecovered trough has no recovery index or duration.
 *
 * A metric changes if its absolute delta exceeds 1e-12 + 1e-9 * abs(before).
 * Optional horizons add holding-period risk to each summary. Confidence
 * applies only to those rows. The original returns and order are left unchanged.
 */
export function pathSensitivity(
  returns: number[], order: readonly number[], options?: HorizonRiskOptions,
): PathSensitivity {
  if (!Array.isArray(order)) throw new TypeError('Expected an array of indices');
  const data = pathData(returns);
  if (order.length !== data.length) throw new MetricsError('Expected one index per return');
  const seen = new Uint8Array(data.length);
  const replay: number[] = [];
  for (const i of order) {
    if (!Number.isInteger(i) || i < 0 || i >= data.length || seen[i]) {
      throw new MetricsError('Expected a zero-based permutation');
    }
    seen[i] = 1;
    replay.push(data[i]);
  }
  const before = summary(data, options);
  const after = summary(replay, options);
  const deltas = {} as PathMetrics;
  const changedMetrics: (keyof PathMetrics)[] = [];
  for (const key of Object.keys(before.metrics) as (keyof PathMetrics)[]) {
    const value = before.metrics[key];
    const delta = after.metrics[key] - value;
    if (!Number.isFinite(delta)) throw new MetricsError('Nonfinite metric delta');
    deltas[key] = delta;
    if (outside(after.metrics[key], value)) changedMetrics.push(key);
  }
  return { before, after, deltas, changedMetrics };
}
