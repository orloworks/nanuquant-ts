/**
 * Out-of-sample evaluation: the iota degradation score, walk-forward and purged
 * k-fold splits (López de Prado 2018), and aggregates of per-window results.
 */

import { MetricsError } from '../exceptions';
import { normPpfAccurate } from '../stats/normal';
import { ols } from './distribution';
import { quantile } from './utils';

const IOTA_MIN_VALUES = 10;
const IOTA_REFERENCE_DAYS = 252;
const IOTA_EPS = 1e-6;

const finite = (values: number[]): number[] => values.filter(Number.isFinite);

function iotaWeight(nOos: number): number {
  if (nOos < 0) throw new MetricsError(`nOos must be >= 0, got ${nOos}`);
  return Math.min(1, Math.sqrt(nOos / IOTA_REFERENCE_DAYS));
}

export type IotaMethod = 'standard' | 'robust' | 'percentile';

export interface DistributionShape {
  /** Sample skewness, bias-corrected. */
  skew: number;
  /** Sample excess kurtosis, bias-corrected. */
  excessKurtosis: number;
  /** `|skew| > 1`. */
  isSkewed: boolean;
  /** `excessKurtosis > 3`. */
  fatTails: boolean;
  /** `'robust'` when either flag is set, otherwise `'standard'`. */
  method: 'standard' | 'robust';
}

/**
 * Shape of an in-sample metric distribution and the iota method it calls for.
 *
 * @param values - In-sample metric values; non-finite entries are dropped.
 * @returns With fewer than 10 finite values, or no spread, skew and kurtosis are NaN,
 *   both flags false and the method `'standard'`.
 */
export function detectDistribution(values: number[]): DistributionShape {
  const x = finite(values);
  const n = x.length;
  let skew = NaN;
  let kurt = NaN;
  if (n >= IOTA_MIN_VALUES) {
    let m = 0;
    for (const v of x) m += v;
    m /= n;
    let ss = 0;
    for (const v of x) ss += (v - m) * (v - m);
    const sd = Math.sqrt(ss / (n - 1));
    if (sd > 0) {
      let s3 = 0;
      let s4 = 0;
      for (const v of x) {
        const z = (v - m) / sd;
        s3 += z ** 3;
        s4 += z ** 4;
      }
      skew = (n / ((n - 1) * (n - 2))) * s3;
      kurt =
        ((n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))) * s4 - (3 * (n - 1) ** 2) / ((n - 2) * (n - 3));
    }
  }
  const isSkewed = Math.abs(skew) > 1;
  const fatTails = kurt > 3;
  return {
    skew,
    excessKurtosis: kurt,
    isSkewed,
    fatTails,
    method: isSkewed || fatTails ? 'robust' : 'standard',
  };
}

/**
 * Out-of-sample degradation: how many in-sample spreads the OOS metric sits from the
 * in-sample median, scaled by `w = min(1, sqrt(nOos / 252))`.
 *
 * Methods: `'standard'` is `w * (oos - median) / std` (ddof=1); `'robust'` is
 * `w * (oos - median) / ((q75 - q25) / 1.35)` with linear percentiles; `'percentile'`
 * is `w * PhiInv(p)` with `p = (below + 0.5 * equal) / n` the OOS value's percentile
 * rank (`p` of 0 or 1 gives `z = -10` or `+10`); `'auto'` (default) picks standard or
 * robust through {@link detectDistribution}.
 *
 * @param isValues - The metric over in-sample windows; non-finite values are dropped.
 * @param oosValue - The same metric over the out-of-sample period.
 * @param nOos - Out-of-sample length in trading days.
 * @param options.lowerIsBetter - Negate the score, for metrics such as drawdown.
 * @returns Positive when OOS beat the in-sample typical value. NaN when fewer than 2
 *   finite in-sample values remain (10 for `'auto'`), their spread is below 1e-6, or
 *   `oosValue` is NaN. An infinite `oosValue` scores `±2` (no weight) on the side it
 *   lies, negated when lower is better.
 * @throws MetricsError for an unknown method or a negative `nOos`.
 *
 * @example
 * ```ts
 * iota([1, 2, 3, 4, 5], 4, 252, { method: 'standard' }); // 0.632456...
 * ```
 */
export function iota(
  isValues: number[],
  oosValue: number,
  nOos: number,
  options: { method?: 'auto' | IotaMethod; lowerIsBetter?: boolean } = {}
): number {
  let method = options.method ?? 'auto';
  if (!['auto', 'standard', 'robust', 'percentile'].includes(method)) {
    throw new MetricsError(`unknown method '${String(method)}'`);
  }
  const w = iotaWeight(nOos);
  const x = finite(isValues);
  const n = x.length;
  if (method === 'auto') {
    if (n < IOTA_MIN_VALUES) return NaN;
    method = detectDistribution(x).method;
  }
  if (n < 2 || Number.isNaN(oosValue)) return NaN;
  const sign = options.lowerIsBetter ? -1 : 1;
  if (!Number.isFinite(oosValue)) return sign * (oosValue > 0 ? 2 : -2);
  if (method === 'percentile') {
    let below = 0;
    let equal = 0;
    for (const v of x) {
      if (v < oosValue) below++;
      else if (v === oosValue) equal++;
    }
    const p = (below + 0.5 * equal) / n;
    const z = p <= 0 ? -10 : p >= 1 ? 10 : normPpfAccurate(p);
    return sign * w * z;
  }
  let scale: number;
  if (method === 'robust') {
    scale = (quantile(x, 0.75) - quantile(x, 0.25)) / 1.35;
  } else {
    let m = 0;
    for (const v of x) m += v;
    m /= n;
    let ss = 0;
    for (const v of x) ss += (v - m) * (v - m);
    scale = Math.sqrt(ss / (n - 1));
  }
  if (scale < IOTA_EPS) return NaN;
  return (sign * w * (oosValue - quantile(x, 0.5))) / scale;
}

/**
 * `100 * exp(iota / 2)` rounded half up and clamped to [1, 500]; 100 when not finite.
 *
 * @example
 * ```ts
 * persistenceRating(-2); // 37
 * ```
 */
export function persistenceRating(iotaValue: number): number {
  if (!Number.isFinite(iotaValue)) return 100;
  const rating = 100 * Math.exp(Math.min(0.5 * iotaValue, 10)); // exp(10) is past the clamp
  return Math.max(1, Math.floor(Math.min(rating, 500) + 0.5));
}

/**
 * Interval around an iota score from the OOS draw, the median and the spread estimates:
 * `[iota - z*se, iota + z*se]` with
 * `se = w * sqrt(1 + (1.25/sqrt(n))^2 + (iota/w)^2 / (2(n-1)))`.
 *
 * @param iotaValue - The point estimate from {@link iota}.
 * @param nOos - Out-of-sample length in trading days (for the weight `w`).
 * @param effectiveN - Independent in-sample observations behind the score; floored at 2 (NaN reads as 2).
 * @param z - Normal quantile for the interval width. Default 1.96.
 * @returns `[lower, upper]`; NaN pair when `iotaValue` is not finite or `nOos` is 0.
 * @throws MetricsError if `nOos` is negative.
 */
export function iotaConfidenceInterval(
  iotaValue: number,
  nOos: number,
  effectiveN: number,
  z = 1.96
): [number, number] {
  const w = iotaWeight(nOos);
  if (!Number.isFinite(iotaValue) || w === 0) return [NaN, NaN];
  const n = effectiveN > 2 ? effectiveN : 2; // NaN floors to 2, as Python's max(2, nan)
  const se = w * Math.sqrt(1 + (1.25 / Math.sqrt(n)) ** 2 + (iotaValue / w) ** 2 / (2 * (n - 1)));
  return [iotaValue - z * se, iotaValue + z * se];
}

function checkCount(value: number, name: string, minimum: number): void {
  if (!Number.isInteger(value) || value < minimum) {
    throw new MetricsError(`${name} must be an integer >= ${minimum}, got ${value}`);
  }
}

/**
 * Walk-forward `[trainStart, trainEnd, testStart, testEnd]` index windows, ends
 * exclusive. Each test block starts `embargo` periods after its train block ends, and
 * windows advance by `step` until the next test block would pass `n`.
 *
 * @param n - Series length.
 * @param options.train - Train length (`'rolling'`) or initial train length (`'expanding'`).
 * @param options.test - Test length.
 * @param options.step - Advance between windows; default `test` (back-to-back tests).
 * @param options.embargo - Periods skipped between train and test. Default 0.
 * @param options.mode - `'rolling'` (default) slides a fixed train window;
 *   `'expanding'` anchors train at 0.
 * @returns Empty when even one window does not fit.
 * @throws MetricsError for a negative `n` or `embargo`, a `train`/`test`/`step` that is
 *   not a positive integer, or an unknown mode.
 *
 * @example
 * ```ts
 * walkForwardWindows(10, { train: 4, test: 2 }); // [[0, 4, 4, 6], [2, 6, 6, 8], [4, 8, 8, 10]]
 * ```
 */
export function walkForwardWindows(
  n: number,
  options: {
    train: number;
    test: number;
    step?: number;
    embargo?: number;
    mode?: 'rolling' | 'expanding';
  }
): [number, number, number, number][] {
  const { train, test, embargo = 0, mode = 'rolling' } = options;
  const step = options.step ?? test;
  checkCount(n, 'n', 0);
  checkCount(train, 'train', 1);
  checkCount(test, 'test', 1);
  checkCount(step, 'step', 1);
  checkCount(embargo, 'embargo', 0);
  if (mode !== 'rolling' && mode !== 'expanding') {
    throw new MetricsError(`unknown mode '${String(mode)}'`);
  }
  const out: [number, number, number, number][] = [];
  for (let trainEnd = train; trainEnd + embargo + test <= n; trainEnd += step) {
    const testStart = trainEnd + embargo;
    out.push([mode === 'rolling' ? trainEnd - train : 0, trainEnd, testStart, testStart + test]);
  }
  return out;
}

const range = (start: number, end: number): number[] =>
  Array.from({ length: Math.max(end - start, 0) }, (_, i) => start + i);

/**
 * Contiguous k-fold splits with `embargo` periods purged on both sides of each test
 * block. Fold `f` tests `[floor(f*n/k), floor((f+1)*n/k))`; train is every other index
 * except the `embargo` periods just before and just after the test block (a symmetric
 * form of López de Prado's purge and embargo). A fold with an empty test or train is
 * skipped, so a large embargo on a short series can return fewer folds, or none.
 *
 * @param n - Series length.
 * @param nSplits - Number of folds, at least 2.
 * @param options.embargo - Periods purged on each side of the test block. Default 0.
 * @returns `[trainIdx, testIdx]` per fold, both sorted.
 * @throws MetricsError for a negative `n` or `embargo`, or `nSplits` below 2.
 *
 * @example
 * ```ts
 * purgedKfold(6, 3, { embargo: 1 })[1]; // [[0, 5], [2, 3]]
 * ```
 */
export function purgedKfold(
  n: number,
  nSplits: number,
  options: { embargo?: number } = {}
): [number[], number[]][] {
  const embargo = options.embargo ?? 0;
  checkCount(n, 'n', 0);
  checkCount(nSplits, 'nSplits', 2);
  checkCount(embargo, 'embargo', 0);
  const out: [number[], number[]][] = [];
  for (let f = 0; f < nSplits; f++) {
    const testStart = Math.floor((f * n) / nSplits);
    const testEnd = Math.floor(((f + 1) * n) / nSplits);
    if (testEnd <= testStart) continue;
    const trainIdx = [...range(0, testStart - embargo), ...range(Math.min(testEnd + embargo, n), n)];
    if (trainIdx.length > 0) out.push([trainIdx, range(testStart, testEnd)]);
  }
  return out;
}

export interface OosAggregate {
  sharpeP10: number;
  sharpeP50: number;
  sharpeP90: number;
  /** `p75 - p25` of the finite Sharpes. */
  sharpeIqr: number;
  /** Median after dropping the single best window; the lone value when only one is finite. */
  sharpeStripped: number;
  /** Share of all windows with Sharpe > 0, NaN windows counted as not positive. */
  consistency: number;
  returnP10: number;
  returnP50: number;
  maxDdP90: number;
}

/**
 * Summarise per-window out-of-sample results. Percentiles are linear, over the finite
 * values; return and drawdown percentiles are NaN when those series are not given.
 *
 * @param windowSharpes - Sharpe ratio of each OOS window; NaN marks a window with no
 *   defined Sharpe.
 * @param windowReturns - Total return of each window.
 * @param windowMaxDd - Max drawdown of each window, in the caller's sign convention.
 *
 * @example
 * ```ts
 * oosAggregate([1, 2, -1, 3]).sharpeStripped; // 1
 * ```
 */
export function oosAggregate(
  windowSharpes: number[],
  windowReturns?: number[],
  windowMaxDd?: number[]
): OosAggregate {
  const fs = finite(windowSharpes).sort((a, b) => a - b);
  const stripped =
    fs.length > 1 ? quantile(fs.slice(0, -1), 0.5) : fs.length === 1 ? fs[0] : NaN;
  const rets = finite(windowReturns ?? []);
  const dds = finite(windowMaxDd ?? []);
  let positive = 0;
  for (const s of windowSharpes) if (s > 0) positive++;
  return {
    sharpeP10: quantile(fs, 0.1),
    sharpeP50: quantile(fs, 0.5),
    sharpeP90: quantile(fs, 0.9),
    sharpeIqr: quantile(fs, 0.75) - quantile(fs, 0.25),
    sharpeStripped: stripped,
    consistency: windowSharpes.length ? positive / windowSharpes.length : NaN,
    returnP10: quantile(rets, 0.1),
    returnP50: quantile(rets, 0.5),
    maxDdP90: quantile(dds, 0.9),
  };
}

export interface WalkForwardDecay {
  /** Mean of the finite decays `test - train`. */
  meanDecay: number;
  medianDecay: number;
  /** Fraction of the finite decays below 0. */
  pctNegative: number;
  /** OLS slope of test on train; NaN with fewer than 3 finite pairs or no spread in train. */
  slope: number;
  rSquared: number;
}

/**
 * How a metric decays from train to test across walk-forward windows.
 *
 * @param trainMetric - The metric on each window's train period.
 * @param testMetric - The metric on the same window's test period.
 * @throws MetricsError if the two inputs differ in length.
 *
 * @example
 * ```ts
 * walkForwardDecay([1, 2, 3], [0.5, 1.5, 2]).meanDecay; // -0.666...
 * ```
 */
export function walkForwardDecay(trainMetric: number[], testMetric: number[]): WalkForwardDecay {
  if (trainMetric.length !== testMetric.length) {
    throw new MetricsError(
      `trainMetric and testMetric differ in length (${trainMetric.length} vs ${testMetric.length})`
    );
  }
  const decay = finite(testMetric.map((t, i) => t - trainMetric[i]));
  let pairs = 0;
  for (let i = 0; i < trainMetric.length; i++) {
    if (Number.isFinite(trainMetric[i]) && Number.isFinite(testMetric[i])) pairs++;
  }
  const fit = ols(trainMetric, testMetric);
  const enough = pairs >= 3 && Number.isFinite(fit.slope);
  let total = 0;
  let negative = 0;
  for (const d of decay) {
    total += d;
    if (d < 0) negative++;
  }
  const has = decay.length > 0;
  return {
    meanDecay: has ? total / decay.length : NaN,
    medianDecay: quantile(decay, 0.5),
    pctNegative: has ? negative / decay.length : NaN,
    slope: enough ? fit.slope : NaN,
    rSquared: enough ? fit.rSquared : NaN,
  };
}
