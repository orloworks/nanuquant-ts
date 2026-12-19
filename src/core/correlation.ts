/**
 * Correlation metrics for nanuquant.
 *
 * This module provides correlation-based metrics including conditional correlations.
 */

import { mean, std, sum } from './utils';
import { alignPair, validateBenchmarkMatch, validateWindow } from './validation';
import { toDrawdownSeries } from './risk';

/**
 * Calculate Pearson correlation coefficient.
 *
 * @param x - First array.
 * @param y - Second array.
 * @returns Pearson correlation coefficient (-1 to 1).
 *
 * @example
 * ```ts
 * const x = [0.02, -0.01, 0.03, 0.01, -0.02];
 * const y = [0.01, -0.02, 0.02, 0.01, -0.01];
 * correlation(x, y); // ~0.77
 * ```
 */
export function correlation(x: number[], y: number[]): number {
  const [validatedX, validatedY] = alignPair(x, y, { allowEmpty: true });

  if (validatedX.length < 2) {
    return 0.0;
  }

  const n = validatedX.length;
  const meanX = mean(validatedX);
  const meanY = mean(validatedY);

  // Sample covariance (N-1 denominator)
  const covSum = sum(
    validatedX.map((xi, i) => (xi - meanX) * (validatedY[i] - meanY))
  );
  const cov = covSum / (n - 1);

  // Sample standard deviations
  const stdX = std(validatedX, 1);
  const stdY = std(validatedY, 1);

  if (stdX === 0 || stdY === 0) {
    return 0.0;
  }

  return cov / (stdX * stdY);
}

/**
 * Calculate sample covariance.
 *
 * @param x - First array.
 * @param y - Second array.
 * @param ddof - Delta degrees of freedom. Default: 1 (sample covariance).
 * @returns Sample covariance.
 *
 * @example
 * ```ts
 * const x = [0.02, -0.01, 0.03, 0.01, -0.02];
 * const y = [0.01, -0.02, 0.02, 0.01, -0.01];
 * covariance(x, y); // ~0.000175
 * ```
 */
export function covariance(x: number[], y: number[], ddof: number = 1): number {
  const [validatedX, validatedY] = alignPair(x, y, { allowEmpty: true });

  if (validatedX.length <= ddof) {
    return 0.0;
  }

  const n = validatedX.length;
  const meanX = mean(validatedX);
  const meanY = mean(validatedY);

  const covSum = sum(
    validatedX.map((xi, i) => (xi - meanX) * (validatedY[i] - meanY))
  );

  return covSum / (n - ddof);
}

/**
 * Calculate correlation during downside regimes.
 *
 * Measures correlation specifically during periods when the first series
 * experiences returns below the threshold.
 *
 * @param returns1 - First return series (used to define downside regime).
 * @param returns2 - Second return series.
 * @param options - Optional parameters.
 * @param options.threshold - Return threshold defining "downside". Default: 0.
 * @returns Pearson correlation during downside periods (-1 to 1), or NaN if insufficient data.
 *
 * @example
 * ```ts
 * const r1 = [0.02, -0.03, -0.01, 0.01, -0.02];
 * const r2 = [0.01, -0.02, 0.02, 0.01, -0.01];
 * downsideCorrelation(r1, r2); // correlation when r1 < 0
 * ```
 */
export function downsideCorrelation(
  returns1: number[],
  returns2: number[],
  options: { threshold?: number } = {}
): number {
  const [validated1, validated2] = alignPair(returns1, returns2, { allowEmpty: true });

  const { threshold = 0.0 } = options;

  // Filter to downside periods (where returns1 < threshold)
  const indices: number[] = [];
  for (let i = 0; i < validated1.length; i++) {
    if (validated1[i] < threshold) {
      indices.push(i);
    }
  }

  if (indices.length < 2) {
    return NaN;
  }

  const r1Down = indices.map((i) => validated1[i]);
  const r2Down = indices.map((i) => validated2[i]);

  return correlation(r1Down, r2Down);
}

/**
 * Calculate correlation during upside regimes.
 *
 * Measures correlation specifically during periods when the first series
 * experiences returns above the threshold.
 *
 * @param returns1 - First return series (used to define upside regime).
 * @param returns2 - Second return series.
 * @param options - Optional parameters.
 * @param options.threshold - Return threshold defining "upside". Default: 0.
 * @returns Pearson correlation during upside periods (-1 to 1), or NaN if insufficient data.
 *
 * @example
 * ```ts
 * const r1 = [0.02, -0.03, 0.01, 0.03, -0.02];
 * const r2 = [0.01, -0.02, 0.02, 0.01, -0.01];
 * upsideCorrelation(r1, r2); // correlation when r1 > 0
 * ```
 */
export function upsideCorrelation(
  returns1: number[],
  returns2: number[],
  options: { threshold?: number } = {}
): number {
  const [validated1, validated2] = alignPair(returns1, returns2, { allowEmpty: true });

  const { threshold = 0.0 } = options;

  // Filter to upside periods (where returns1 > threshold)
  const indices: number[] = [];
  for (let i = 0; i < validated1.length; i++) {
    if (validated1[i] > threshold) {
      indices.push(i);
    }
  }

  if (indices.length < 2) {
    return NaN;
  }

  const r1Up = indices.map((i) => validated1[i]);
  const r2Up = indices.map((i) => validated2[i]);

  return correlation(r1Up, r2Up);
}

/**
 * Calculate the rolling Pearson correlation of two same-length series.
 *
 * Positional, like the other rolling metrics: the output has the input's length and
 * is NaN for the first `windowSize - 1` positions, for any window where either series
 * is missing (NaN), and where either series is constant over the window (correlation
 * undefined).
 *
 * @param x - First series (e.g. strategy returns).
 * @param y - Second series observed on the same periods (e.g. benchmark).
 * @param windowSize - Size of the rolling window. Default: 126.
 * @returns Array of rolling correlations.
 * @throws BenchmarkMismatchError if the series differ in length.
 *
 * @example
 * ```ts
 * const x = [0.01, 0.02, -0.01, 0.03, 0.01, -0.02, 0.02];
 * const y = [0.005, 0.01, -0.02, 0.02, 0.005, -0.01, 0.01];
 * rollingCorrelation(x, y, 5);
 * ```
 */
export function rollingCorrelation(
  x: number[],
  y: number[],
  windowSize: number = 126
): number[] {
  validateBenchmarkMatch(x, y);
  validateWindow(windowSize, 'windowSize');
  const result: number[] = new Array(x.length).fill(NaN);

  for (let i = windowSize - 1; i < x.length; i++) {
    const start = i - windowSize + 1;
    let sx = 0;
    let sy = 0;
    let flatX = true;
    let flatY = true;
    let missing = false;
    for (let j = start; j <= i; j++) {
      if (Number.isNaN(x[j]) || Number.isNaN(y[j])) {
        missing = true;
        break;
      }
      sx += x[j];
      sy += y[j];
      if (x[j] !== x[start]) flatX = false;
      if (y[j] !== y[start]) flatY = false;
    }
    if (missing || flatX || flatY) continue;
    const mx = sx / windowSize;
    const my = sy / windowSize;
    let cov = 0;
    let vx = 0;
    let vy = 0;
    for (let j = start; j <= i; j++) {
      const dx = x[j] - mx;
      const dy = y[j] - my;
      cov += dx * dy;
      vx += dx * dx;
      vy += dy * dy;
    }
    result[i] = cov / Math.sqrt(vx * vy);
  }

  return result;
}

/**
 * Pearson correlation of two return series' drawdown series: whether the two are
 * under water at the same time and by proportionate amounts, which return
 * correlation (day-to-day moves) can miss.
 *
 * Only periods where both returns are present are kept, and the drawdowns are
 * computed on those periods, so both wealth paths skip the same days. Drawdown series
 * are persistent, so this is noisier than its value suggests; compare it with the
 * return correlation rather than test it as if the periods were independent.
 *
 * @param returnsA - Period returns.
 * @param returnsB - Period returns observed on the same periods.
 * @returns Correlation in [-1, 1]. NaN when either series never draws down, its
 *   drawdown series is constant (e.g. ruined from the first period), or fewer than
 *   two periods have both returns.
 * @throws BenchmarkMismatchError if the series differ in length.
 * @throws EmptySeriesError if no period has both returns.
 *
 * @example
 * ```ts
 * drawdownCorrelation(
 *   [0.01, -0.03, -0.02, 0.04, 0.01, -0.01],
 *   [0.02, -0.02, -0.03, 0.03, 0.02, -0.02]
 * ); // 0.9219
 * ```
 */
export function drawdownCorrelation(returnsA: number[], returnsB: number[]): number {
  const [a, b] = alignPair(returnsA, returnsB);
  const ddA = toDrawdownSeries(a);
  const ddB = toDrawdownSeries(b);
  const flat = (dd: number[]): boolean => dd.every((v) => v === dd[0]);
  if (ddA.length < 2 || flat(ddA) || flat(ddB)) return NaN;
  return Math.max(-1, Math.min(1, correlation(ddA, ddB)));
}
