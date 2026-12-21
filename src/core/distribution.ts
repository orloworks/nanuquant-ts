/**
 * Distribution metrics for nanuquant.
 *
 * This module provides statistical distribution metrics.
 * Note: jarque_bera and shapiro_wilk tests are NOT included as they require
 * statistical distribution functions (chi-squared, etc.) that need scipy.
 */

import { MetricsError } from '../exceptions';
import { mean, std, filter, quantile, min, max } from './utils';
import { validateReturns } from './validation';

/**
 * Calculate skewness of returns (Fisher-Pearson, bias corrected).
 *
 * @param returns - Period returns.
 * @returns Skewness. Negative indicates left tail, positive indicates right tail.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.03, -0.01, 0.05];
 * skewness(returns); // ~0.53
 * ```
 */
export function skewness(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length < 3) {
    return 0.0;
  }

  const n = validated.length;
  const m = mean(validated);
  const s = std(validated, 0); // population moments; the bias correction below assumes them

  if (s === 0) {
    return 0.0;
  }

  // Calculate third moment
  let s3 = 0;
  for (let i = 0; i < n; i++) {
    const z = (validated[i] - m) / s;
    s3 += z * z * z; // not Math.pow: ~10x faster here
  }
  const m3 = s3 / n;

  // Bias correction factor (Fisher-Pearson)
  const correction = Math.sqrt((n * (n - 1))) / (n - 2);

  return m3 * correction;
}

/**
 * Calculate excess kurtosis of returns (Fisher, bias corrected).
 *
 * @param returns - Period returns.
 * @returns Excess kurtosis. Values > 0 indicate fat tails.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.03, -0.01, 0.05];
 * kurtosis(returns); // ~ -1.38
 * ```
 */
export function kurtosis(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length < 4) {
    return 0.0;
  }

  const n = validated.length;
  const m = mean(validated);
  const s = std(validated, 0); // population moments; the bias correction below assumes them

  if (s === 0) {
    return 0.0;
  }

  // Calculate fourth moment
  let s4 = 0;
  for (let i = 0; i < n; i++) {
    const z2 = ((validated[i] - m) / s) ** 2;
    s4 += z2 * z2;
  }
  const m4 = s4 / n;

  // Bias correction factor (Fisher)
  const g2 = m4 - 3; // excess kurtosis (raw)

  // Apply bias correction
  const correction =
    ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6);

  return correction;
}

/**
 * Calculate expected return: the geometric mean return per period (QuantStats).
 *
 * @param returns - Period returns.
 * @returns Geometric mean return per period (see {@link geometricMean}).
 *
 * @example
 * ```ts
 * const returns = [0.01, 0.02, -0.01, 0.03];
 * expectedReturn(returns); // ~0.0124
 * ```
 */
export function expectedReturn(returns: number[]): number {
  return geometricMean(returns);
}

/**
 * Calculate geometric mean of returns.
 *
 * Computed from the mean log growth, so a long series neither underflows to a
 * spurious total loss nor overflows to Infinity.
 *
 * @param returns - Period returns.
 * @returns Geometric mean return per period; -1 after a total loss, NaN when
 *   wealth ends below zero.
 *
 * @example
 * ```ts
 * const returns = [0.01, 0.02, -0.01, 0.03];
 * geometricMean(returns); // ~0.0124
 * ```
 */
export function geometricMean(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  let negatives = 0;
  let logSum = 0;
  for (const r of validated) {
    const growth = 1 + r;
    if (growth === 0) return -1.0; // total loss
    if (growth < 0) negatives++;
    logSum += Math.log(Math.abs(growth));
  }
  // Wealth below zero has no real geometric mean.
  if (negatives % 2 === 1) return NaN;

  return Math.expm1(logSum / validated.length);
}

/**
 * Calculate the outlier win ratio (QuantStats definition).
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.q - Upper quantile of all returns. Default: 0.99.
 * @returns The q-quantile of all returns divided by the mean non-negative return.
 *
 * @example
 * ```ts
 * const returns = [0.01, 0.02, 0.03, 0.10, -0.01];
 * outlierWinRatio(returns, { q: 0.95 });
 * ```
 */
export function outlierWinRatio(
  returns: number[],
  options: { q?: number } = {}
): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  const up = filter(validated, (r) => r >= 0);
  if (up.length === 0) {
    return 0.0;
  }

  const { q = 0.99 } = options;
  const meanUp = mean(up);
  return meanUp === 0 ? 0.0 : quantile(validated, q) / meanUp;
}

/**
 * Calculate the outlier loss ratio (QuantStats definition).
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.q - Lower quantile of all returns. Default: 0.01.
 * @returns The q-quantile of all returns divided by the mean negative return
 *   (both negative, so the ratio is positive).
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, -0.03, -0.15, 0.02];
 * outlierLossRatio(returns, { q: 0.05 });
 * ```
 */
export function outlierLossRatio(
  returns: number[],
  options: { q?: number } = {}
): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  const down = filter(validated, (r) => r < 0);
  if (down.length === 0) {
    return 0.0;
  }

  const { q = 0.01 } = options;
  return quantile(validated, q) / mean(down);
}

/**
 * Identify returns that exceed the specified quantile threshold.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.q - Quantile threshold. Default: 0.95.
 * @returns Array containing only the outlier returns (values above the quantile).
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.10, 0.02, -0.01, 0.15, 0.03];
 * outliers(returns, { q: 0.90 }); // [0.15]
 * ```
 */
export function outliers(
  returns: number[],
  options: { q?: number } = {}
): number[] {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return [];
  }

  const { q = 0.95 } = options;

  const threshold = quantile(validated, q);
  return filter(validated, (r) => r > threshold);
}

/**
 * Remove returns that exceed the specified quantile threshold.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.q - Quantile threshold. Default: 0.95.
 * @returns Array with outlier returns removed.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.10, 0.02, -0.01, 0.15, 0.03];
 * removeOutliers(returns, { q: 0.90 }); // 6 elements
 * ```
 */
export function removeOutliers(
  returns: number[],
  options: { q?: number } = {}
): number[] {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return [];
  }

  const { q = 0.95 } = options;

  const threshold = quantile(validated, q);
  return filter(validated, (r) => r <= threshold);
}

/**
 * Identify outliers using the IQR (Interquartile Range) method.
 *
 * @param returns - Period returns.
 * @returns Array containing only the outlier returns.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.10, 0.02, -0.01, -0.15, 0.03];
 * outliersIqr(returns);
 * ```
 */
export function outliersIqr(returns: number[]): number[] {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return [];
  }

  const q1 = quantile(validated, 0.25);
  const q3 = quantile(validated, 0.75);

  const iqr = q3 - q1;
  const lowerBound = q1 - 1.5 * iqr;
  const upperBound = q3 + 1.5 * iqr;

  return filter(validated, (r) => r < lowerBound || r > upperBound);
}

/**
 * Remove outliers using the IQR (Interquartile Range) method.
 *
 * @param returns - Period returns.
 * @returns Array with outliers removed.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.10, 0.02, -0.01, -0.15, 0.03];
 * removeOutliersIqr(returns);
 * ```
 */
export function removeOutliersIqr(returns: number[]): number[] {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return [];
  }

  const q1 = quantile(validated, 0.25);
  const q3 = quantile(validated, 0.75);

  const iqr = q3 - q1;
  const lowerBound = q1 - 1.5 * iqr;
  const upperBound = q3 + 1.5 * iqr;

  return filter(validated, (r) => r >= lowerBound && r <= upperBound);
}

export interface LinearFit {
  slope: number;
  intercept: number;
  rSquared: number;
}

/**
 * Fit `values` against their position `0..n-1` by ordinary least squares.
 *
 * Centered form: `slope = Sxy / Sxx` about the means, `intercept = mean(y) -
 * slope * mean(x)`, `rSquared = 1 - SSres / SStot`. The R² of prices against time
 * over a trailing window is {@link trendClarity}.
 *
 * @param values - Any numeric series (returns, prices, equity). Non-finite values
 *   (NaN, ±Infinity) are skipped but keep their position on the x axis.
 * @returns With fewer than two usable points the line is undefined:
 *   `{ slope: NaN, intercept: NaN, rSquared: 0 }`. `rSquared` is 0 for a flat series.
 *
 * @example
 * ```ts
 * linearRegression([1, 3, 5]); // { slope: 2, intercept: 1, rSquared: 1 }
 * ```
 */
export function linearRegression(values: number[]): LinearFit {
  return ols(
    values.map((_, i) => i),
    values
  );
}

/**
 * OLS of `y` on `x` over the pairs where both are finite; see {@link linearRegression}.
 * No spread in `x` (`Sxx < 1e-12`) leaves the line undefined, like fewer than two pairs.
 * @internal
 */
export function ols(x: number[], y: number[]): LinearFit {
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < x.length; i++) {
    if (Number.isFinite(x[i]) && Number.isFinite(y[i])) {
      xs.push(x[i]);
      ys.push(y[i]);
    }
  }
  if (xs.length < 2) return { slope: NaN, intercept: NaN, rSquared: 0 };
  const mx = mean(xs);
  const my = mean(ys);
  let sxx = 0;
  let sxy = 0;
  let ssTot = 0;
  for (let i = 0; i < xs.length; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sxx += dx * dx;
    sxy += dx * dy;
    ssTot += dy * dy;
  }
  if (sxx < 1e-12) return { slope: NaN, intercept: NaN, rSquared: 0 };
  const slope = sxy / sxx;
  const intercept = my - slope * mx;
  let ssRes = 0;
  for (let i = 0; i < xs.length; i++) {
    const e = ys[i] - (intercept + slope * xs[i]);
    ssRes += e * e;
  }
  return { slope, intercept, rSquared: ssTot > 0 ? 1 - ssRes / ssTot : 0 };
}

/** `0.9 * min(sd, IQR / 1.34) * n^-0.2`; sd alone when the IQR is 0; NaN when not positive. */
function silvermanBandwidth(values: number[]): number {
  const n = values.length;
  if (n < 2) return NaN;
  const sd = std(values, 1);
  const iqr = quantile(values, 0.75) - quantile(values, 0.25);
  const spread = iqr > 0 ? Math.min(sd, iqr / 1.34) : sd;
  return spread > 0 ? 0.9 * spread * n ** -0.2 : NaN;
}

/**
 * Gaussian kernel density estimate of the return distribution:
 * `density(x) = sum(phi((x - r_i) / h)) / (n * h)`.
 *
 * @param returns - Period returns. Missing and non-finite values are skipped.
 * @param options.points - Where to evaluate the density. Default: 512 evenly spaced
 *   points from `min - 3h` to `max + 3h`, as R's `density()` (just `min` to `max` when
 *   `h` is undefined; all at 0 with no returns).
 * @param options.bandwidth - `'silverman'` (default) is
 *   `h = 0.9 * min(sd, IQR / 1.34) * n^-0.2` (Silverman 1986), with sd at ddof=1,
 *   linear-percentile IQR, and sd alone when the IQR is 0. A number is used as given
 *   and must be positive.
 * @returns `{ points, density }`. The density is NaN everywhere when the Silverman
 *   bandwidth is undefined: fewer than two returns, or a flat series.
 * @throws MetricsError for an unknown bandwidth rule or a non-positive bandwidth.
 *
 * @example
 * ```ts
 * const { points, density } = kde([-0.02, -0.01, 0, 0.01, 0.02]); // 512 points each
 * ```
 */
export function kde(
  returns: number[],
  options: { points?: number[]; bandwidth?: 'silverman' | number } = {}
): { points: number[]; density: number[] } {
  const r = validateReturns(returns, { allowEmpty: true }).filter(Number.isFinite);
  const bandwidth = options.bandwidth ?? 'silverman';
  let h: number;
  if (typeof bandwidth === 'string') {
    if (bandwidth !== 'silverman') {
      throw new MetricsError(`unsupported bandwidth '${bandwidth}'; use 'silverman' or a number`);
    }
    h = silvermanBandwidth(r);
  } else {
    h = bandwidth;
    if (!(Number.isFinite(h) && h > 0)) {
      throw new MetricsError(`bandwidth must be a positive number, got ${bandwidth}`);
    }
  }
  let points: number[];
  if (options.points === undefined) {
    const lo = r.length ? min(r) : 0;
    const hi = r.length ? max(r) : 0;
    const cut = Number.isFinite(h) ? 3 * h : 0;
    points = linspace(lo - cut, hi + cut, 512);
  } else {
    points = options.points.slice();
  }
  const density = new Array<number>(points.length).fill(NaN);
  if (Number.isFinite(h) && r.length > 0) {
    // One grid point at a time: O(1) extra memory whatever the sample size.
    const norm = r.length * h * Math.sqrt(2 * Math.PI);
    for (let i = 0; i < points.length; i++) {
      let total = 0;
      for (const v of r) {
        const z = (points[i] - v) / h;
        total += Math.exp(-0.5 * z * z);
      }
      density[i] = total / norm;
    }
  }
  return { points, density };
}

/** `num` evenly spaced values from `start` to `stop` inclusive, as numpy's `linspace`. */
function linspace(start: number, stop: number, num: number): number[] {
  const step = (stop - start) / (num - 1);
  const out = Array.from({ length: num }, (_, i) => i * step + start);
  out[num - 1] = stop;
  return out;
}

/**
 * Clip to the full-sample mean plus or minus limit sample standard deviations.
 * Adapted from gs-quant (see NOTICE). Keeps row count, order, and NaN values.
 */
export function winsorize(values: number[], limit = 2.5): number[] {
  if (!Number.isFinite(limit) || limit < 0) {
    throw new MetricsError('limit must be non-negative and finite');
  }
  const sample = validateReturns(values, { allowEmpty: true });
  if (!sample.every(Number.isFinite)) throw new MetricsError('values must be finite or missing');
  if (sample.length < 2) return values.slice();

  const center = mean(sample);
  const width = limit * std(sample);
  return values.map((value) => Math.max(center - width, Math.min(center + width, value)));
}
