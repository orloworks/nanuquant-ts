/**
 * Distribution metrics for nanuquant.
 *
 * This module provides statistical distribution metrics.
 * Note: jarque_bera and shapiro_wilk tests are NOT included as they require
 * statistical distribution functions (chi-squared, etc.) that need scipy.
 */

import { mean, std, filter, quantile } from './utils';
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
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (Number.isFinite(values[i])) {
      xs.push(i);
      ys.push(values[i]);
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
  const slope = sxy / sxx;
  const intercept = my - slope * mx;
  let ssRes = 0;
  for (let i = 0; i < xs.length; i++) {
    const e = ys[i] - (intercept + slope * xs[i]);
    ssRes += e * e;
  }
  return { slope, intercept, rSquared: ssTot > 0 ? 1 - ssRes / ssTot : 0 };
}
