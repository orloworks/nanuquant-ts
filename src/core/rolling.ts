/**
 * Rolling metrics for nanuquant.
 *
 * This module provides rolling (window-based) metrics.
 *
 * Rolling metrics annualize with `periodsPerYear` from the global config (252 by
 * default), like the core metrics, so a rolling Sharpe ratio and the full-sample
 * one are on the same scale. Pass `periodsPerYear: 365` to reproduce QuantStats.
 *
 * Missing values keep their position: any window containing a NaN return is NaN,
 * and the output always has the input's length.
 */

import { RollingGreeks } from '../types';
import { getConfig } from '../config';
import { getAnnualizationFactor, mean, std, sum } from './utils';
import { validateReturns, validateBenchmarkMatch, validateWindow } from './validation';
import { excessReturns } from './returns';
import type { RiskFree } from './returns';

/**
 * NaN both series wherever either is missing, keeping every position.
 */
function maskPair(returns: number[], benchmark: number[]): [number[], number[]] {
  validateBenchmarkMatch(returns, benchmark);
  validateReturns(returns, { allowEmpty: true, dropNaN: false });
  validateReturns(benchmark, { allowEmpty: true, dropNaN: false });
  const r: number[] = [];
  const b: number[] = [];
  for (let i = 0; i < returns.length; i++) {
    const missing = Number.isNaN(returns[i]) || Number.isNaN(benchmark[i]);
    r.push(missing ? NaN : returns[i]);
    b.push(missing ? NaN : benchmark[i]);
  }
  return [r, b];
}

/**
 * Calculate rolling standard deviation.
 *
 * @param arr - Input array.
 * @param windowSize - Size of rolling window.
 * @param ddof - Delta degrees of freedom. Default: 1.
 * @returns Array of rolling standard deviations (first windowSize-1 values are NaN).
 */
function rollingStd(arr: number[], windowSize: number, ddof: number = 1): number[] {
  const result: number[] = new Array(arr.length).fill(NaN);

  for (let i = windowSize - 1; i < arr.length; i++) {
    const window = arr.slice(i - windowSize + 1, i + 1);
    result[i] = std(window, ddof);
  }

  return result;
}

/**
 * Calculate rolling mean.
 *
 * @param arr - Input array.
 * @param windowSize - Size of rolling window.
 * @returns Array of rolling means (first windowSize-1 values are NaN).
 */
function rollingMean(arr: number[], windowSize: number): number[] {
  const result: number[] = new Array(arr.length).fill(NaN);

  for (let i = windowSize - 1; i < arr.length; i++) {
    const window = arr.slice(i - windowSize + 1, i + 1);
    result[i] = mean(window);
  }

  return result;
}

/**
 * Calculate rolling sum.
 *
 * @param arr - Input array.
 * @param windowSize - Size of rolling window.
 * @returns Array of rolling sums (first windowSize-1 values are NaN).
 */
function rollingSum(arr: number[], windowSize: number): number[] {
  const result: number[] = new Array(arr.length).fill(NaN);

  for (let i = windowSize - 1; i < arr.length; i++) {
    const window = arr.slice(i - windowSize + 1, i + 1);
    result[i] = sum(window);
  }

  return result;
}

/**
 * Calculate rolling volatility.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.rollingPeriod - Window size. Default: 126 (6 months).
 * @param options.periodsPerYear - Periods per year for annualization. Default: global config (252).
 * @param options.annualize - Whether to annualize. Default: true.
 * @returns Array of rolling volatilities.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, -0.01, 0.02, ...];
 * rollingVolatility(returns, { rollingPeriod: 10 });
 * ```
 */
export function rollingVolatility(
  returns: number[],
  options: {
    rollingPeriod?: number;
    periodsPerYear?: number;
    annualize?: boolean;
  } = {}
): number[] {
  const validated = validateReturns(returns, { allowEmpty: true, dropNaN: false });
  const {
    rollingPeriod = 126,
    periodsPerYear = getConfig().periodsPerYear,
    annualize = true,
  } = options;

  if (validated.length < rollingPeriod) {
    return new Array(validated.length).fill(NaN);
  }

  const annFactor = getAnnualizationFactor(periodsPerYear);
  const rollStd = rollingStd(validated, rollingPeriod, 1);

  if (annualize) {
    return rollStd.map((v) => (Number.isNaN(v) ? NaN : v * Math.sqrt(annFactor)));
  }

  return rollStd;
}

/**
 * Calculate rolling Sharpe ratio.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.riskFreeRate - Annualized rate, or per-period risk-free returns aligned with `returns`; see {@link excessReturns}. A period with a missing risk-free value makes its windows NaN. Default: 0.
 * @param options.rollingPeriod - Window size. Default: 126.
 * @param options.periodsPerYear - Periods per year for annualization. Default: global config (252).
 * @param options.annualize - Whether to annualize. Default: true.
 * @returns Array of rolling Sharpe ratios.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, -0.01, 0.02, ...];
 * rollingSharpe(returns, { rollingPeriod: 10 });
 * ```
 */
export function rollingSharpe(
  returns: number[],
  options: {
    riskFreeRate?: RiskFree;
    rollingPeriod?: number;
    periodsPerYear?: number;
    annualize?: boolean;
  } = {}
): number[] {
  const {
    riskFreeRate = 0.0,
    rollingPeriod = 126,
    periodsPerYear = getConfig().periodsPerYear,
    annualize = true,
  } = options;
  const annFactor = getAnnualizationFactor(periodsPerYear);
  const validated = validateReturns(
    excessReturns(returns, riskFreeRate, { periodsPerYear: annFactor }),
    { allowEmpty: true, dropNaN: false }
  );

  if (validated.length < rollingPeriod) {
    return new Array(validated.length).fill(NaN);
  }

  const rollMean = rollingMean(validated, rollingPeriod);
  // Std of excess: same as std of returns for a constant rate (QuantStats).
  const rollStd = rollingStd(validated, rollingPeriod, 1);

  // Sharpe = mean_excess / std_returns
  const result: number[] = [];
  for (let i = 0; i < validated.length; i++) {
    if (Number.isNaN(rollMean[i]) || Number.isNaN(rollStd[i]) || rollStd[i] === 0) {
      result.push(NaN);
    } else if (annualize) {
      result.push((rollMean[i] / rollStd[i]) * Math.sqrt(annFactor));
    } else {
      result.push(rollMean[i] / rollStd[i]);
    }
  }

  return result;
}

/**
 * Calculate rolling Sortino ratio.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.riskFreeRate - Annualized rate, or per-period risk-free returns aligned with `returns`; see {@link excessReturns}. A period with a missing risk-free value makes its windows NaN. Default: 0.
 * @param options.rollingPeriod - Window size. Default: 126.
 * @param options.periodsPerYear - Periods per year for annualization. Default: global config (252).
 * @param options.annualize - Whether to annualize. Default: true.
 * @returns Array of rolling Sortino ratios.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, -0.01, 0.02, ...];
 * rollingSortino(returns, { rollingPeriod: 10 });
 * ```
 */
export function rollingSortino(
  returns: number[],
  options: {
    riskFreeRate?: RiskFree;
    rollingPeriod?: number;
    periodsPerYear?: number;
    annualize?: boolean;
  } = {}
): number[] {
  const {
    riskFreeRate = 0.0,
    rollingPeriod = 126,
    periodsPerYear = getConfig().periodsPerYear,
    annualize = true,
  } = options;
  const annFactor = getAnnualizationFactor(periodsPerYear);
  const validated = validateReturns(
    excessReturns(returns, riskFreeRate, { periodsPerYear: annFactor }),
    { allowEmpty: true, dropNaN: false }
  );

  if (validated.length < rollingPeriod) {
    return new Array(validated.length).fill(NaN);
  }

  const rollMean = rollingMean(validated, rollingPeriod);

  // For downside deviation: square negative values, sum in window, divide by n, sqrt
  const negativeSquared = validated.map((r) => (Number.isNaN(r) || r < 0 ? r * r : 0));
  const rollNegSqSum = rollingSum(negativeSquared, rollingPeriod);

  const result: number[] = [];
  for (let i = 0; i < validated.length; i++) {
    if (Number.isNaN(rollMean[i]) || Number.isNaN(rollNegSqSum[i])) {
      result.push(NaN);
    } else {
      const downside = Math.sqrt(rollNegSqSum[i] / rollingPeriod);
      if (downside === 0) {
        result.push(rollMean[i] > 0 ? Infinity : NaN);
      } else if (annualize) {
        result.push((rollMean[i] / downside) * Math.sqrt(annFactor));
      } else {
        result.push(rollMean[i] / downside);
      }
    }
  }

  return result;
}

/**
 * Calculate the compound annual growth rate of each trailing window.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.rollingPeriod - Window size. Default: 126.
 * @param options.periodsPerYear - Periods per year for annualization. Default: global config (252).
 * @returns `prod(1 + r)^(periodsPerYear / rollingPeriod) - 1` per window. A window
 *   holding a return of -100% or worse (wealth wiped out) is -1.
 *
 * @example
 * ```ts
 * rollingCagr(returns, { rollingPeriod: 63 });
 * ```
 */
export function rollingCagr(
  returns: number[],
  options: { rollingPeriod?: number; periodsPerYear?: number } = {}
): number[] {
  const validated = validateReturns(returns, { allowEmpty: true, dropNaN: false });
  const { rollingPeriod = 126, periodsPerYear = getConfig().periodsPerYear } = options;
  validateWindow(rollingPeriod, 'rollingPeriod');
  const result: number[] = new Array(validated.length).fill(NaN);
  const exponent = getAnnualizationFactor(periodsPerYear) / rollingPeriod;

  for (let i = rollingPeriod - 1; i < validated.length; i++) {
    // Log-sum, as in Python, so the two agree to rounding.
    let logGrowth = 0;
    let ruined = false;
    let missing = false;
    for (let j = i - rollingPeriod + 1; j <= i; j++) {
      const r = validated[j];
      if (Number.isNaN(r)) {
        missing = true;
        break;
      }
      if (r <= -1) ruined = true;
      else logGrowth += Math.log(1 + r);
    }
    if (!missing) result[i] = ruined ? -1 : Math.exp(logGrowth * exponent) - 1;
  }

  return result;
}

/** One window from {@link worstPeriods}: inclusive positions and its return. */
export interface WorstPeriod {
  /** Position of the window's first period in the input. */
  start: number;
  /** Position of the window's last period in the input (inclusive). */
  end: number;
  /** `prod(1 + r) - 1` over the window; -1 when wealth is wiped out. */
  return: number;
}

/**
 * Find the `k` worst non-overlapping windows of `window` consecutive periods.
 *
 * Positions are those of the input as given: a window holding a missing (NaN)
 * value is skipped, and a window holding a return of -100% or worse (wealth wiped
 * out) is -1. Windows are taken greedily, worst first (on a tie, the earlier one
 * first), skipping any that shares a period with one already taken.
 *
 * For every window's return rather than the worst few (e.g. for its percentiles),
 * use `rollingCagr(returns, { rollingPeriod: w, periodsPerYear: w })`.
 *
 * @param returns - Period returns.
 * @param window - Number of consecutive periods in each window (a positive integer).
 * @param options - Optional parameters.
 * @param options.k - Number of windows to return (a positive integer). Default: 5.
 * @returns Up to `k` windows, worst first; fewer when fewer non-overlapping windows
 *   exist, none when the series is shorter than `window`.
 * @throws MetricsError if `window` or `k` is not a positive integer.
 *
 * @example
 * ```ts
 * // the 3 worst quarters (63 trading days) of daily returns
 * worstPeriods(returns, 63, { k: 3 });
 * // [{ start, end, return }, ...], worst first
 * ```
 */
export function worstPeriods(
  returns: number[],
  window: number,
  options: { k?: number } = {}
): WorstPeriod[] {
  const { k = 5 } = options;
  validateWindow(window, 'window');
  validateWindow(k, 'k');
  const values = validateReturns(returns, { allowEmpty: true, dropNaN: false });

  const candidates: { end: number; ret: number }[] = [];
  for (let end = window - 1; end < values.length; end++) {
    let growth = 1;
    let ruined = false;
    let missing = false;
    for (let j = end - window + 1; j <= end; j++) {
      const r = values[j];
      if (Number.isNaN(r)) {
        missing = true;
        break;
      }
      if (r <= -1) ruined = true;
      growth *= 1 + r;
    }
    if (!missing) candidates.push({ end, ret: ruined ? -1 : growth - 1 });
  }
  candidates.sort((a, b) => a.ret - b.ret || a.end - b.end);

  // An occupied-position mask keeps the overlap test O(window), however large k is.
  const occupied = new Uint8Array(values.length);
  const taken: WorstPeriod[] = [];
  for (const { end, ret } of candidates) {
    const start = end - window + 1;
    let free = true;
    for (let j = start; j <= end && free; j++) free = occupied[j] === 0;
    if (!free) continue;
    occupied.fill(1, start, end + 1);
    taken.push({ start, end, return: ret });
    if (taken.length === k) break;
  }
  return taken;
}

/**
 * Calculate the share of periods with a positive return in each trailing window.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.rollingPeriod - Window size. Default: 126.
 * @returns `count(r > 0) / rollingPeriod` per window: a zero return counts as a period
 *   but not as a win (unlike {@link winRate}, which drops zeros).
 *
 * @example
 * ```ts
 * rollingWinRate([0.01, 0.0, -0.01, 0.02], { rollingPeriod: 2 }); // [NaN, 0.5, 0, 0.5]
 * ```
 */
export function rollingWinRate(
  returns: number[],
  options: { rollingPeriod?: number } = {}
): number[] {
  const validated = validateReturns(returns, { allowEmpty: true, dropNaN: false });
  const { rollingPeriod = 126 } = options;
  validateWindow(rollingPeriod, 'rollingPeriod');
  const result: number[] = new Array(validated.length).fill(NaN);

  for (let i = rollingPeriod - 1; i < validated.length; i++) {
    let wins = 0;
    let missing = false;
    for (let j = i - rollingPeriod + 1; j <= i; j++) {
      const r = validated[j];
      if (Number.isNaN(r)) {
        missing = true;
        break;
      }
      if (r > 0) wins++;
    }
    if (!missing) result[i] = wins / rollingPeriod;
  }

  return result;
}

/**
 * Calculate rolling beta relative to benchmark.
 *
 * @param returns - Strategy period returns.
 * @param benchmark - Benchmark period returns.
 * @param options - Optional parameters.
 * @param options.rollingPeriod - Window size. Default: 126.
 * @returns Array of rolling betas.
 *
 * @example
 * ```ts
 * const returns = [0.02, -0.01, 0.03, 0.01, -0.02, ...];
 * const benchmark = [0.01, -0.02, 0.02, 0.01, -0.01, ...];
 * rollingBeta(returns, benchmark, { rollingPeriod: 10 });
 * ```
 */
export function rollingBeta(
  returns: number[],
  benchmark: number[],
  options: { rollingPeriod?: number } = {}
): number[] {
  const [validatedReturns, validatedBenchmark] = maskPair(returns, benchmark);

  const { rollingPeriod = 126 } = options;

  if (validatedReturns.length < rollingPeriod) {
    return new Array(validatedReturns.length).fill(NaN);
  }

  // Product of returns and benchmark
  const product = validatedReturns.map((r, i) => r * validatedBenchmark[i]);

  // Benchmark squared
  const benchSq = validatedBenchmark.map((b) => b * b);

  // Rolling means
  const rollMeanRet = rollingMean(validatedReturns, rollingPeriod);
  const rollMeanBench = rollingMean(validatedBenchmark, rollingPeriod);
  const rollMeanProduct = rollingMean(product, rollingPeriod);
  const rollMeanBenchSq = rollingMean(benchSq, rollingPeriod);

  // Beta = Cov / Var
  // Cov = E[XY] - E[X]E[Y]
  // Var = E[Y^2] - E[Y]^2
  const result: number[] = [];
  for (let i = 0; i < validatedReturns.length; i++) {
    if (
      Number.isNaN(rollMeanRet[i]) ||
      Number.isNaN(rollMeanBench[i]) ||
      Number.isNaN(rollMeanProduct[i]) ||
      Number.isNaN(rollMeanBenchSq[i])
    ) {
      result.push(NaN);
    } else {
      const cov = rollMeanProduct[i] - rollMeanRet[i] * rollMeanBench[i];
      const varBench = rollMeanBenchSq[i] - rollMeanBench[i] * rollMeanBench[i];
      if (varBench === 0) {
        result.push(NaN);
      } else {
        result.push(cov / varBench);
      }
    }
  }

  return result;
}

/**
 * Calculate rolling alpha and beta relative to benchmark.
 *
 * @param returns - Strategy period returns.
 * @param benchmark - Benchmark period returns.
 * @param options - Optional parameters.
 * @param options.rollingPeriod - Window size. Default: 126.
 * @param options.periodsPerYear - Periods per year for alpha annualization. Default: global config (252).
 * @returns Object with alpha and beta arrays.
 *
 * @example
 * ```ts
 * const returns = [0.02, -0.01, 0.03, 0.01, -0.02, ...];
 * const benchmark = [0.01, -0.02, 0.02, 0.01, -0.01, ...];
 * const { alpha, beta } = rollingGreeks(returns, benchmark);
 * ```
 */
export function rollingGreeks(
  returns: number[],
  benchmark: number[],
  options: { rollingPeriod?: number; periodsPerYear?: number } = {}
): RollingGreeks {
  const [validatedReturns, validatedBenchmark] = maskPair(returns, benchmark);

  const { rollingPeriod = 126, periodsPerYear = getConfig().periodsPerYear } = options;

  if (validatedReturns.length < rollingPeriod) {
    const empty = new Array(validatedReturns.length).fill(NaN);
    return { alpha: empty, beta: [...empty] };
  }

  const annFactor = getAnnualizationFactor(periodsPerYear);

  // Product of returns and benchmark
  const product = validatedReturns.map((r, i) => r * validatedBenchmark[i]);

  // Benchmark squared
  const benchSq = validatedBenchmark.map((b) => b * b);

  // Rolling means
  const rollMeanRet = rollingMean(validatedReturns, rollingPeriod);
  const rollMeanBench = rollingMean(validatedBenchmark, rollingPeriod);
  const rollMeanProduct = rollingMean(product, rollingPeriod);
  const rollMeanBenchSq = rollingMean(benchSq, rollingPeriod);

  const alphaResult: number[] = [];
  const betaResult: number[] = [];

  for (let i = 0; i < validatedReturns.length; i++) {
    if (
      Number.isNaN(rollMeanRet[i]) ||
      Number.isNaN(rollMeanBench[i]) ||
      Number.isNaN(rollMeanProduct[i]) ||
      Number.isNaN(rollMeanBenchSq[i])
    ) {
      alphaResult.push(NaN);
      betaResult.push(NaN);
    } else {
      const cov = rollMeanProduct[i] - rollMeanRet[i] * rollMeanBench[i];
      const varBench = rollMeanBenchSq[i] - rollMeanBench[i] * rollMeanBench[i];

      if (varBench === 0) {
        alphaResult.push(NaN);
        betaResult.push(NaN);
      } else {
        const beta = cov / varBench;
        const alphaPeriod = rollMeanRet[i] - beta * rollMeanBench[i];
        const alpha = alphaPeriod * annFactor;

        alphaResult.push(alpha);
        betaResult.push(beta);
      }
    }
  }

  return { alpha: alphaResult, beta: betaResult };
}
