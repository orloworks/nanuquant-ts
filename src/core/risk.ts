/**
 * Risk metrics for nanuquant.
 *
 * This module provides risk-based metrics that match Python NanuQuant output.
 */

import { getConfig } from '../config';
import { normPpfAccurate } from '../stats/normal';
import {
  getAnnualizationFactor,
  mean,
  std,
  min as arrayMin,
  quantile,
  filter,
  map,
} from './utils';
import { validateMinLength, validateReturns } from './validation';
import { MetricsError } from '../exceptions';
import { skewness, kurtosis } from './distribution';
import { summaryStats } from './timeseries';
import type { SummaryStats } from './timeseries';

/**
 * Calculate return volatility (standard deviation).
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.periodsPerYear - Number of periods per year for annualization.
 * @param options.annualize - If true (default), annualize the volatility.
 * @returns Annualized (or raw) volatility of returns.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, -0.01, 0.02];
 * volatility(returns, { periodsPerYear: 252 }); // ~0.248
 * ```
 */
export function volatility(
  returns: number[],
  options: { periodsPerYear?: number; annualize?: boolean } = {}
): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  const config = getConfig();
  const { periodsPerYear, annualize = true } = options;

  // Use sample std dev (ddof=1)
  const stdDev = std(validated, config.ddof);

  if (annualize) {
    const annFactor = getAnnualizationFactor(
      periodsPerYear ?? config.periodsPerYear
    );
    return stdDev * Math.sqrt(annFactor);
  }

  return stdDev;
}

/**
 * Calculate Value at Risk (VaR) using parametric method.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.sigma - Sigma multiplier for standard deviation. Default: 1.0.
 * @param options.confidence - Confidence level (e.g., 0.95 for 95%). Default: 0.95.
 * @returns VaR as a negative number representing the return at the given confidence.
 *
 * @example
 * ```ts
 * const returns = [-0.05, -0.02, 0.01, 0.03, -0.01];
 * varMetric(returns, { confidence: 0.95 }); // ~ -0.058
 * ```
 */
export function varMetric(
  returns: number[],
  options: { sigma?: number; confidence?: number } = {}
): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  const { sigma = 1.0, confidence = 0.95 } = options;

  const meanRet = mean(validated);
  const stdRet = std(validated, 1); // Sample std

  if (stdRet === 0) {
    return meanRet;
  }

  // Use parametric VaR: norm.ppf(1 - confidence, mean, sigma * std)
  return normPpfAccurate(1 - confidence, meanRet, sigma * stdRet);
}

// Alias for cleaner exports (var is a reserved word in JS)
export { varMetric as var };

/**
 * Calculate Conditional Value at Risk (Expected Shortfall).
 *
 * CVaR is the expected loss given that loss exceeds VaR.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.sigma - Sigma multiplier for VaR calculation. Default: 1.0.
 * @param options.confidence - Confidence level. Default: 0.95.
 * @param options.strict - false (default, QuantStats): the tail is `returns <= VaR` and
 *   an empty tail gives `min(returns)`. true: the tail is `returns < VaR` and an
 *   empty tail gives the VaR itself.
 * @returns CVaR as a negative number representing expected return in tail.
 *
 * @example
 * ```ts
 * const returns = [-0.10, -0.05, -0.02, 0.01, 0.03];
 * cvar(returns, { confidence: 0.95 }); // -0.10
 * ```
 */
export function cvar(
  returns: number[],
  options: { sigma?: number; confidence?: number; strict?: boolean } = {}
): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  const { sigma = 1.0, confidence = 0.95, strict = false } = options;

  // Get the VaR threshold using parametric method
  const varThreshold = varMetric(validated, { sigma, confidence });

  if (strict) {
    const tail = filter(validated, (r) => r < varThreshold);
    return tail.length > 0 ? mean(tail) : varThreshold;
  }

  // Filter observations at or below VaR to compute expected shortfall
  let tailTotal = 0;
  let nTail = 0;
  for (let i = 0; i < validated.length; i++) {
    if (validated[i] <= varThreshold) {
      tailTotal += validated[i];
      nTail++;
    }
  }

  if (nTail === 0) {
    // With small samples, the parametric VaR can be more extreme than any
    // observed return. Return the worst observed return as the best
    // empirical tail estimate rather than the parametric extrapolation.
    return arrayMin(validated);
  }

  return tailTotal / nTail;
}

/**
 * Convert returns to drawdown series.
 *
 * Drawdown at t = wealth[t] / peak[t] - 1, where the peak is the running maximum
 * of wealth starting from the starting capital (1.0), so a loss from the first
 * period is a drawdown. (QuantStats starts the peak at the first period's wealth.)
 * The output has the input's length: a missing (NaN) return gives NaN and
 * compounding carries on past it. Wealth at or below zero is ruin: -1 from then on.
 *
 * @param returns - Period returns.
 * @returns Drawdown series (always negative or zero values, NaN where input is NaN).
 *
 * @example
 * ```ts
 * const returns = [0.10, -0.05, 0.02, -0.08];
 * toDrawdownSeries(returns);
 * // [0, -0.05, -0.031, -0.10852]
 * ```
 */
export function toDrawdownSeries(returns: number[]): number[] {
  validateReturns(returns, { allowEmpty: true, dropNaN: false });

  const drawdown: number[] = [];
  let wealth = 1.0;
  let peak = 1.0;
  let ruined = false;
  for (const r of returns) {
    if (Number.isNaN(r)) {
      drawdown.push(ruined ? -1.0 : NaN);
      continue;
    }
    wealth *= 1 + r;
    if (wealth <= 0) ruined = true;
    if (wealth > peak) peak = wealth;
    drawdown.push(ruined ? -1.0 : wealth / peak - 1.0);
  }

  return drawdown;
}

/**
 * Calculate maximum drawdown.
 *
 * @param returns - Period returns.
 * @returns Maximum drawdown as a negative number (e.g., -0.30 means 30% drawdown).
 *
 * @example
 * ```ts
 * const returns = [0.10, -0.05, 0.02, -0.15, 0.05];
 * maxDrawdown(returns); // ~ -0.134
 * ```
 */
export function maxDrawdown(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  // Same recurrence as toDrawdownSeries, minimum tracked inline; validated has no NaN.
  let wealth = 1.0;
  let peak = 1.0;
  let worstDd = 0.0;
  for (let i = 0; i < validated.length; i++) {
    wealth *= 1 + validated[i];
    if (wealth <= 0) return -1.0; // ruin: drawdown stays at -1, the floor
    if (wealth > peak) peak = wealth;
    const dd = wealth / peak - 1.0;
    if (dd < worstDd) worstDd = dd;
  }
  return worstDd;
}

/**
 * Calculate the Ulcer Index (drawdown severity measure).
 *
 * @param returns - Period returns.
 * @returns Ulcer Index (always positive).
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, -0.03, 0.02];
 * ulcerIndex(returns); // ~ 0.015
 * ```
 */
export function ulcerIndex(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  const n = validated.length;
  if (n <= 1) {
    return 0.0;
  }

  const ddSeries = toDrawdownSeries(validated);

  // Square the drawdowns and sum
  let ddSquaredSum = 0;
  for (let i = 0; i < ddSeries.length; i++) ddSquaredSum += ddSeries[i] * ddSeries[i];

  // Use (n - 1) denominator to match QuantStats
  return Math.sqrt(ddSquaredSum / (n - 1));
}

/**
 * Calculate downside deviation (semi-deviation below MAR).
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.mar - Minimum Acceptable Return (per period). Default: 0.
 * @param options.periodsPerYear - Periods per year for annualization.
 * @param options.annualize - Whether to annualize the result. Default: true.
 * @returns Downside deviation.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, -0.03, 0.02];
 * downsideDeviation(returns, { mar: 0.0 }); // ~ 0.18
 * ```
 */
export function downsideDeviation(
  returns: number[],
  options: { mar?: number; periodsPerYear?: number; annualize?: boolean } = {}
): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  const config = getConfig();
  const { mar = config.mar, periodsPerYear, annualize = true } = options;

  const n = validated.length;

  // Get returns below target
  // Sum of squared returns below target, divided by total count
  let squaredSum = 0;
  let nBelow = 0;
  for (let i = 0; i < n; i++) {
    const d = validated[i] - mar;
    if (d < 0) {
      squaredSum += d * d;
      nBelow++;
    }
  }

  if (nBelow === 0) {
    return 0.0;
  }

  const dd = Math.sqrt(squaredSum / n);

  if (annualize) {
    const annFactor = getAnnualizationFactor(
      periodsPerYear ?? config.periodsPerYear
    );
    return dd * Math.sqrt(annFactor);
  }

  return dd;
}

/**
 * Calculate Value at Risk using the historical (empirical quantile) method.
 *
 * Unlike parametric VaR which assumes normality, historical VaR uses the
 * actual return distribution, capturing fat tails and skewness.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.confidence - Confidence level (e.g., 0.95). Default: 0.95.
 * @returns VaR as a negative number at the given confidence level.
 *
 * @example
 * ```ts
 * const returns = [-0.05, -0.02, 0.01, 0.03, -0.01];
 * historicalVar(returns, { confidence: 0.95 });
 * ```
 */
export function historicalVar(
  returns: number[],
  options: { confidence?: number } = {}
): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  const { confidence = 0.95 } = options;
  return quantile(validated, 1 - confidence);
}

/**
 * Calculate Conditional VaR (Expected Shortfall) using the historical method.
 *
 * Returns the average of all returns below the historical VaR threshold.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.confidence - Confidence level. Default: 0.95.
 * @returns CVaR as a negative number (expected loss in the tail).
 *
 * @example
 * ```ts
 * const returns = [-0.10, -0.05, -0.02, 0.01, 0.03];
 * historicalCvar(returns, { confidence: 0.95 });
 * ```
 */
export function historicalCvar(
  returns: number[],
  options: { confidence?: number } = {}
): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  const { confidence = 0.95 } = options;
  const varThreshold = historicalVar(validated, { confidence });
  let tailTotal = 0;
  let nTail = 0;
  for (let i = 0; i < validated.length; i++) {
    if (validated[i] <= varThreshold) {
      tailTotal += validated[i];
      nTail++;
    }
  }

  if (nTail === 0) {
    // With very few observations, no returns may fall at or below the
    // quantile-based threshold. Return the worst observed return.
    return arrayMin(validated);
  }

  return tailTotal / nTail;
}

/**
 * Calculate Entropic Value at Risk (EVaR, Ahmadi-Javid 2012).
 *
 * The tightest Chernoff bound on the loss quantile, a coherent risk measure at
 * least as conservative as CVaR:
 *   EVaR = inf_{z>0} (1/z) · ln(E[exp(z·L)] / (1 - confidence)),  L = -returns.
 * Matches Python nanuquant's `institutional.entropic_var`.
 *
 * @param returns - Period returns (at least 10 after dropping NaN).
 * @param options - Optional parameters.
 * @param options.confidence - Confidence level, strictly between 0 and 1. Default: 0.95.
 * @returns -EVaR as a signed return (a loss is negative): EVaR <= CVaR <= VaR.
 * @throws InsufficientDataError with fewer than 10 returns.
 * @throws MetricsError when confidence is outside (0, 1).
 *
 * @example
 * ```ts
 * entropicVar(returns, { confidence: 0.99 });
 * ```
 */
export function entropicVar(
  returns: number[],
  options: { confidence?: number } = {}
): number {
  const validated = validateReturns(returns);
  validateMinLength(validated, 10, 'entropicVar');
  const { confidence = 0.95 } = options;
  if (!(confidence > 0 && confidence < 1)) {
    throw new MetricsError(`confidence must be between 0 and 1, got ${confidence}`);
  }

  const losses = map(validated, (r) => -r);
  const alpha = 1 - confidence;
  let lmax = -Infinity;
  for (const l of losses) if (l > lmax) lmax = l;
  // With alpha <= share of observations at the largest loss, the infimum is that loss (z -> inf).
  if (filter(losses, (l) => l === lmax).length / losses.length >= alpha) {
    return -lmax;
  }

  // Exponents are centred on lmax so exp() never overflows.
  const logMeanExp = (z: number): number =>
    z * lmax + Math.log(mean(map(losses, (l) => Math.exp(z * (l - lmax)))));
  // The objective's derivative has the sign of g, which rises from ln(alpha) at z=0
  // to a positive limit, so bisection on g finds the minimiser without bounds on z.
  const g = (z: number): number => {
    let total = 0;
    let weighted = 0;
    for (const l of losses) {
      const w = Math.exp(z * (l - lmax));
      total += w;
      weighted += w * l;
    }
    return (z * weighted) / total - (z * lmax + Math.log(total / losses.length)) + Math.log(alpha);
  };

  let lo = 0;
  let hi = 1 / std(losses, 0);
  while (g(hi) < 0) {
    lo = hi;
    hi *= 2;
  }
  for (let i = 0; i < 100; i++) {
    const mid = 0.5 * (lo + hi);
    if (g(mid) < 0) lo = mid;
    else hi = mid;
  }
  return -(logMeanExp(hi) - Math.log(alpha)) / hi;
}

/**
 * Calculate Value at Risk using the Cornish-Fisher expansion.
 *
 * Adjusts the normal quantile using skewness and excess kurtosis to better
 * approximate the true quantile for non-normal distributions. More accurate
 * than parametric VaR for strategies with fat tails or negative skew.
 *
 * The Cornish-Fisher expansion adjusts the standard normal quantile z as:
 *   z_cf = z + (z²-1)/6 · S + (z³-3z)/24 · K - (2z³-5z)/36 · S²
 * where S = skewness, K = excess kurtosis.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.confidence - Confidence level. Default: 0.95.
 * @returns VaR as a negative number at the given confidence level.
 *
 * @example
 * ```ts
 * const returns = [-0.10, -0.05, -0.02, 0.01, 0.03, -0.08];
 * cornishFisherVar(returns, { confidence: 0.99 });
 * ```
 */
export function cornishFisherVar(
  returns: number[],
  options: { confidence?: number } = {}
): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  // Need at least 4 data points for kurtosis
  if (validated.length < 4) {
    return varMetric(validated, options);
  }

  const { confidence = 0.95 } = options;

  const mu = mean(validated);
  const sigma = std(validated, 1);

  if (sigma === 0) {
    return mu;
  }

  const s = skewness(validated);
  const k = kurtosis(validated);

  // Standard normal quantile for left tail
  const z = normPpfAccurate(1 - confidence);

  // Cornish-Fisher expansion
  const zCf =
    z +
    ((z * z - 1) / 6) * s +
    ((z * z * z - 3 * z) / 24) * k -
    ((2 * z * z * z - 5 * z) / 36) * s * s;

  return mu + zCf * sigma;
}

// ============================================
// Drawdown Episode Analysis
// ============================================

/**
 * A single drawdown episode from peak to recovery.
 */
export interface DrawdownEpisode {
  /** Index of the peak the drawdown fell from; -1 when that peak is the starting capital. */
  peakIndex: number;
  /** Index of the maximum drawdown depth within this episode. */
  troughIndex: number;
  /** Index where the portfolio recovered to the prior peak, or -1 if unrecovered. */
  recoveryIndex: number;
  /** Maximum drawdown depth (negative number, e.g. -0.20 = 20% drawdown). */
  depth: number;
  /** Duration from peak to trough in periods. */
  drawdownDuration: number;
  /** Duration from trough to recovery in periods, or -1 if unrecovered. */
  recoveryDuration: number;
  /** Total duration from peak to recovery in periods, or -1 if unrecovered. */
  totalDuration: number;
}

/**
 * Decompose the return series into individual drawdown episodes.
 *
 * Each episode tracks peak, trough, recovery, depth, and durations. Indices are
 * positions in the input (missing returns included); durations count observed
 * periods only, so a gap inside an episode doesn't lengthen it. An episode that starts with
 * the first period has peakIndex=-1: its peak is the starting capital. An
 * unrecovered drawdown (still in drawdown at end of series) has
 * recoveryIndex=-1, recoveryDuration=-1, totalDuration=-1.
 *
 * @param returns - Period returns.
 * @returns Array of drawdown episodes, ordered chronologically.
 *
 * @example
 * ```ts
 * const returns = [0.10, -0.05, -0.03, 0.04, 0.06, -0.02, 0.03];
 * const episodes = drawdownDetails(returns);
 * // episodes[0].depth ~ -0.078, episodes[0].drawdownDuration = 2
 * ```
 */
export function drawdownDetails(returns: number[]): DrawdownEpisode[] {
  const dd = toDrawdownSeries(returns);
  // Episodes are found on observed periods (ordinals); durations count observed
  // periods only, and indices are mapped back to input positions at the end.
  const pos: number[] = [];
  const spans: { peak: number; trough: number; recovery: number; depth: number }[] = [];
  let current: (typeof spans)[number] | null = null;

  for (let i = 0; i < dd.length; i++) {
    const value = dd[i];
    if (Number.isNaN(value)) continue;
    const k = pos.push(i) - 1;

    if (value < 0) {
      if (current === null) {
        current = { peak: k - 1, trough: k, recovery: -1, depth: value }; // peak -1: starting capital
      } else if (value < current.depth) {
        current.trough = k;
        current.depth = value;
      }
    } else if (current !== null) {
      current.recovery = k;
      spans.push(current);
      current = null;
    }
  }
  if (current !== null) spans.push(current);

  const at = (k: number): number => (k < 0 ? -1 : pos[k]);
  return spans.map((e) => ({
    peakIndex: at(e.peak),
    troughIndex: at(e.trough),
    recoveryIndex: at(e.recovery),
    depth: e.depth,
    drawdownDuration: e.trough - e.peak,
    recoveryDuration: e.recovery < 0 ? -1 : e.recovery - e.trough,
    totalDuration: e.recovery < 0 ? -1 : e.recovery - e.peak,
  }));
}

/**
 * Distributions of drawdown-episode depths and durations, from {@link drawdownDistribution}.
 */
export interface DrawdownDistribution {
  /** Number of kept episodes. */
  episodes: number;
  /** How many kept episodes are still open at the end (0 or 1). */
  unrecovered: number;
  /** {@link summaryStats} of the kept episodes' depths (<= 0). */
  depth: SummaryStats;
  /** {@link summaryStats} of periods from peak to deepest point, every kept episode (the open one included). */
  timeToValley: SummaryStats;
  /** {@link summaryStats} of periods from deepest point to recovery, recovered episodes only. */
  recoveryTime: SummaryStats;
  /** {@link summaryStats} of periods from peak to recovery, recovered episodes only. */
  duration: SummaryStats;
}

/**
 * Distributions of drawdown-episode depths and durations.
 *
 * Episodes are those of {@link drawdownDetails}: one starts when the drawdown falls
 * below 0 and ends on the first period the drawdown is back to >= 0. The starting
 * capital 1.0 counts as a peak, and wealth at or below zero is ruin (a drawdown of
 * -1 that never recovers). Durations count observed periods (NaN returns are
 * dropped): time to valley is `drawdownDuration`, recovery time `recoveryDuration`
 * and duration `totalDuration`.
 *
 * @param returns - Period returns. NaN values are dropped.
 * @param options - Optional parameters.
 * @param options.minDepth - Keep only episodes at least this deep, `depth <= -minDepth`
 *   (with 1e-12 of slack for float rounding, so a -10% fall passes `minDepth: 0.1`).
 *   0 (default) keeps all. Must be between 0 and 1.
 * @param options.bins - Passed to every {@link summaryStats} call, adding a `histogram`.
 * @returns Episode and unrecovered counts, and the summary of depth, time to valley,
 *   recovery time and duration. With no episodes, the four summaries have count 0.
 * @throws MetricsError if `minDepth` is not between 0 and 1 or `bins` is not a positive integer.
 *
 * @example
 * ```ts
 * const d = drawdownDistribution([0.10, -0.15, -0.10, 0.05, 0.30, -0.05]);
 * // d.episodes = 2, d.unrecovered = 1, d.timeToValley.mean = 1.5
 * // d.duration.count = 1, d.duration.max = 4
 * ```
 */
export function drawdownDistribution(
  returns: number[],
  options: { minDepth?: number; bins?: number } = {}
): DrawdownDistribution {
  const { minDepth = 0, bins } = options;
  if (!(minDepth >= 0 && minDepth <= 1)) {
    throw new MetricsError(`minDepth must be between 0 and 1, got ${minDepth}`);
  }
  // 1e-12 slack: a -10% fall computes as -0.09999999999999998 and must pass minDepth=0.1
  const kept = drawdownDetails(returns).filter((e) => e.depth <= -minDepth + 1e-12);
  const recovered = kept.filter((e) => e.recoveryIndex !== -1);
  return {
    episodes: kept.length,
    unrecovered: kept.length - recovered.length,
    depth: summaryStats(kept.map((e) => e.depth), { bins }),
    timeToValley: summaryStats(kept.map((e) => e.drawdownDuration), { bins }),
    recoveryTime: summaryStats(recovered.map((e) => e.recoveryDuration), { bins }),
    duration: summaryStats(recovered.map((e) => e.totalDuration), { bins }),
  };
}

/**
 * Calculate the duration of the deepest drawdown episode (peak to recovery).
 *
 * @param returns - Period returns.
 * @param options.includeOpen - Count observed periods to date for an open episode.
 * @returns Duration of the deepest episode, 0 if none, or -1 if still open by default.
 *
 * @example
 * ```ts
 * const returns = [0.10, -0.05, -0.03, 0.04, 0.06];
 * maxDrawdownDuration(returns); // 4 (peak at 0, recovered at 4)
 * ```
 */
export function maxDrawdownDuration(returns: number[]): number;
export function maxDrawdownDuration(returns: number[], options?: { includeOpen?: boolean }): number;
export function maxDrawdownDuration(returns: number[], options: { includeOpen?: boolean } = {}): number {
  const episodes = drawdownDetails(returns);
  if (episodes.length === 0) {
    return 0;
  }

  // Find deepest drawdown
  let deepestIdx = 0;
  let deepestDepth = 0;
  for (let i = 0; i < episodes.length; i++) {
    if (episodes[i].depth < deepestDepth) {
      deepestDepth = episodes[i].depth;
      deepestIdx = i;
    }
  }

  const deepest = episodes[deepestIdx];
  if (options.includeOpen && deepest.recoveryIndex === -1) {
    let elapsed = 0;
    for (let i = deepest.peakIndex + 1; i < returns.length; i++) {
      if (!Number.isNaN(returns[i])) elapsed++;
    }
    return elapsed;
  }
  return deepest.totalDuration;
}

/**
 * Calculate the average recovery time across all recovered drawdown episodes.
 *
 * @param returns - Period returns.
 * @returns Average recovery duration in periods, or 0 if no recovered drawdowns.
 *
 * @example
 * ```ts
 * const returns = [0.10, -0.05, 0.06, -0.03, 0.04];
 * averageRecoveryTime(returns); // average of recovery durations
 * ```
 */
export function averageRecoveryTime(returns: number[]): number {
  const episodes = drawdownDetails(returns);
  const recovered = episodes.filter((e) => e.recoveryIndex !== -1);
  if (recovered.length === 0) {
    return 0;
  }
  return mean(recovered.map((e) => e.recoveryDuration));
}

/**
 * Drawdown summary from {@link drawdownStats}. Durations are in periods.
 */
export interface DrawdownStats {
  /** Depth of the deepest episode (<= 0), 0 when there is none. */
  maxDd: number;
  /** Duration of the deepest episode (the first one on a tie). */
  maxDdDays: number;
  /** Longest duration of any episode. */
  longestDdDays: number;
  /** Mean depth over all episodes, the open one included. */
  avgDd: number;
  /** Mean duration over all episodes, the open one included. */
  avgDdDays: number;
  /** Final wealth over its running peak, minus 1. */
  currentDd: number;
  /** Duration of the open episode, 0 when there is none. */
  currentDdDays: number;
  /** Number of episodes, the open one included. */
  episodes: number;
  /**
   * Share of periods whose wealth is strictly under its running peak (drawdown < 0),
   * 0 for an empty series. Not the episode durations over `n`: an episode's duration
   * also counts periods flat at the peak before the fall, which are not under water.
   */
  timeUnderwater: number;
  /** Mean drawdown over all periods (<= 0), the periods at a peak included; 0 for an empty series. */
  avgUnderwater: number;
}

/**
 * Summarise every drawdown episode: depth, duration, averages and current state.
 *
 * An episode starts at a peak in wealth (starting capital 1.0 included) and ends
 * on the first period whose wealth is strictly above that peak; returning exactly
 * to the peak does not end it. Its duration is the number of periods after the
 * peak and before the recovery: the recovery period is not counted, an episode
 * still open at the end counts every period after its peak, and periods spent
 * flat at the peak before the fall count too. Durations are periods (trading
 * days for daily data), not calendar days. Wealth at or below zero is ruin
 * (drawdown -1). NaN returns are dropped.
 *
 * `timeUnderwater` is the share of periods with a drawdown strictly below 0 and
 * `avgUnderwater` the mean drawdown over all periods. `timeUnderwater` is not the
 * episode durations over `n`, since a duration also counts periods flat at the peak.
 *
 * @param returns - Period returns.
 * @returns Deepest, longest, average and current drawdown with their durations,
 *   the episode count, and the time spent and average depth under water.
 *
 * @example
 * ```ts
 * // wealth 1.1, 0.935, 0.8415, 0.8836, 1.1486 (new high), 1.0912
 * const s = drawdownStats([0.10, -0.15, -0.10, 0.05, 0.30, -0.05]);
 * // s.maxDd = 0.8415 / 1.1 - 1 = -0.235, s.maxDdDays = 3,
 * // s.currentDd = -0.05, s.currentDdDays = 1, s.episodes = 2,
 * // s.timeUnderwater = 4 / 6 (every period but the two new highs)
 * ```
 */
export function drawdownStats(returns: number[]): DrawdownStats {
  const values = validateReturns(returns, { allowEmpty: true });

  let wealth = 1.0;
  let peak = 1.0;
  let trough = 0.0; // deepest drawdown since the current peak
  let days = 0;
  let underwater = 0; // periods with a drawdown strictly below 0
  let ddSum = 0;
  const depths: number[] = [];
  const durations: number[] = [];
  for (const r of values) {
    wealth = Math.max(wealth * (1 + r), 0); // wealth at or below zero is ruin
    if (wealth > peak) {
      if (trough < 0) {
        depths.push(trough);
        durations.push(days);
      }
      peak = wealth;
      trough = 0;
      days = 0;
    } else {
      days++;
      const dd = wealth / peak - 1;
      trough = Math.min(trough, dd);
      if (dd < 0) {
        underwater++;
        ddSum += dd;
      }
    }
  }
  const currentDd = wealth / peak - 1;
  if (trough < 0) {
    depths.push(trough);
    durations.push(days);
  }

  let deepest = 0; // first on a tie
  let longest = 0;
  for (let i = 0; i < depths.length; i++) {
    if (depths[i] < depths[deepest]) deepest = i;
    if (durations[i] > longest) longest = durations[i];
  }
  return {
    maxDd: depths.length ? depths[deepest] : 0,
    maxDdDays: depths.length ? durations[deepest] : 0,
    longestDdDays: longest,
    avgDd: mean(depths),
    avgDdDays: mean(durations),
    currentDd,
    currentDdDays: currentDd < 0 ? days : 0,
    episodes: depths.length,
    timeUnderwater: values.length ? underwater / values.length : 0,
    avgUnderwater: values.length ? ddSum / values.length : 0,
  };
}

/** Latest observed drawdown of a return series, or zero without observations. */
export function currentDrawdownFromReturns(returns: number[]): number {
  const dd = toDrawdownSeries(returns);
  for (let i = dd.length - 1; i >= 0; i--) {
    if (!Number.isNaN(dd[i])) return dd[i];
  }
  return 0;
}
