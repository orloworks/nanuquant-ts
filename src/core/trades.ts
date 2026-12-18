/**
 * Trading metrics for nanuquant (port of Python nanuquant `advanced/trades.py`).
 *
 * Autocorrelation-adjusted ("smart") ratios, Serenity and CPC indexes, risk of ruin
 * and market exposure, all following the QuantStats definitions.
 */

import { MetricsError } from '../exceptions';
import { correlation } from './correlation';
import { sharpe, sortino } from './performance';
import { payoffRatio, profitFactor, winRate } from './returns';
import { cvar, toDrawdownSeries, ulcerIndex } from './risk';
import { count, mean, std, sum } from './utils';
import { validateReturns } from './validation';

// These drop NaN before calling sharpe/sortino, so a risk-free series would misalign.
function rateOnly(riskFreeRate: unknown): void {
  if (riskFreeRate !== undefined && typeof riskFreeRate !== 'number') {
    throw new TypeError(
      'riskFreeRate must be a rate here; pass excessReturns(returns, rf) with rate 0'
    );
  }
}

/**
 * Autocorrelation penalty used by the smart ratios (QuantStats).
 *
 * `sqrt(1 + 2 * sum_{k=1}^{n-1} ((n - k) / n) * |rho|^k)`, with `rho` the lag-1
 * Pearson correlation of the series with itself.
 *
 * @param returns - Period returns. NaN values are dropped.
 * @returns Penalty factor (>= 1). 1 when there are fewer than 3 returns or the
 *   lag-1 correlation is undefined (a constant series).
 *
 * @example
 * ```ts
 * autocorrPenalty([0.01, 0.02, 0.03, 0.04]); // 2: rho = 1, sqrt(1 + 2 * (3 + 2 + 1) / 4)
 * ```
 */
export function autocorrPenalty(returns: number[]): number {
  const r = validateReturns(returns, { allowEmpty: true });
  const n = r.length;
  if (n < 3) return 1.0;
  const rho = Math.abs(correlation(r.slice(0, -1), r.slice(1)));
  let acc = 0;
  let pow = 1;
  for (let k = 1; k < n && pow !== 0; k++) {
    pow *= rho; // underflows to 0 for large k, which ends the sum
    acc += ((n - k) / n) * pow;
  }
  return Math.sqrt(1 + 2 * acc);
}

/**
 * Sharpe ratio divided by the autocorrelation penalty (QuantStats `smart_sharpe`).
 *
 * @param returns - Period returns.
 * @param options.riskFreeRate - Annualized rate (a number only). For a per-period
 *   risk-free series, pass `excessReturns(returns, rf)` and leave this at 0.
 * @param options.periodsPerYear - Periods per year for annualization.
 * @returns `sharpe / autocorrPenalty`, or 0 for fewer than 3 returns.
 * @throws TypeError if `riskFreeRate` is a series.
 *
 * @example
 * ```ts
 * smartSharpe(returns);
 * smartSharpe(excessReturns(returns, bilReturns)); // series risk-free
 * ```
 */
export function smartSharpe(
  returns: number[],
  options: { riskFreeRate?: number; periodsPerYear?: number } = {}
): number {
  rateOnly(options.riskFreeRate);
  const r = validateReturns(returns, { allowEmpty: true });
  if (r.length < 3) return 0.0;
  return sharpe(r, options) / autocorrPenalty(r);
}

/**
 * Sortino ratio divided by the autocorrelation penalty (QuantStats `smart_sortino`).
 *
 * @param returns - Period returns.
 * @param options.riskFreeRate - Annualized rate (a number only). For a per-period
 *   risk-free series, pass `excessReturns(returns, rf)` and leave this at 0.
 * @param options.periodsPerYear - Periods per year for annualization.
 * @returns `sortino / autocorrPenalty`, or 0 for fewer than 3 returns.
 * @throws TypeError if `riskFreeRate` is a series.
 *
 * @example
 * ```ts
 * smartSortino(returns, { riskFreeRate: 0.02 });
 * ```
 */
export function smartSortino(
  returns: number[],
  options: { riskFreeRate?: number; periodsPerYear?: number } = {}
): number {
  rateOnly(options.riskFreeRate);
  const r = validateReturns(returns, { allowEmpty: true });
  if (r.length < 3) return 0.0;
  return sortino(r, options) / autocorrPenalty(r);
}

/**
 * Sortino ratio divided by sqrt(2) (QuantStats `adjusted_sortino`, Jack Schwager's
 * adjustment), which makes it comparable with the Sharpe ratio.
 *
 * @param returns - Period returns.
 * @param options.riskFreeRate - Annualized rate (a number only). For a per-period
 *   risk-free series, pass `excessReturns(returns, rf)` and leave this at 0.
 * @param options.periodsPerYear - Periods per year for annualization.
 * @returns `sortino / sqrt(2)`, or 0 for an empty series.
 * @throws TypeError if `riskFreeRate` is a series.
 *
 * @example
 * ```ts
 * adjustedSortino(returns); // sortino(returns) / Math.SQRT2
 * ```
 */
export function adjustedSortino(
  returns: number[],
  options: { riskFreeRate?: number; periodsPerYear?: number } = {}
): number {
  rateOnly(options.riskFreeRate);
  const r = validateReturns(returns, { allowEmpty: true });
  if (r.length === 0) return 0.0;
  return sortino(r, options) / Math.SQRT2;
}

/**
 * Risk-of-ruin heuristic (QuantStats `risk_of_ruin`).
 *
 * `((1 - W) / (1 + W))^n` with `W` the {@link winRate} and `n` the number of periods,
 * computed in log space so it cannot overflow. Goes to 0 for any long series that
 * wins at all.
 *
 * @param returns - Period returns.
 * @returns Value in [0, 1]; 1 for an empty series or one that never wins.
 *
 * @example
 * ```ts
 * riskOfRuin([0.01, -0.01, 0.02, -0.02]); // (0.5 / 1.5)^4 = 0.0123
 * ```
 */
export function riskOfRuin(returns: number[]): number {
  const r = validateReturns(returns, { allowEmpty: true });
  const w = winRate(r);
  if (r.length === 0 || w <= 0) return 1.0;
  return Math.exp(r.length * Math.log((1 - w) / (1 + w)));
}

/**
 * CPC index (QuantStats `cpc_index`): `profitFactor * winRate * payoffRatio`.
 * Above 1 suggests a robust edge.
 *
 * @param returns - Period returns.
 * @returns CPC index; Infinity with wins and no losses, 0 for an empty series.
 *
 * @example
 * ```ts
 * cpcIndex([0.02, -0.01, 0.03, -0.01]); // 2.5 * 0.5 * 2.5 = 3.125
 * ```
 */
export function cpcIndex(returns: number[]): number {
  const r = validateReturns(returns, { allowEmpty: true });
  if (r.length === 0) return 0.0;
  return profitFactor(r) * winRate(r) * payoffRatio(r);
}

/**
 * Serenity index (QuantStats formula): `sum(r) / (ulcerIndex * pitfall)`, where
 * `pitfall = -CVaR(drawdowns) / std(r)` penalises deep drawdowns relative to
 * everyday volatility. Higher is better.
 *
 * CVaR of the drawdown series, by `cvarMethod`:
 * - `'parametric'` (default, matches Python nanuquant): {@link cvar} at 95% of
 *   {@link toDrawdownSeries}, i.e. the mean of drawdowns at or below the normal VaR.
 * - `'empirical'`: the mean of the `floor(0.05 m) + 1` lowest values of the drawdown
 *   series with a leading 0 for inception, `m` being that series' length (n + 1).
 *
 * Drawdowns are measured from starting capital 1.0, so a series that opens with a
 * loss can differ from QuantStats.
 *
 * @param returns - Period returns.
 * @param options.cvarMethod - `'parametric'` (default) or `'empirical'`.
 * @returns Serenity index. With no drawdown or no volatility: Infinity if the summed
 *   return is positive, else 0. 0 for an empty series.
 *
 * @example
 * ```ts
 * serenityIndex(returns);
 * serenityIndex(returns, { cvarMethod: 'empirical' });
 * ```
 */
export function serenityIndex(
  returns: number[],
  options: { cvarMethod?: 'parametric' | 'empirical' } = {}
): number {
  const { cvarMethod = 'parametric' } = options;
  if (cvarMethod !== 'parametric' && cvarMethod !== 'empirical') {
    throw new MetricsError(`cvarMethod must be 'parametric' or 'empirical', got ${String(cvarMethod)}`);
  }
  const r = validateReturns(returns, { allowEmpty: true });
  if (r.length === 0) return 0.0;
  const total = sum(r);
  const sd = std(r, 1);
  const ui = ulcerIndex(r);
  const degenerate = total > 0 ? Infinity : 0.0;
  if (sd === 0 || ui === 0) return degenerate;

  const dd = toDrawdownSeries(r);
  let ddCvar: number;
  if (cvarMethod === 'parametric') {
    ddCvar = cvar(dd);
  } else {
    const sorted = [0, ...dd].sort((a, b) => a - b);
    ddCvar = mean(sorted.slice(0, Math.floor(sorted.length / 20) + 1));
  }
  const pitfall = -ddCvar / sd;
  if (pitfall === 0) return degenerate;
  return total / (ui * pitfall);
}

/**
 * Market exposure: the share of periods with a non-zero return (QuantStats
 * `exposure`, without its rounding up to two decimals).
 *
 * @param returns - Period returns.
 * @returns Fraction in [0, 1]; 0 for an empty series.
 *
 * @example
 * ```ts
 * exposure([0.01, 0, -0.02, 0, 0.03]); // 0.6
 * ```
 */
export function exposure(returns: number[]): number {
  const r = validateReturns(returns, { allowEmpty: true });
  if (r.length === 0) return 0.0;
  return count(r, (v) => v !== 0) / r.length;
}
