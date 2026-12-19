/**
 * Return metrics for nanuquant.
 *
 * This module provides return-based metrics that match Python NanuQuant output.
 */

import { getConfig } from '../config';
import {
  getAnnualizationFactor,
  safeDivide,
  max as arrayMax,
  min as arrayMin,
} from './utils';
import { validateReturns } from './validation';
import { MetricsError } from '../exceptions';

/**
 * Risk-free input accepted by excess-return metrics.
 *
 * - `number`: an annualized rate, converted per period as `rate / periodsPerYear`.
 * - `number[]`: the per-period returns of a cash proxy (e.g. BIL or SGOV daily
 *   returns), aligned with the returns series and subtracted period by period.
 */
export type RiskFree = number | number[];

/**
 * Subtract a risk-free rate or series from returns, position by position.
 *
 * A NaN in the risk-free series (a day the cash proxy didn't print) takes the prior
 * period's value; leading NaNs take the first available one. A NaN return stays NaN,
 * so point metrics drop it and rolling metrics treat it as missing.
 *
 * @param returns - Period returns.
 * @param riskFree - Annualized rate, or per-period risk-free returns of the same length. Default: 0.
 * @param options.periodsPerYear - Used to de-annualize a scalar rate. Default: global config (252).
 * @returns Excess returns, same length as `returns`.
 * @throws MetricsError if a risk-free series has a different length than `returns`,
 *   or has no value at all.
 *
 * @example
 * ```ts
 * excessReturns([0.01, 0.02], 0.0252);          // [0.0099, 0.0199]
 * excessReturns([0.01, 0.02], [0.0002, 0.0001]); // [0.0098, 0.0199]
 * ```
 */
export function excessReturns(
  returns: number[],
  riskFree: RiskFree = 0,
  options: { periodsPerYear?: number } = {}
): number[] {
  const n = returns.length;
  const out = new Array<number>(n);
  const check = (v: unknown): number => {
    if (typeof v !== 'number') throw new TypeError(`Expected number, got ${typeof v}`);
    return v;
  };
  if (typeof riskFree === 'number') {
    const rf = riskFree / getAnnualizationFactor(options.periodsPerYear ?? getConfig().periodsPerYear);
    for (let i = 0; i < n; i++) out[i] = check(returns[i]) - rf;
  } else {
    if (riskFree.length !== n) {
      throw new MetricsError(`Risk-free series length (${riskFree.length}) != returns length (${n})`);
    }
    // Leading gaps back-fill from the first value; later gaps carry the prior one.
    let last = riskFree.find((v) => !Number.isNaN(v)) ?? NaN;
    if (n > 0 && Number.isNaN(last)) throw new MetricsError('Risk-free series has no values');
    for (let i = 0; i < n; i++) {
      const r = check(riskFree[i]);
      if (!Number.isNaN(r)) last = r;
      out[i] = check(returns[i]) - last;
    }
  }
  return out;
}

/**
 * Calculate total compounded return.
 *
 * @param returns - Period returns (not prices).
 * @returns Total compounded return. For example, 0.50 means 50% total return.
 *
 * @example
 * ```ts
 * const returns = [0.10, 0.05, -0.02];
 * comp(returns); // 0.1319
 * ```
 */
export function comp(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  // Product of (1 + r) for all r, minus 1
  let product = 1;
  for (const r of validated) product *= 1 + r;
  return product - 1;
}

/**
 * Calculate Compound Annual Growth Rate.
 *
 * @param returns - Period returns (not prices).
 * @param options - Optional parameters.
 * @param options.periodsPerYear - Number of periods per year for annualization.
 * @returns Compound Annual Growth Rate. For example, 0.15 means 15% annual return.
 *
 * @example
 * ```ts
 * const returns = Array(252).fill(0.01); // 1% daily for a year
 * cagr(returns, { periodsPerYear: 252 }); // ~1134.6% annualized
 * ```
 */
export function cagr(
  returns: number[],
  options: { periodsPerYear?: number } = {}
): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  const config = getConfig();
  const annFactor = getAnnualizationFactor(
    options.periodsPerYear ?? config.periodsPerYear
  );

  const totalReturn = comp(validated);

  // Wiped out: -100% a year, as in the Python library (a fractional power of <= 0 is undefined)
  if (totalReturn <= -1) {
    return -1;
  }

  const years = validated.length / annFactor;
  if (years === 0) {
    return 0.0;
  }

  return Math.pow(1 + totalReturn, 1 / years) - 1;
}

/**
 * Calculate average (arithmetic mean) return.
 *
 * @param returns - Period returns.
 * @param options.excludeZeros - Average only non-zero returns (QuantStats). Default: true.
 * @returns Arithmetic mean of returns.
 *
 * @example
 * ```ts
 * const returns = [0.01, 0.02, -0.01, 0.03];
 * avgReturn(returns); // 0.0125
 * ```
 */
export function avgReturn(
  returns: number[],
  options: { excludeZeros?: boolean } = {}
): number {
  const { excludeZeros = true } = options;
  const validated = validateReturns(returns, { allowEmpty: true });
  // QuantStats convention: a zero-return period is a period without a position.
  // Inline loops (here and below): callback helpers can't be inlined by V8 and cost ~10x on long series.
  let total = 0;
  let n = 0;
  for (let i = 0; i < validated.length; i++) {
    const r = validated[i];
    if (excludeZeros && r === 0) continue;
    total += r;
    n++;
  }
  return n === 0 ? 0.0 : total / n;
}

/**
 * Calculate average winning (positive) return.
 *
 * @param returns - Period returns.
 * @returns Average of positive returns. Returns 0.0 if no positive returns.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.03, -0.01];
 * avgWin(returns); // 0.02
 * ```
 */
export function avgWin(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  let total = 0;
  let n = 0;
  for (let i = 0; i < validated.length; i++) {
    if (validated[i] > 0) {
      total += validated[i];
      n++;
    }
  }
  return n === 0 ? 0.0 : total / n;
}

/**
 * Calculate average losing (negative) return.
 *
 * @param returns - Period returns.
 * @returns Average of negative returns. Returns 0.0 if no negative returns.
 *         Note: This returns a negative value.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.03, -0.01];
 * avgLoss(returns); // -0.015
 * ```
 */
export function avgLoss(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  let total = 0;
  let n = 0;
  for (let i = 0; i < validated.length; i++) {
    if (validated[i] < 0) {
      total += validated[i];
      n++;
    }
  }
  return n === 0 ? 0.0 : total / n;
}

/**
 * Get the best (highest) single-period return.
 *
 * @param returns - Period returns.
 * @returns Maximum return in the series.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.05, -0.01];
 * best(returns); // 0.05
 * ```
 */
export function best(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  return arrayMax(validated);
}

/**
 * Get the worst (lowest) single-period return.
 *
 * @param returns - Period returns.
 * @returns Minimum return in the series.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.05, -0.01];
 * worst(returns); // -0.02
 * ```
 */
export function worst(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  return arrayMin(validated);
}

/**
 * Calculate percentage of positive returns.
 *
 * @param returns - Period returns.
 * @param options.excludeZeros - Leave zero returns out of the denominator (QuantStats). Default: true.
 * @returns Fraction of counted returns that are positive (0 to 1).
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.03, -0.01];
 * winRate(returns); // 0.5
 * ```
 */
export function winRate(
  returns: number[],
  options: { excludeZeros?: boolean } = {}
): number {
  const { excludeZeros = true } = options;
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  let nWins = 0;
  let nZero = 0;
  for (let i = 0; i < validated.length; i++) {
    if (validated[i] > 0) nWins++;
    else if (validated[i] === 0) nZero++;
  }
  // QuantStats convention: zero-return periods are left out of the denominator.
  const nCounted = excludeZeros ? validated.length - nZero : validated.length;
  return safeDivide(nWins, nCounted, 0.0);
}

/**
 * Calculate payoff ratio (average win / average loss).
 *
 * @param returns - Period returns.
 * @returns Ratio of average win to absolute average loss.
 *          Returns 0.0 if no wins or losses.
 *
 * @example
 * ```ts
 * const returns = [0.02, -0.01, 0.03, -0.01];
 * payoffRatio(returns); // 2.5
 * ```
 */
export function payoffRatio(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  const avgW = avgWin(validated);
  const avgL = avgLoss(validated);

  // avgLoss returns negative, take absolute value
  if (avgL === 0) {
    return avgW > 0 ? Infinity : 0.0;
  }

  return safeDivide(avgW, Math.abs(avgL), 0.0);
}

/**
 * Calculate profit factor (sum of wins / sum of losses).
 *
 * @param returns - Period returns.
 * @returns Ratio of gross profits to gross losses.
 *          Returns inf if no losses, 0.0 if no wins.
 *
 * @example
 * ```ts
 * const returns = [0.02, -0.01, 0.03, -0.01];
 * profitFactor(returns); // 2.5
 * ```
 */
export function profitFactor(returns: number[]): number {
  const validated = validateReturns(returns, { allowEmpty: true });
  if (validated.length === 0) {
    return 0.0;
  }

  let sumWins = 0;
  let lossTotal = 0;
  for (let i = 0; i < validated.length; i++) {
    const r = validated[i];
    if (r > 0) sumWins += r;
    else if (r < 0) lossTotal += r;
  }
  const sumLosses = Math.abs(lossTotal);

  if (sumLosses === 0) {
    return sumWins > 0 ? Infinity : 0.0;
  }

  return safeDivide(sumWins, sumLosses, 0.0);
}

/**
 * Calculate maximum consecutive winning periods.
 *
 * @param returns - Period returns.
 * @param options.zeros - How a zero return affects a streak. `'break'` (default,
 *   QuantStats) ends it; `'skip'` ignores the period, so the streak neither grows nor
 *   resets.
 * @returns Maximum number of consecutive positive returns.
 *
 * @example
 * ```ts
 * const returns = [0.01, 0.02, 0.03, -0.01, 0.02, 0.01];
 * consecutiveWins(returns); // 3
 * ```
 */
export function consecutiveWins(
  returns: number[],
  options: { zeros?: 'break' | 'skip' } = {}
): number {
  const { zeros = 'break' } = options;
  if (zeros !== 'break' && zeros !== 'skip') {
    throw new MetricsError(`zeros must be 'break' or 'skip', got ${String(zeros)}`);
  }
  let validated = validateReturns(returns, { allowEmpty: true });
  if (zeros === 'skip') validated = validated.filter((r) => r !== 0);
  if (validated.length === 0) {
    return 0;
  }

  let maxConsecutive = 0;
  let currentConsecutive = 0;

  for (const r of validated) {
    if (r > 0) {
      currentConsecutive++;
      maxConsecutive = Math.max(maxConsecutive, currentConsecutive);
    } else {
      currentConsecutive = 0;
    }
  }

  return maxConsecutive;
}

/**
 * Calculate maximum consecutive losing periods.
 *
 * @param returns - Period returns.
 * @param options.zeros - How a zero return affects a streak. `'break'` (default,
 *   QuantStats) ends it; `'skip'` ignores the period, so the streak neither grows nor
 *   resets.
 * @returns Maximum number of consecutive negative returns.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, -0.03, -0.01, 0.02, 0.01];
 * consecutiveLosses(returns); // 3
 * ```
 */
export function consecutiveLosses(
  returns: number[],
  options: { zeros?: 'break' | 'skip' } = {}
): number {
  const { zeros = 'break' } = options;
  if (zeros !== 'break' && zeros !== 'skip') {
    throw new MetricsError(`zeros must be 'break' or 'skip', got ${String(zeros)}`);
  }
  let validated = validateReturns(returns, { allowEmpty: true });
  if (zeros === 'skip') validated = validated.filter((r) => r !== 0);
  if (validated.length === 0) {
    return 0;
  }

  let maxConsecutive = 0;
  let currentConsecutive = 0;

  for (const r of validated) {
    if (r < 0) {
      currentConsecutive++;
      maxConsecutive = Math.max(maxConsecutive, currentConsecutive);
    } else {
      currentConsecutive = 0;
    }
  }

  return maxConsecutive;
}

/**
 * Returns of holding the strategy at `leverage` times, net of financing:
 * `r_L = L * r - (L - 1) * f`, `f` the per-period financing rate. Above 1x the
 * borrowed `L - 1` costs `f`; below 1x the uninvested `1 - L` is cash and earns `f`.
 * Rebalanced to `L` every period.
 *
 * @param returns - Period returns of the unlevered strategy; NaN stays NaN.
 * @param leverage - Exposure as a multiple of equity, `>= 0`: a constant, or a series
 *   the same length as `returns` (a NaN gives a NaN result).
 * @param financingRate - An annual rate, de-annualised by `periodsPerYear`; or a cash
 *   proxy's per-period returns, missing days forward-filled, as `riskFree` in
 *   {@link excessReturns}. Default 0.
 * @param periodsPerYear - Periods per year for a scalar rate. Default: global config (252).
 * @returns Levered returns, same length. Ruin: the first period at -100% or worse
 *   returns exactly -1 and every later non-NaN period 0, so wealth stays at 0 (equity
 *   cannot go negative; the loss beyond it is the lender's).
 * @throws MetricsError if a leverage is negative or infinite (or a scalar NaN), or a
 *   leverage or financing series differs in length from `returns`.
 *
 * @example
 * ```ts
 * leveredReturns([0.01, -0.02], 2, 0.0252, 252); // [0.0199, -0.0401]
 * leveredReturns([0.1, -0.6, 0.3], 2);           // [0.2, -1, 0] (ruined in period 2)
 * ```
 */
export function leveredReturns(
  returns: number[],
  leverage: number | number[],
  financingRate: RiskFree = 0,
  periodsPerYear?: number
): number[] {
  const r = validateReturns(returns, { allowEmpty: true, dropNaN: false });
  let lev: (i: number) => number;
  if (Array.isArray(leverage)) {
    if (leverage.length !== r.length) {
      throw new MetricsError(`Leverage series length (${leverage.length}) != returns length (${r.length})`);
    }
    const l = validateReturns(leverage, { allowEmpty: true, dropNaN: false });
    if (l.some((v) => v < 0 || v === Infinity)) throw new MetricsError('leverage must be finite and >= 0');
    lev = (i) => l[i];
  } else {
    if (!(Number.isFinite(leverage) && leverage >= 0)) throw new MetricsError('leverage must be finite and >= 0');
    lev = () => leverage;
  }

  // The per-period rate: 0 - f, negated, reuses excessReturns' rate handling exactly.
  const rate = excessReturns(new Array<number>(r.length).fill(0), financingRate, { periodsPerYear });
  const out = r.map((ri, i) => lev(i) * ri - (lev(i) - 1) * -rate[i]);
  const k = out.findIndex((v) => v <= -1);
  if (k >= 0) {
    out[k] = -1;
    for (let i = k + 1; i < out.length; i++) if (!Number.isNaN(out[i])) out[i] = 0;
  }
  return out;
}
