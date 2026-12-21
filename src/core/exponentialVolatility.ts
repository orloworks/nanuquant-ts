/** Exponentially weighted volatility adapted from gs-quant. See NOTICE. */

import { MetricsError } from '../exceptions';
import { validateReturns } from './validation';

export interface ExponentialVolatilityOptions {
  beta?: number;
  periodsPerYear?: number;
}

function annualizedVolatility(
  values: number[], options: ExponentialVolatilityOptions, spread: boolean,
): number[] {
  const { beta = 0.75, periodsPerYear = 252 } = options;
  if (!(beta >= 0 && beta < 1)) throw new MetricsError('beta must be in [0, 1)');
  if (!Number.isFinite(periodsPerYear) || periodsPerYear <= 0) {
    throw new MetricsError('periodsPerYear must be positive and finite');
  }

  const series = validateReturns(values, { allowEmpty: true, dropNaN: false });
  if (beta === 0) return series.fill(NaN);

  const alpha = 1 - beta;
  const scale = Math.sqrt(periodsPerYear) * (spread ? 1 : 100);
  let oldWeight = 1;
  let variance = 0;
  let weightPairs = 0;
  let estimate = NaN;
  let level = NaN;
  let previous = NaN;
  return series.map((value) => {
    const current = Number.isFinite(value) && (spread || value > 0) ? value : NaN;
    const change = spread ? current - previous : current / previous - 1;
    previous = current;
    if (!Number.isNaN(level)) oldWeight *= beta;
    if (!Number.isFinite(change)) return estimate;
    if (Number.isNaN(level)) {
      level = change;
      return estimate;
    }

    const priorShare = oldWeight / (oldWeight + alpha);
    const newShare = alpha / (oldWeight + alpha);
    const delta = change - level;
    level += newShare * delta;
    // The unbiased variance divides by twice the sum of weight pairs.
    // Cancel the common decay before dividing so long gaps cannot erase it.
    const varianceTerm = variance + newShare * delta ** 2;
    const pairTerm = priorShare * weightPairs + newShare;
    estimate = Math.sqrt(varianceTerm / (2 * pairTerm)) * scale;
    variance = priorShare * varianceTerm;
    weightPairs = priorShare * pairTerm;
    oldWeight = 1;
    return estimate;
  });
}

/** Annualized exponentially weighted sample volatility of simple returns, in percent. */
export function exponentialVolatility(
  prices: number[], options: ExponentialVolatilityOptions = {},
): number[] {
  return annualizedVolatility(prices, options, false);
}

/** Annualized exponentially weighted sample volatility of changes, in spread units. */
export function exponentialSpreadVolatility(
  spreads: number[], options: ExponentialVolatilityOptions = {},
): number[] {
  return annualizedVolatility(spreads, options, true);
}
