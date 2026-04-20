/**
 * Pillar 2 — Correlation Reducer.
 * Pairwise correlation → per-strategy penalty multiplier.
 */

import { correlation, downsideCorrelation, rollingCorrelation } from '../core/correlation';
import { mean } from '../core/utils';

export interface PairCorrelationResult {
  strategy1: number;
  strategy2: number;
  staticRho: number;
  downsideRho: number;
  effectiveRho: number;
  trendPremium: number;
  adjustedRho: number;
  penalty: number;
}

export interface CorrelationReducerResult {
  pairs: PairCorrelationResult[];
  corrMultipliers: number[];
}

export type CorrelationTierSet = 'lenient' | 'default' | 'strict';

interface CorrelationTier {
  rho: number;
  penalty: number;
}

const TIERS_LENIENT: CorrelationTier[] = [
  { rho: 0.0, penalty: 0.00 },
  { rho: 0.4, penalty: 0.00 },
  { rho: 0.6, penalty: 0.10 },
  { rho: 0.8, penalty: 0.25 },
  { rho: 0.95, penalty: 0.60 },
];

const TIERS_DEFAULT: CorrelationTier[] = [
  { rho: 0.0, penalty: 0.00 },
  { rho: 0.3, penalty: 0.00 },
  { rho: 0.5, penalty: 0.10 },
  { rho: 0.7, penalty: 0.25 },
  { rho: 0.85, penalty: 0.40 },
  { rho: 1.0, penalty: 0.60 },
];

const TIERS_STRICT: CorrelationTier[] = [
  { rho: 0.0, penalty: 0.00 },
  { rho: 0.2, penalty: 0.00 },
  { rho: 0.4, penalty: 0.10 },
  { rho: 0.6, penalty: 0.25 },
  { rho: 0.75, penalty: 0.40 },
  { rho: 0.9, penalty: 0.60 },
];

const TIER_PRESETS: Record<CorrelationTierSet, CorrelationTier[]> = {
  lenient: TIERS_LENIENT,
  default: TIERS_DEFAULT,
  strict: TIERS_STRICT,
};

/** Linear interpolation through correlation tiers. */
function interpolatePenalty(rho: number, tiers: CorrelationTier[]): number {
  if (rho <= tiers[0].rho) return tiers[0].penalty;

  for (let i = 1; i < tiers.length; i++) {
    if (rho <= tiers[i].rho) {
      const prev = tiers[i - 1];
      const curr = tiers[i];
      const t = (rho - prev.rho) / (curr.rho - prev.rho);
      return prev.penalty + t * (curr.penalty - prev.penalty);
    }
  }

  return tiers[tiers.length - 1].penalty;
}

/**
 * Compute linear regression slope of a series.
 * slope = Σ((x - x̄)(y - ȳ)) / Σ((x - x̄)²)
 */
function linearSlope(values: number[]): number {
  const n = values.length;
  if (n < 2) return 0;
  const xMean = (n - 1) / 2;
  let num = 0, den = 0;
  const yMean = mean(values);
  for (let i = 0; i < n; i++) {
    const dx = i - xMean;
    num += dx * (values[i] - yMean);
    den += dx * dx;
  }
  return den > 0 ? num / den : 0;
}

/** Compute pairwise correlation result for two strategies. */
function computePairCorrelation(
  returns1: number[],
  returns2: number[],
  idx1: number,
  idx2: number,
  tiers: CorrelationTier[],
  rollingWindow: number
): PairCorrelationResult {
  const staticRho = correlation(returns1, returns2);
  const dsRho = downsideCorrelation(returns1, returns2);
  const downsideRho = Number.isNaN(dsRho) ? staticRho : dsRho;
  const effectiveRho = Math.max(staticRho, downsideRho);

  // Trend premium from rolling correlation slope
  let trendPremium = 0;
  if (returns1.length >= rollingWindow) {
    const rolling = rollingCorrelation(returns1, returns2, rollingWindow);
    const valid = rolling.filter(v => !Number.isNaN(v));
    if (valid.length >= 3) {
      // Use last 3 windows worth of rolling values
      const recent = valid.slice(-Math.min(valid.length, rollingWindow));
      trendPremium = linearSlope(recent) * 0.1;
    }
  }

  const adjustedRho = Math.min(Math.max(effectiveRho + trendPremium, 0), 1.0);
  const penalty = interpolatePenalty(adjustedRho, tiers);

  return {
    strategy1: idx1,
    strategy2: idx2,
    staticRho,
    downsideRho,
    effectiveRho,
    trendPremium,
    adjustedRho,
    penalty,
  };
}

/**
 * Compute correlation multipliers for all strategies.
 * @param returnSeries - returnSeries[i] = daily returns for strategy i.
 * @param tierSet - Which penalty tier set to use.
 * @param rollingWindow - Window size for rolling correlation trend (default 63).
 */
export function computeCorrelationMultipliers(
  returnSeries: number[][],
  tierSet: CorrelationTierSet = 'default',
  rollingWindow: number = 63
): CorrelationReducerResult {
  const n = returnSeries.length;
  const tiers = TIER_PRESETS[tierSet];
  const pairs: PairCorrelationResult[] = [];

  // Compute all pairwise correlations
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      pairs.push(computePairCorrelation(
        returnSeries[i], returnSeries[j], i, j, tiers, rollingWindow
      ));
    }
  }

  // Per-strategy: mean penalty across all pairs
  const corrMultipliers = new Array(n).fill(1);
  for (let i = 0; i < n; i++) {
    const myPairs = pairs.filter(p => p.strategy1 === i || p.strategy2 === i);
    if (myPairs.length === 0) continue;
    const meanPenalty = mean(myPairs.map(p => p.penalty));
    corrMultipliers[i] = Math.max(1 - meanPenalty, 0.10);
  }

  return { pairs, corrMultipliers };
}
