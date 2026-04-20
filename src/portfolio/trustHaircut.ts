/**
 * Pillar 1 — Trust Haircut.
 * Single metric: |comp(live) - comp(backtest)| → progressive drift bands.
 */

import { comp } from '../core/returns';

export interface TrustBand {
  deviation: number;
  multiplier: number;
}

export interface TrustHaircutResult {
  liveReturn: number;
  backtestReturn: number;
  deviation: number;
  trustMultiplier: number;
}

export type TrustBandPreset = 'lenient' | 'default' | 'strict';

const TRUST_BANDS_LENIENT: TrustBand[] = [
  { deviation: 0.00, multiplier: 1.00 },
  { deviation: 0.10, multiplier: 0.90 },
  { deviation: 0.25, multiplier: 0.70 },
  { deviation: 0.40, multiplier: 0.35 },
  { deviation: 0.60, multiplier: 0.10 },
];

const TRUST_BANDS_DEFAULT: TrustBand[] = [
  { deviation: 0.00, multiplier: 1.00 },
  { deviation: 0.05, multiplier: 1.00 },
  { deviation: 0.10, multiplier: 0.90 },
  { deviation: 0.20, multiplier: 0.75 },
  { deviation: 0.35, multiplier: 0.50 },
  { deviation: 0.50, multiplier: 0.10 },
];

const TRUST_BANDS_STRICT: TrustBand[] = [
  { deviation: 0.00, multiplier: 1.00 },
  { deviation: 0.03, multiplier: 0.90 },
  { deviation: 0.07, multiplier: 0.75 },
  { deviation: 0.15, multiplier: 0.50 },
  { deviation: 0.25, multiplier: 0.25 },
  { deviation: 0.35, multiplier: 0.10 },
];

export const TRUST_BAND_PRESETS: Record<TrustBandPreset, TrustBand[]> = {
  lenient: TRUST_BANDS_LENIENT,
  default: TRUST_BANDS_DEFAULT,
  strict: TRUST_BANDS_STRICT,
};

/** Minimum trading days before trust activates. */
const MIN_LIVE_DAYS = 30;

/**
 * Linear interpolation between trust bands.
 * Bands must be sorted by deviation ascending.
 */
export function interpolateBands(deviation: number, bands: TrustBand[]): number {
  if (deviation <= bands[0].deviation) return bands[0].multiplier;

  for (let i = 1; i < bands.length; i++) {
    if (deviation <= bands[i].deviation) {
      const prev = bands[i - 1];
      const curr = bands[i];
      const t = (deviation - prev.deviation) / (curr.deviation - prev.deviation);
      return prev.multiplier + t * (curr.multiplier - prev.multiplier);
    }
  }

  // Beyond last band → floor
  return bands[bands.length - 1].multiplier;
}

/**
 * Compute trust multiplier from live vs backtest returns.
 * Uses absolute deviation — both over and underperformance reduce trust.
 */
export function computeTrustMultiplier(
  liveReturns: number[],
  backtestReturns: number[],
  preset: TrustBandPreset = 'default'
): TrustHaircutResult {
  const liveReturn = liveReturns.length > 0 ? comp(liveReturns) : 0;
  const backtestReturn = backtestReturns.length > 0 ? comp(backtestReturns) : 0;
  const deviation = Math.abs(liveReturn - backtestReturn);

  // Not enough live data → full trust
  if (liveReturns.length < MIN_LIVE_DAYS) {
    return { liveReturn, backtestReturn, deviation, trustMultiplier: 1.0 };
  }

  const bands = TRUST_BAND_PRESETS[preset];
  const trustMultiplier = interpolateBands(deviation, bands);

  return { liveReturn, backtestReturn, deviation, trustMultiplier };
}
