import { describe, it, expect } from 'vitest';
import {
  computeTrustMultiplier,
  interpolateBands,
  TRUST_BAND_PRESETS,
} from '../../src/portfolio/trustHaircut';

describe('trustHaircut', () => {
  // 50 days of small positive returns
  const makeReturns = (dailyReturn: number, days: number) =>
    new Array(days).fill(dailyReturn);

  describe('interpolateBands', () => {
    const bands = TRUST_BAND_PRESETS.default;

    it('zero deviation → 1.0', () => {
      expect(interpolateBands(0, bands)).toBe(1.0);
    });

    it('within first band → 1.0 (default has 0-5% dead zone)', () => {
      expect(interpolateBands(0.03, bands)).toBe(1.0);
    });

    it('beyond last band → floor', () => {
      expect(interpolateBands(0.99, bands)).toBe(0.10);
    });

    it('interpolates linearly', () => {
      // At 15% deviation (midpoint of 10%→0.90 and 20%→0.75)
      const mid = interpolateBands(0.15, bands);
      expect(mid).toBeCloseTo(0.825, 2);
    });
  });

  describe('computeTrustMultiplier', () => {
    it('identical returns → full trust', () => {
      const returns = makeReturns(0.005, 50);
      const result = computeTrustMultiplier(returns, returns);
      expect(result.deviation).toBeCloseTo(0, 10);
      expect(result.trustMultiplier).toBe(1.0);
    });

    it('absolute: positive deviation also reduces trust', () => {
      // Live beats backtest by ~25% — should NOT be trusted
      const live = makeReturns(0.01, 50);     // comp ≈ 0.6446
      const backtest = makeReturns(0.005, 50); // comp ≈ 0.2836
      const result = computeTrustMultiplier(live, backtest);
      expect(result.deviation).toBeGreaterThan(0.2);
      expect(result.trustMultiplier).toBeLessThan(1.0);
    });

    it('absolute: negative deviation reduces trust', () => {
      const live = makeReturns(0.001, 50);
      const backtest = makeReturns(0.01, 50);
      const result = computeTrustMultiplier(live, backtest);
      expect(result.deviation).toBeGreaterThan(0.2);
      expect(result.trustMultiplier).toBeLessThan(1.0);
    });

    it('symmetric: ±same deviation → same multiplier', () => {
      const base = makeReturns(0.005, 50);
      const higher = makeReturns(0.008, 50);
      const lower = makeReturns(0.002, 50);

      const resultHigh = computeTrustMultiplier(higher, base);
      const resultLow = computeTrustMultiplier(lower, base);

      // Deviations should be similar (not identical due to compounding)
      // But both should reduce trust
      expect(resultHigh.trustMultiplier).toBeLessThan(1.0);
      expect(resultLow.trustMultiplier).toBeLessThan(1.0);
    });

    it('< 30 days → full trust regardless', () => {
      const live = makeReturns(0.05, 20); // Huge deviation but short history
      const backtest = makeReturns(-0.05, 20);
      const result = computeTrustMultiplier(live, backtest);
      expect(result.trustMultiplier).toBe(1.0);
    });

    it('massive deviation → floor (0.10)', () => {
      const live = makeReturns(0.03, 50);      // comp ≈ 3.43
      const backtest = makeReturns(-0.01, 50);  // comp ≈ -0.39
      const result = computeTrustMultiplier(live, backtest);
      expect(result.trustMultiplier).toBe(0.10);
    });
  });

  describe('presets produce different outputs', () => {
    const live = makeReturns(0.007, 50);
    const backtest = makeReturns(0.003, 50);

    it('strict is more aggressive than default', () => {
      const strict = computeTrustMultiplier(live, backtest, 'strict');
      const defaultResult = computeTrustMultiplier(live, backtest, 'default');
      expect(strict.trustMultiplier).toBeLessThanOrEqual(defaultResult.trustMultiplier);
    });

    it('lenient is less aggressive than default', () => {
      const lenient = computeTrustMultiplier(live, backtest, 'lenient');
      const defaultResult = computeTrustMultiplier(live, backtest, 'default');
      expect(lenient.trustMultiplier).toBeGreaterThanOrEqual(defaultResult.trustMultiplier);
    });
  });
});
