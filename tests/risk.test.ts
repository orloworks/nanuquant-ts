/**
 * Tests for risk metrics.
 */

import { describe, it, expect } from 'vitest';
import {
  volatility,
  varMetric,
  cvar,
  historicalVar,
  historicalCvar,
  cornishFisherVar,
  maxDrawdown,
  ulcerIndex,
  downsideDeviation,
  toDrawdownSeries,
  drawdownDetails,
  maxDrawdownDuration,
  averageRecoveryTime,
} from '../src/core/risk';
import {
  loadInputs,
  loadExpected,
  assertClose,
  assertArrayClose,
  normalizeExpectedArray,
  TOLERANCES,
} from './helpers';

interface RiskExpected {
  volatility: number;
  volatilityNotAnnualized: number;
  var95: number;
  var99: number;
  cvar95: number;
  cvar99: number;
  maxDrawdown: number;
  ulcerIndex: number;
  downsideDeviation: number;
  drawdownSeries: (number | null)[];
}

describe('Risk Metrics', () => {
  const inputs = loadInputs();
  const expected = loadExpected<RiskExpected>('risk');
  const returns = inputs.returns;

  it('volatility matches Python (annualized)', () => {
    const result = volatility(returns, { periodsPerYear: 252 });
    assertClose(result, expected.volatility, TOLERANCES.TIGHT, 'volatility');
  });

  it('volatility matches Python (not annualized)', () => {
    const result = volatility(returns, { annualize: false });
    assertClose(result, expected.volatilityNotAnnualized, TOLERANCES.TIGHT, 'volatility not annualized');
  });

  it('var 95% matches Python', () => {
    const result = varMetric(returns, { confidence: 0.95 });
    assertClose(result, expected.var95, TOLERANCES.TIGHT, 'var95');
  });

  it('var 99% matches Python', () => {
    const result = varMetric(returns, { confidence: 0.99 });
    assertClose(result, expected.var99, TOLERANCES.TIGHT, 'var99');
  });

  it('cvar 95% matches Python', () => {
    const result = cvar(returns, { confidence: 0.95 });
    assertClose(result, expected.cvar95, TOLERANCES.TIGHT, 'cvar95');
  });

  it('cvar 99% matches Python', () => {
    const result = cvar(returns, { confidence: 0.99 });
    assertClose(result, expected.cvar99, TOLERANCES.TIGHT, 'cvar99');
  });

  it('cvar includes returns at VaR boundary (<=, not <)', () => {
    // With enough data, CVaR filters returns <= parametric VaR.
    // Use the 500-element fixture to verify the tail is non-empty and
    // CVaR is more negative than VaR (standard ES property with large samples).
    const varValue = varMetric(returns, { confidence: 0.95 });
    const cvarValue = cvar(returns, { confidence: 0.95 });
    expect(cvarValue).toBeLessThanOrEqual(varValue);
    expect(cvarValue).not.toBe(0);
  });

  it('cvar with tiny sample falls back to worst return (no arbitrary boundary)', () => {
    // 3 returns: parametric VaR at 99% will be more extreme than any observation.
    // The empty-tail path should return the worst observed return, not the parametric VaR.
    const rets = [0.01, 0.02, -0.01];
    const result = cvar(rets, { confidence: 0.99 });
    // Should return -0.01 (worst observed), not an extrapolated parametric value
    expect(result).toBeCloseTo(-0.01, 6);
  });

  it('maxDrawdown matches Python', () => {
    const result = maxDrawdown(returns);
    assertClose(result, expected.maxDrawdown, TOLERANCES.TIGHT, 'maxDrawdown');
  });

  it('ulcerIndex matches Python', () => {
    const result = ulcerIndex(returns);
    assertClose(result, expected.ulcerIndex, TOLERANCES.TIGHT, 'ulcerIndex');
  });

  it('downsideDeviation matches Python', () => {
    const result = downsideDeviation(returns, { periodsPerYear: 252 });
    assertClose(result, expected.downsideDeviation, TOLERANCES.TIGHT, 'downsideDeviation');
  });

  it('drawdownSeries matches Python', () => {
    const result = toDrawdownSeries(returns);
    const expectedSeries = normalizeExpectedArray(expected.drawdownSeries);
    assertArrayClose(result, expectedSeries, TOLERANCES.TIGHT, 'drawdownSeries');
  });

  // Edge cases
  describe('Edge cases', () => {
    it('handles empty array', () => {
      expect(volatility([])).toBe(0);
      expect(maxDrawdown([])).toBe(0);
      expect(ulcerIndex([])).toBe(0);
    });

    it('handles all positive returns', () => {
      const allPositive = [0.01, 0.02, 0.03, 0.01];
      expect(maxDrawdown(allPositive)).toBe(0);
    });

    it('handles constant returns', () => {
      const constant = [0.01, 0.01, 0.01, 0.01];
      expect(volatility(constant)).toBe(0);
    });
  });
});

// ============================================
// Historical VaR / CVaR
// ============================================

describe('Historical VaR', () => {
  it('returns the empirical quantile', () => {
    // 20 returns, 95% VaR → 5th percentile → quantile(0.05)
    const rets = [
      -0.08, -0.06, -0.04, -0.03, -0.02,
      -0.01, 0.00, 0.005, 0.01, 0.015,
      0.02, 0.025, 0.03, 0.035, 0.04,
      0.045, 0.05, 0.055, 0.06, 0.08,
    ];
    const result = historicalVar(rets, { confidence: 0.95 });
    expect(result).toBeLessThan(0);
    // Should be near the worst returns
    expect(result).toBeGreaterThanOrEqual(-0.08);
    expect(result).toBeLessThanOrEqual(-0.04);
  });

  it('is more conservative than parametric VaR for fat-tailed data', () => {
    // Returns with a fat left tail
    const rets = [
      -0.20, -0.15, -0.01, 0.01, 0.02, 0.01, 0.015, 0.02,
      0.01, -0.005, 0.02, 0.015, 0.01, 0.025, 0.03,
      0.01, 0.02, -0.01, 0.015, 0.02,
    ];
    const hist = historicalVar(rets, { confidence: 0.95 });
    const param = varMetric(rets, { confidence: 0.95 });
    // Historical should capture the fat tail better (more negative)
    expect(hist).toBeLessThanOrEqual(param);
  });

  it('handles empty array', () => {
    expect(historicalVar([])).toBe(0);
  });

  it('handles single element', () => {
    expect(historicalVar([0.01])).toBe(0.01);
  });
});

describe('Historical CVaR', () => {
  it('is worse than historical VaR', () => {
    const rets = [
      -0.10, -0.08, -0.05, -0.02, -0.01,
      0.01, 0.02, 0.03, 0.04, 0.05,
    ];
    const hVar = historicalVar(rets, { confidence: 0.95 });
    const hCvar = historicalCvar(rets, { confidence: 0.95 });
    // CVaR is the average of the tail — should be <= VaR
    expect(hCvar).toBeLessThanOrEqual(hVar);
  });

  it('equals VaR when only one observation in tail', () => {
    const rets = [
      -0.10, 0.01, 0.02, 0.03, 0.04,
      0.05, 0.06, 0.07, 0.08, 0.09,
    ];
    const hVar = historicalVar(rets, { confidence: 0.95 });
    const hCvar = historicalCvar(rets, { confidence: 0.95 });
    // With 10 returns, 5% tail = 1 observation, so CVaR ≈ VaR
    expect(hCvar).toBeLessThanOrEqual(hVar + 0.001);
  });

  it('handles empty array', () => {
    expect(historicalCvar([])).toBe(0);
  });

  it('with tiny sample falls back to worst return (no arbitrary boundary)', () => {
    // 3 returns at 99% confidence → quantile more extreme than any observation
    // Should return worst observed return, not quantile extrapolation
    const rets = [0.01, 0.02, -0.01];
    const result = historicalCvar(rets, { confidence: 0.99 });
    expect(result).toBeCloseTo(-0.01, 6);
  });
});

// ============================================
// Cornish-Fisher VaR
// ============================================

describe('Cornish-Fisher VaR', () => {
  it('equals parametric VaR for normal-like returns', () => {
    // Symmetric returns with low kurtosis → CF ≈ parametric
    const rets = [
      0.01, -0.01, 0.015, -0.015, 0.02, -0.02, 0.01, -0.01,
      0.005, -0.005, 0.012, -0.012, 0.018, -0.018, 0.008, -0.008,
      0.011, -0.011, 0.014, -0.014,
    ];
    const cf = cornishFisherVar(rets, { confidence: 0.95 });
    const param = varMetric(rets, { confidence: 0.95 });
    // Should be very close for symmetric data
    expect(Math.abs(cf - param)).toBeLessThan(0.005);
  });

  it('is more conservative than parametric VaR for negatively-skewed data', () => {
    // Negatively skewed: occasional large losses
    const rets = [
      -0.15, -0.10, -0.08, 0.01, 0.02, 0.015, 0.02, 0.01,
      0.015, 0.02, 0.01, 0.02, 0.015, 0.01, 0.02,
      0.015, 0.01, 0.02, 0.015, 0.01,
    ];
    const cf = cornishFisherVar(rets, { confidence: 0.95 });
    const param = varMetric(rets, { confidence: 0.95 });
    // Cornish-Fisher should produce a more negative VaR (more conservative)
    expect(cf).toBeLessThan(param);
  });

  it('falls back to parametric for < 4 data points', () => {
    const rets = [-0.01, 0.02, -0.03];
    const cf = cornishFisherVar(rets, { confidence: 0.95 });
    const param = varMetric(rets, { confidence: 0.95 });
    expect(cf).toBe(param);
  });

  it('handles empty array', () => {
    expect(cornishFisherVar([])).toBe(0);
  });

  it('handles constant returns', () => {
    const constant = [0.01, 0.01, 0.01, 0.01, 0.01];
    expect(cornishFisherVar(constant)).toBe(0.01);
  });

  it('99% VaR is more extreme than 95% VaR', () => {
    const rets = [
      -0.10, -0.05, -0.03, -0.02, -0.01,
      0.01, 0.02, 0.03, 0.04, 0.05,
      -0.08, 0.02, 0.01, -0.04, 0.03,
      0.01, -0.02, 0.04, -0.01, 0.02,
    ];
    const cf95 = cornishFisherVar(rets, { confidence: 0.95 });
    const cf99 = cornishFisherVar(rets, { confidence: 0.99 });
    expect(cf99).toBeLessThan(cf95);
  });
});

// ============================================
// Drawdown Episode Analysis
// ============================================

describe('drawdownDetails', () => {
  it('identifies a single recovered drawdown', () => {
    // Up, down, down, up, up (recovers)
    const rets = [0.10, -0.05, -0.03, 0.04, 0.06];
    const episodes = drawdownDetails(rets);
    expect(episodes.length).toBe(1);

    const ep = episodes[0];
    expect(ep.peakIndex).toBe(0); // peak at cumProd[0] = 1.10
    expect(ep.troughIndex).toBe(2); // trough at cumProd[2] = 1.10 * 0.95 * 0.97
    expect(ep.recoveryIndex).toBeGreaterThan(ep.troughIndex);
    expect(ep.depth).toBeLessThan(0);
    expect(ep.drawdownDuration).toBe(2);
    expect(ep.recoveryDuration).toBeGreaterThan(0);
    expect(ep.totalDuration).toBeGreaterThan(0);
  });

  it('identifies an unrecovered drawdown', () => {
    const rets = [0.10, -0.05, -0.10, -0.05];
    const episodes = drawdownDetails(rets);
    expect(episodes.length).toBeGreaterThanOrEqual(1);

    const last = episodes[episodes.length - 1];
    expect(last.recoveryIndex).toBe(-1);
    expect(last.recoveryDuration).toBe(-1);
    expect(last.totalDuration).toBe(-1);
  });

  it('identifies multiple drawdown episodes', () => {
    // Up, down, recover, down again, recover
    const rets = [0.10, -0.05, 0.06, 0.02, -0.04, -0.02, 0.08];
    const episodes = drawdownDetails(rets);
    expect(episodes.length).toBeGreaterThanOrEqual(2);
  });

  it('returns empty for all-positive returns', () => {
    const rets = [0.01, 0.02, 0.03, 0.01, 0.02];
    const episodes = drawdownDetails(rets);
    expect(episodes.length).toBe(0);
  });

  it('returns empty for empty array', () => {
    expect(drawdownDetails([]).length).toBe(0);
  });

  it('depth matches maxDrawdown for single-episode series', () => {
    const rets = [0.10, -0.20, 0.05];
    const episodes = drawdownDetails(rets);
    const deepest = Math.min(...episodes.map((e) => e.depth));
    const md = maxDrawdown(rets);
    // Should be approximately equal
    expect(Math.abs(deepest - md)).toBeLessThan(0.001);
  });
});

describe('maxDrawdownDuration', () => {
  it('returns the total duration of the deepest drawdown', () => {
    // Create a clear drawdown then recovery
    const rets = [0.10, -0.15, -0.05, 0.10, 0.15];
    const duration = maxDrawdownDuration(rets);
    expect(duration).toBeGreaterThan(0);
  });

  it('returns -1 when deepest drawdown is unrecovered', () => {
    const rets = [0.10, -0.20, -0.10];
    const duration = maxDrawdownDuration(rets);
    expect(duration).toBe(-1);
  });

  it('returns 0 for all-positive returns', () => {
    expect(maxDrawdownDuration([0.01, 0.02, 0.03])).toBe(0);
  });

  it('returns 0 for empty array', () => {
    expect(maxDrawdownDuration([])).toBe(0);
  });
});

describe('averageRecoveryTime', () => {
  it('computes average recovery duration across episodes', () => {
    // Multiple small drawdowns that recover quickly
    const rets = [0.05, -0.02, 0.04, -0.01, 0.03, -0.015, 0.025];
    const avg = averageRecoveryTime(rets);
    // Each recovery takes ~1 period
    expect(avg).toBeGreaterThan(0);
    expect(avg).toBeLessThan(5);
  });

  it('ignores unrecovered drawdowns', () => {
    // One recovered (short), one unrecovered at end
    const rets = [0.05, -0.02, 0.04, -0.10, -0.05];
    const avg = averageRecoveryTime(rets);
    // Only counts the first (recovered) episode
    expect(avg).toBeGreaterThan(0);
  });

  it('returns 0 when no drawdowns recovered', () => {
    const rets = [0.10, -0.20, -0.10];
    expect(averageRecoveryTime(rets)).toBe(0);
  });

  it('returns 0 for all-positive returns', () => {
    expect(averageRecoveryTime([0.01, 0.02, 0.03])).toBe(0);
  });

  it('returns 0 for empty array', () => {
    expect(averageRecoveryTime([])).toBe(0);
  });
});
