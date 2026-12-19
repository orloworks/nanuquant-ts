/**
 * Tests for configurable periodsPerYear annualization in portfolio functions.
 *
 * Verifies that:
 * 1. Default periodsPerYear=252 produces the same result as the old hardcoded behaviour.
 * 2. A non-default periodsPerYear (e.g. 252*390 for minute bars) produces DIFFERENT
 *    annualized volatility.
 * 3. The scaling is correct: annualizedVol = dailyVol * sqrt(periodsPerYear).
 */

import { describe, it, expect } from "vitest";
import { cashAwareHrp, hrp } from "../../src/portfolio/allocation";
import { shrinkCovMatrix, ewmaCovMatrix } from "../../src/portfolio/covariance";

// ── Deterministic pseudo-random return series ─────────────────────────────────
// We use a simple seeded LCG to avoid a dependency on a random library.
function lcgReturns(seed: number, n: number, T: number): number[][] {
  let s = seed;
  const next = (): number => {
    s = (s * 1664525 + 1013904223) & 0xffffffff;
    return (s / 0x100000000) * 0.02 - 0.01; // uniform in [-0.01, 0.01]
  };
  return Array.from({ length: n }, () => Array.from({ length: T }, next));
}

const SERIES = lcgReturns(42, 4, 120); // 4 assets, 120 observations

// ── hrp ───────────────────────────────────────────────────────────────────────
describe("hrp — periodsPerYear parameter", () => {
  it("default periodsPerYear=252 matches explicit call with 252", () => {
    const withDefault = cashAwareHrp(SERIES);
    const withExplicit = hrp(SERIES, undefined, 252);
    expect(withDefault).toEqual(withExplicit);
  });

  it("among sleeves that all carry risk, the bisection weights don't depend on periodsPerYear (n=2)", () => {
    // The bisection reads raw covariances. periodsPerYear only decides which sleeves
    // count as cash; these sit far above the 1% cutoff at both rates.
    const two = lcgReturns(99, 2, 80);
    const weightsDefault = hrp(two, undefined, 252);
    const weightsMinute = hrp(two, undefined, 252 * 390);
    for (let i = 0; i < weightsDefault.length; i++) {
      expect(weightsDefault[i]).toBeCloseTo(weightsMinute[i], 12);
    }
  });

  it("among sleeves that all carry risk, the bisection weights don't depend on periodsPerYear (n>=3)", () => {
    const multi = lcgReturns(77, 5, 100);
    const w252 = hrp(multi, undefined, 252);
    const wMinute = hrp(multi, undefined, 252 * 390);
    for (let i = 0; i < w252.length; i++) {
      expect(w252[i]).toBeCloseTo(wMinute[i], 12);
    }
  });

  it("periodsPerYear decides whether a low-volatility sleeve counts as cash", () => {
    // Per-period std 0.0007: ~0.5% a year at 52 periods (cash), ~1.1% at 252 (not).
    const low = Array.from({ length: 120 }, (_, i) =>
      i % 2 === 0 ? 0.0007 : -0.0007,
    );
    const series = [...lcgReturns(5, 2, 120), low];
    expect(hrp(series, undefined, 52)[2]).toBe(0);
    expect(hrp(series, undefined, 252)[2]).toBeGreaterThan(0);
  });
});

// ── shrinkCovMatrix (Ledoit-Wolf) ─────────────────────────────────────────────
describe("shrinkCovMatrix — periodsPerYear parameter", () => {
  it("default periodsPerYear=252 matches explicit call with 252", () => {
    const withDefault = shrinkCovMatrix(SERIES);
    const withExplicit = shrinkCovMatrix(SERIES, "diagonal", 252);
    expect(withDefault.volatilities).toEqual(withExplicit.volatilities);
    expect(withDefault.shrinkageIntensity).toEqual(
      withExplicit.shrinkageIntensity,
    );
  });

  it("non-default periodsPerYear produces different annualized volatilities", () => {
    const daily = shrinkCovMatrix(SERIES, "diagonal", 252);
    const minute = shrinkCovMatrix(SERIES, "diagonal", 252 * 390);
    // minute vols must be much larger (sqrt(252*390) vs sqrt(252))
    const ratio = minute.volatilities[0] / daily.volatilities[0];
    expect(ratio).toBeCloseTo(Math.sqrt(390), 5);
  });

  it("annualized vol = periodVol * sqrt(periodsPerYear)", () => {
    // Extract raw per-period vol from the shrunk matrix diagonal
    // then verify scaling manually for periodsPerYear=100.
    const result100 = shrinkCovMatrix(SERIES, "diagonal", 100);
    const result252 = shrinkCovMatrix(SERIES, "diagonal", 252);

    // The ratio of annualized vols should equal sqrt(100/252)
    const expectedRatio = Math.sqrt(100 / 252);
    for (let i = 0; i < result100.volatilities.length; i++) {
      const actual = result100.volatilities[i] / result252.volatilities[i];
      expect(actual).toBeCloseTo(expectedRatio, 8);
    }
  });
});

// ── ewmaCovMatrix ─────────────────────────────────────────────────────────────
describe("ewmaCovMatrix — periodsPerYear parameter", () => {
  it("default periodsPerYear=252 matches explicit call with 252", () => {
    const withDefault = ewmaCovMatrix(SERIES);
    const withExplicit = ewmaCovMatrix(SERIES, 63, 252);
    expect(withDefault.volatilities).toEqual(withExplicit.volatilities);
  });

  it("non-default periodsPerYear produces different annualized volatilities", () => {
    const daily = ewmaCovMatrix(SERIES, 63, 252);
    const minute = ewmaCovMatrix(SERIES, 63, 252 * 390);
    const ratio = minute.volatilities[0] / daily.volatilities[0];
    expect(ratio).toBeCloseTo(Math.sqrt(390), 5);
  });

  it("annualized vol = periodVol * sqrt(periodsPerYear)", () => {
    const result100 = ewmaCovMatrix(SERIES, 63, 100);
    const result252 = ewmaCovMatrix(SERIES, 63, 252);

    const expectedRatio = Math.sqrt(100 / 252);
    for (let i = 0; i < result100.volatilities.length; i++) {
      const actual = result100.volatilities[i] / result252.volatilities[i];
      expect(actual).toBeCloseTo(expectedRatio, 8);
    }
  });
});
