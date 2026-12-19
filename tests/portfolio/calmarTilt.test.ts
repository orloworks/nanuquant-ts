import { describe, it, expect } from "vitest";
import { calmarTiltWeights } from "../../src/portfolio/calmarTilt";
import { calmar } from "../../src/core/performance";

/** Build a length-N return series with a constant value, optional overrides. */
function constSeries(
  n: number,
  value: number,
  overrides: Record<number, number> = {},
): number[] {
  const out = new Array<number>(n).fill(value);
  for (const [idxStr, v] of Object.entries(overrides)) {
    out[Number(idxStr)] = v;
  }
  return out;
}

describe("calmarTiltWeights", () => {
  describe("basic invariants", () => {
    it("throws when baseline length != strategies", () => {
      expect(() =>
        calmarTiltWeights([[0.01, 0.02]], {
          baseline: [0.5, 0.5],
        }),
      ).toThrow(/baseline length/);
    });

    it("returns baseline exactly when tiltStrength = 0", () => {
      const live = [constSeries(100, 0.001), constSeries(100, 0.002)];
      const baseline = [0.4, 0.6];
      const { weights } = calmarTiltWeights(live, {
        baseline,
        tiltStrength: 0,
      });
      for (let i = 0; i < weights.length; i++) {
        expect(weights[i]).toBeCloseTo(baseline[i], 12);
      }
    });

    it("weights sum to 1", () => {
      const live = [
        constSeries(252, 0.001, { 50: -0.01 }),
        constSeries(252, 0.0008, { 100: -0.03, 101: -0.03 }),
        constSeries(252, 0.0012, { 150: -0.02 }),
      ];
      const { weights } = calmarTiltWeights(live, {
        baseline: [1 / 3, 1 / 3, 1 / 3],
        tiltStrength: 0.6,
      });
      const sum = weights.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1, 10);
    });

    it("returns empty result for zero strategies", () => {
      const r = calmarTiltWeights([], { baseline: [] });
      expect(r.weights).toEqual([]);
      expect(r.usedAbsoluteFallback).toEqual([]);
      expect(r.excludedByBacktestSign).toEqual([]);
    });
  });

  describe("Test 1 — Calmar drawdown sensitivity", () => {
    it("favors strategy with shallower drawdown when total return is similar", () => {
      // Strategy A: 252 days of +0.001 with one -0.005 (shallow drawdown).
      const aReturns = constSeries(252, 0.001, { 100: -0.005 });

      // Strategy B: 252 days of +0.001 base with a 5-day drawdown cluster.
      // The cluster of five -0.04s removes ~0.20 of cumulative return,
      // so add 5 +0.04 wins later to compensate. End up with similar total return
      // but a deep cluster drawdown.
      const bReturns = constSeries(252, 0.001, {
        120: -0.04,
        121: -0.04,
        122: -0.04,
        123: -0.04,
        124: -0.04,
        200: 0.04,
        201: 0.04,
        202: 0.04,
        203: 0.04,
        204: 0.04,
      });

      const calA = calmar(aReturns, { periodsPerYear: 252 });
      const calB = calmar(bReturns, { periodsPerYear: 252 });
      // Sanity: A should have a much higher Calmar than B.
      expect(calA).toBeGreaterThan(calB);
      // And both finite & positive (we built positive returns, with drawdowns).
      expect(Number.isFinite(calA)).toBe(true);
      expect(Number.isFinite(calB)).toBe(true);
      expect(calB).toBeGreaterThan(0);

      const { weights } = calmarTiltWeights([aReturns, bReturns], {
        baseline: [0.5, 0.5],
        tiltStrength: 0.8,
        mode: "live",
      });

      expect(weights[0]).toBeGreaterThan(weights[1] + 0.05);
    });
  });

  describe("Test 2 — tiltMode orthogonality", () => {
    it("ranking flips between live and delta when relative outperformance differs", () => {
      // Construct so:
      //   A live calmar > A backtest calmar (A is improving)
      //   B live calmar > A live calmar       (B is the live winner)
      //   B live calmar < B backtest calmar   (B is regressing)
      // Live mode picks B; Delta mode picks A.
      //
      // A live: light DD -> high calmar. A backtest: heavier DD -> lower calmar.
      const aLive = constSeries(252, 0.001, { 30: -0.005 });
      const aBack = constSeries(252, 0.001, {
        30: -0.02,
        31: -0.02,
      });

      // B live: bigger return baseline, modest DD -> highest live calmar.
      const bLive = constSeries(252, 0.0015, { 60: -0.005 });
      // B backtest: same returns but TINY drawdown -> very high calmar (higher than B live).
      const bBack = constSeries(252, 0.0015, { 60: -0.001 });

      const cAL = calmar(aLive, { periodsPerYear: 252 });
      const cAB = calmar(aBack, { periodsPerYear: 252 });
      const cBL = calmar(bLive, { periodsPerYear: 252 });
      const cBB = calmar(bBack, { periodsPerYear: 252 });

      // Sanity-check fixture geometry.
      expect(cAL).toBeGreaterThan(cAB); // A improving
      expect(cBL).toBeGreaterThan(cAL); // B is live winner
      expect(cBL).toBeLessThan(cBB); // B regressing vs backtest

      const baseline = [0.5, 0.5];

      const liveResult = calmarTiltWeights([aLive, bLive], {
        baseline,
        tiltStrength: 0.9,
        mode: "live",
      });
      // Live mode: B wins.
      expect(liveResult.weights[1]).toBeGreaterThan(liveResult.weights[0]);

      const deltaResult = calmarTiltWeights([aLive, bLive], {
        baseline,
        tiltStrength: 0.9,
        mode: "delta",
        backtestReturns: [aBack, bBack],
      });
      // Delta mode: A wins (A's delta > 0; B's delta < 0).
      expect(deltaResult.weights[0]).toBeGreaterThan(deltaResult.weights[1]);
    });
  });

  describe("Test 3 — Absolute-floor guardrail", () => {
    it("strategy with negative live calmar gets weight at most baseline*(1-tiltStrength)", () => {
      // A: positive calmar, B: negative calmar (negative annual return + drawdown).
      const aLive = constSeries(252, 0.001, { 50: -0.005 });
      // B: mostly negative returns -> negative CAGR -> negative calmar.
      const bLive = constSeries(252, -0.002, { 50: -0.04, 100: 0.001 });

      const cB = calmar(bLive, { periodsPerYear: 252 });
      expect(cB).toBeLessThan(0); // sanity

      const baseline = [0.5, 0.5];
      const tiltStrength = 0.6;
      const { weights } = calmarTiltWeights([aLive, bLive], {
        baseline,
        tiltStrength,
        mode: "live",
      });

      // Floor: B's softmax score is -Infinity, so its softmax weight is ~0.
      // Final weight ≈ (1 - tiltStrength) * baseline[B] + tiltStrength * 0
      //              = (1 - 0.6) * 0.5 = 0.2.
      const upperBound = (1 - tiltStrength) * baseline[1] + 1e-9;
      expect(weights[1]).toBeLessThanOrEqual(upperBound);
    });
  });

  describe("Test 4 — Minimum-history fallback", () => {
    it("flags strategies below minLiveHistory", () => {
      const aLive = constSeries(200, 0.001, { 50: -0.005 });
      const bLive = constSeries(30, 0.001);
      const r = calmarTiltWeights([aLive, bLive], {
        baseline: [0.5, 0.5],
        tiltStrength: 0.5,
      });
      expect(r.usedAbsoluteFallback).toEqual([false, true]);
    });
  });

  describe("Test 5 — Ratio mode basic", () => {
    it("respects ratio ranking when all backtest calmars are positive", () => {
      // A: live calmar 1.5x its backtest; B: live calmar ~equal to backtest.
      const aLive = constSeries(252, 0.0012, { 60: -0.005 });
      const aBack = constSeries(252, 0.001, { 60: -0.005 });

      const bLive = constSeries(252, 0.001, { 60: -0.005 });
      const bBack = constSeries(252, 0.001, { 60: -0.005 });

      const cAL = calmar(aLive, { periodsPerYear: 252 });
      const cAB = calmar(aBack, { periodsPerYear: 252 });
      const cBL = calmar(bLive, { periodsPerYear: 252 });
      const cBB = calmar(bBack, { periodsPerYear: 252 });
      expect(cAL / cAB).toBeGreaterThan(cBL / cBB);
      expect(cAB).toBeGreaterThan(0.001);
      expect(cBB).toBeGreaterThan(0.001);

      const r = calmarTiltWeights([aLive, bLive], {
        baseline: [0.5, 0.5],
        tiltStrength: 0.9,
        mode: "ratio",
        backtestReturns: [aBack, bBack],
      });
      expect(r.excludedByBacktestSign).toEqual([false, false]);
      expect(r.weights[0]).toBeGreaterThan(r.weights[1]);
    });
  });

  describe("Test 6 — Ratio mode exclusion", () => {
    it("excludes strategies with tiny or negative backtest calmar", () => {
      // A: backtest calmar well above epsilon.
      const aLive = constSeries(252, 0.001, { 60: -0.005 });
      const aBack = constSeries(252, 0.001, { 60: -0.005 });

      // B: backtest calmar near zero (very small CAGR).
      // Use very small positive returns with a deep drawdown to drive ratio < epsilon.
      const bLive = constSeries(252, 0.001, { 60: -0.005 });
      const bBack = constSeries(252, 0.00001, { 60: -0.5 });

      // C: backtest calmar negative (negative CAGR with a drawdown).
      const cLive = constSeries(252, 0.001, { 60: -0.005 });
      const cBack = constSeries(252, -0.002, { 60: -0.04, 100: 0.001 });

      const cBB = calmar(bBack, { periodsPerYear: 252 });
      const cCB = calmar(cBack, { periodsPerYear: 252 });
      expect(cBB).toBeLessThan(0.001); // tiny
      expect(cCB).toBeLessThan(0); // negative

      const r = calmarTiltWeights([aLive, bLive, cLive], {
        baseline: [1 / 3, 1 / 3, 1 / 3],
        tiltStrength: 0.8,
        mode: "ratio",
        backtestReturns: [aBack, bBack, cBack],
      });
      expect(r.excludedByBacktestSign).toEqual([false, true, true]);
    });
  });

  describe("Test 7 — Infinity handling", () => {
    it("does not produce NaN weights when a strategy has all-positive returns (calmar = Infinity)", () => {
      // A: all-positive returns → maxDrawdown = 0 → calmar = Infinity.
      const aLive = constSeries(252, 0.001);
      // B: positive return but with a drawdown → finite calmar.
      const bLive = constSeries(252, 0.001, { 100: -0.005 });

      const cAL = calmar(aLive, { periodsPerYear: 252 });
      const cBL = calmar(bLive, { periodsPerYear: 252 });
      expect(cAL).toBe(Number.POSITIVE_INFINITY);
      expect(Number.isFinite(cBL)).toBe(true);

      const baseline = [0.5, 0.5];
      const r = calmarTiltWeights([aLive, bLive], {
        baseline,
        tiltStrength: 0.8,
        mode: "live",
      });

      // No NaNs.
      for (const w of r.weights) {
        expect(Number.isFinite(w)).toBe(true);
        expect(Number.isNaN(w)).toBe(false);
      }
      // Sums to 1.
      const total = r.weights.reduce((a, b) => a + b, 0);
      expect(total).toBeCloseTo(1, 10);
      // A (Infinity calmar) should get a high weight relative to baseline.
      expect(r.weights[0]).toBeGreaterThan(baseline[0]);
      // And greater than B.
      expect(r.weights[0]).toBeGreaterThan(r.weights[1]);
    });
  });
});
