import { describe, it, expect } from "vitest";
import { sortinoTiltWeights } from "../../src/portfolio/sortinoTilt";
import { sortino } from "../../src/core/performance";

/**
 * Sortino-tilt allocation tests.
 *
 * Spec 022 — Wave 1, Task B. Mirrors sharpeTilt.test.ts but uses Sortino-
 * calibrated fixtures.
 */

const TOLERANCE = 1e-10;

function expectSumToOne(weights: number[]): void {
  const total = weights.reduce((a, b) => a + b, 0);
  expect(Math.abs(total - 1)).toBeLessThan(TOLERANCE);
}

describe("sortinoTiltWeights — basic invariants", () => {
  it("throws when baseline length mismatches input", () => {
    expect(() =>
      sortinoTiltWeights(
        [
          [0.01, 0.02],
          [0.03, -0.01],
        ],
        {
          baseline: [0.5, 0.3, 0.2],
        },
      ),
    ).toThrow();
  });

  it("returns baseline exactly when tiltStrength = 0", () => {
    const liveReturns = [
      Array(100).fill(0.001),
      Array(100).fill(0.002),
      Array(100).fill(0.003),
    ];
    const baseline = [0.2, 0.3, 0.5];
    const { weights } = sortinoTiltWeights(liveReturns, {
      baseline,
      tiltStrength: 0,
    });
    for (let i = 0; i < weights.length; i++) {
      expect(weights[i]).toBeCloseTo(baseline[i], 12);
    }
  });

  it("weights sum to 1 within 1e-10 tolerance", () => {
    const liveReturns = [
      Array(100)
        .fill(0)
        .map((_, i) => (i % 7 === 0 ? -0.01 : 0.005)),
      Array(100)
        .fill(0)
        .map((_, i) => (i % 5 === 0 ? -0.005 : 0.003)),
      Array(100)
        .fill(0)
        .map((_, i) => (i % 11 === 0 ? -0.02 : 0.008)),
    ];
    const { weights } = sortinoTiltWeights(liveReturns, {
      baseline: [1 / 3, 1 / 3, 1 / 3],
      tiltStrength: 0.5,
    });
    expectSumToOne(weights);
  });

  it("returns empty result for empty input", () => {
    const result = sortinoTiltWeights([], { baseline: [] });
    expect(result.weights).toEqual([]);
    expect(result.usedAbsoluteFallback).toEqual([]);
    expect(result.excludedByBacktestSign).toEqual([]);
  });
});

describe("Test 1 — Sharpe-vs-Sortino non-redundancy (sortino side)", () => {
  // Plan v3.2 fixture — direction flip vs sharpe on the same data.
  // A: 190 × +0.001, 10 × −0.005 (mild tail risk, downside-concentrated vol)
  // B: 100 × +0.0027, 100 × −0.0013 (balanced upside/downside, same mean)
  // Reference: sortino(A) ≈ 9.94, sortino(B) ≈ 12.09 → Sortino ranks B first.
  // Sharpe ranks A first (verified in sharpeTilt.test.ts) — true non-redundancy.
  const A = Array(190).fill(0.001).concat(Array(10).fill(-0.005));
  const B = Array(100).fill(0.0027).concat(Array(100).fill(-0.0013));

  it("ranks B > A (B's vol is mostly upside, which Sortino ignores)", () => {
    // Sanity: confirm fixtures produce the documented Sortino values.
    expect(sortino(A, { periodsPerYear: 252 })).toBeCloseTo(9.94, 1);
    expect(sortino(B, { periodsPerYear: 252 })).toBeCloseTo(12.09, 1);

    const { weights } = sortinoTiltWeights([A, B], {
      baseline: [0.5, 0.5],
      tiltStrength: 0.8,
      temperature: 1.0,
      mode: "live",
    });
    expectSumToOne(weights);
    expect(weights[1]).toBeGreaterThan(weights[0] + 0.05);
  });
});

describe("Test 2 — tiltMode orthogonality (sortino)", () => {
  // We construct fixtures so that:
  //   A live sortino > A backtest sortino   (delta > 0)
  //   B live sortino > A live sortino       (live ranking: B > A)
  //   B live sortino < B backtest sortino   (delta < 0)
  // Therefore:
  //   - "live" mode → B wins
  //   - "delta" mode → A wins (positive delta vs B's negative delta)
  //
  // Build via a uniform positive base + a smaller mix of negatives so sortino
  // is well-defined and finite. Tune until rough sortino targets are met.

  // A live: ~252 returns, modest sortino ~0.6 region.
  const A_live = Array(252)
    .fill(0)
    .map((_, i) => (i % 9 === 0 ? -0.012 : 0.0035));

  // A backtest: lower sortino (more frequent and slightly larger downside).
  const A_back = Array(252)
    .fill(0)
    .map((_, i) => (i % 6 === 0 ? -0.012 : 0.0035));

  // B live: higher sortino than A live (rarer and equal-magnitude downside).
  const B_live = Array(252)
    .fill(0)
    .map((_, i) => (i % 14 === 0 ? -0.012 : 0.0035));

  // B backtest: even higher sortino than B live (rarest downside).
  const B_back = Array(252)
    .fill(0)
    .map((_, i) => (i % 25 === 0 ? -0.012 : 0.0035));

  it("fixtures roughly satisfy sortino ordering", () => {
    const sA_live = sortino(A_live, { periodsPerYear: 252 });
    const sA_back = sortino(A_back, { periodsPerYear: 252 });
    const sB_live = sortino(B_live, { periodsPerYear: 252 });
    const sB_back = sortino(B_back, { periodsPerYear: 252 });
    // Live ranking: B > A.
    expect(sB_live).toBeGreaterThan(sA_live);
    // A delta positive (live > backtest).
    expect(sA_live).toBeGreaterThan(sA_back);
    // B delta negative (live < backtest).
    expect(sB_live).toBeLessThan(sB_back);
  });

  it("live mode favors B (higher absolute sortino)", () => {
    const { weights } = sortinoTiltWeights([A_live, B_live], {
      baseline: [0.5, 0.5],
      tiltStrength: 0.8,
      temperature: 1.0,
      mode: "live",
    });
    expectSumToOne(weights);
    expect(weights[1]).toBeGreaterThan(weights[0] + 0.05);
  });

  it("delta mode favors A (positive delta vs B's negative delta)", () => {
    const { weights } = sortinoTiltWeights([A_live, B_live], {
      baseline: [0.5, 0.5],
      tiltStrength: 0.8,
      temperature: 1.0,
      mode: "delta",
      backtestReturns: [A_back, B_back],
    });
    expectSumToOne(weights);
    expect(weights[0]).toBeGreaterThan(weights[1] + 0.05);
  });
});

describe("Test 3 — Absolute-floor guardrail", () => {
  it("strategies with negative live sortino get bounded by (1 - tiltStrength) * baseline", () => {
    // Strategy with negative live sortino: high frequency of large negatives.
    const negative = Array(120)
      .fill(0)
      .map((_, i) => (i % 2 === 0 ? -0.02 : 0.001));
    const positiveA = Array(120)
      .fill(0)
      .map((_, i) => (i % 10 === 0 ? -0.005 : 0.004));
    const positiveB = Array(120)
      .fill(0)
      .map((_, i) => (i % 12 === 0 ? -0.003 : 0.005));

    // Confirm the negative strategy actually has negative sortino.
    expect(sortino(negative, { periodsPerYear: 252 })).toBeLessThan(0);

    const tiltStrength = 0.8;
    const baseline = [1 / 3, 1 / 3, 1 / 3];
    const { weights } = sortinoTiltWeights([negative, positiveA, positiveB], {
      baseline,
      tiltStrength,
    });
    expectSumToOne(weights);

    // Floor guarantee: live<0 → softmax contribution ~0; final weight is
    // (1 - tiltStrength) * baseline[i] up to floating-point drift after
    // renormalization. Allow a small epsilon for the renorm step.
    const expectedMax = (1 - tiltStrength) * (1 / 3) + 1e-2;
    expect(weights[0]).toBeLessThanOrEqual(expectedMax);
  });
});

describe("Test 4 — Minimum-history fallback", () => {
  it("flags strategies below minLiveHistory and forces absolute scoring for them", () => {
    const A = Array(200)
      .fill(0)
      .map((_, i) => (i % 8 === 0 ? -0.005 : 0.003));
    const B = Array(30)
      .fill(0)
      .map((_, i) => (i % 5 === 0 ? -0.005 : 0.003));
    const A_back = Array(252)
      .fill(0)
      .map((_, i) => (i % 6 === 0 ? -0.005 : 0.003));
    const B_back = Array(252)
      .fill(0)
      .map((_, i) => (i % 6 === 0 ? -0.005 : 0.003));

    const { usedAbsoluteFallback } = sortinoTiltWeights([A, B], {
      baseline: [0.5, 0.5],
      tiltStrength: 0.8,
      mode: "delta",
      backtestReturns: [A_back, B_back],
      minLiveHistory: 60,
    });
    expect(usedAbsoluteFallback).toEqual([false, true]);
  });
});

describe("Test 5 — Ratio mode basic", () => {
  it("respects ratio ranking when both backtests are positive and above epsilon", () => {
    // A: live ratio (live sortino / backtest sortino) > 1
    const A_live = Array(200)
      .fill(0)
      .map((_, i) => (i % 14 === 0 ? -0.01 : 0.004));
    const A_back = Array(252)
      .fill(0)
      .map((_, i) => (i % 7 === 0 ? -0.01 : 0.004));

    // B: live ratio < 1
    const B_live = Array(200)
      .fill(0)
      .map((_, i) => (i % 7 === 0 ? -0.01 : 0.004));
    const B_back = Array(252)
      .fill(0)
      .map((_, i) => (i % 14 === 0 ? -0.01 : 0.004));

    const sA_live = sortino(A_live, { periodsPerYear: 252 });
    const sA_back = sortino(A_back, { periodsPerYear: 252 });
    const sB_live = sortino(B_live, { periodsPerYear: 252 });
    const sB_back = sortino(B_back, { periodsPerYear: 252 });
    expect(sA_back).toBeGreaterThan(0.001);
    expect(sB_back).toBeGreaterThan(0.001);
    expect(sA_live / sA_back).toBeGreaterThan(sB_live / sB_back);

    const { weights, excludedByBacktestSign } = sortinoTiltWeights(
      [A_live, B_live],
      {
        baseline: [0.5, 0.5],
        tiltStrength: 0.8,
        mode: "ratio",
        backtestReturns: [A_back, B_back],
      },
    );
    expectSumToOne(weights);
    expect(excludedByBacktestSign).toEqual([false, false]);
    expect(weights[0]).toBeGreaterThan(weights[1] + 0.05);
  });
});

describe("Test 6 — Ratio mode exclusion", () => {
  it("excludes strategies with backtest sortino below epsilon or negative", () => {
    // A: positive backtest sortino, eligible.
    const A_live = Array(200)
      .fill(0)
      .map((_, i) => (i % 10 === 0 ? -0.005 : 0.003));
    const A_back = Array(252)
      .fill(0)
      .map((_, i) => (i % 10 === 0 ? -0.005 : 0.003));

    // B: backtest very near zero (slightly net positive but tiny).
    // Build by mixing nearly-equal positive and negative magnitudes so the
    // resulting sortino is below BACKTEST_SCORE_EPSILON = 0.001.
    const B_live = Array(200)
      .fill(0)
      .map((_, i) => (i % 9 === 0 ? -0.005 : 0.003));
    const B_back = Array(252)
      .fill(0)
      .map((_, i) => {
        // Engineered: near-zero mean with frequent negatives → tiny sortino
        // below BACKTEST_SCORE_EPSILON.
        if (i % 2 === 0) return -0.001;
        return 0.00100002;
      });

    // C: negative backtest sortino.
    const C_live = Array(200)
      .fill(0)
      .map((_, i) => (i % 11 === 0 ? -0.005 : 0.003));
    const C_back = Array(252)
      .fill(0)
      .map((_, i) => (i % 3 === 0 ? -0.02 : 0.001));

    const sB_back = sortino(B_back, { periodsPerYear: 252 });
    const sC_back = sortino(C_back, { periodsPerYear: 252 });
    expect(sB_back).toBeLessThan(0.001);
    expect(sC_back).toBeLessThan(0);

    const { weights, excludedByBacktestSign } = sortinoTiltWeights(
      [A_live, B_live, C_live],
      {
        baseline: [1 / 3, 1 / 3, 1 / 3],
        tiltStrength: 0.8,
        mode: "ratio",
        backtestReturns: [A_back, B_back, C_back],
      },
    );
    expectSumToOne(weights);
    expect(excludedByBacktestSign).toEqual([false, true, true]);

    // B and C only get the (1 - tiltStrength) * baseline share; A gets the
    // bulk of the tilt allocation.
    const floorEach = (1 - 0.8) * (1 / 3);
    expect(weights[1]).toBeLessThan(floorEach + 1e-2);
    expect(weights[2]).toBeLessThan(floorEach + 1e-2);
    expect(weights[0]).toBeGreaterThan(0.5);
  });
});
