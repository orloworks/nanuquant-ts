/**
 * Tests for sharpeTiltWeights.
 *
 * Spec 022 — Wave 1, Task A.
 */
import { describe, it, expect } from "vitest";
import { sharpeTiltWeights } from "../../src/portfolio/sharpeTilt";
import { sharpe } from "../../src/core/performance";

/**
 * Build a deterministic 2-value-alternating series of length n with target
 * mean and population std exactly equal to the requested values
 * (alternating mean+std, mean-std). Sample std (ddof=1) is std*sqrt(n/(n-1)).
 */
function buildSeries(n: number, mean: number, std: number): number[] {
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    out[i] = i % 2 === 0 ? mean + std : mean - std;
  }
  return out;
}

/**
 * Build a series with a target annualized Sharpe given periodsPerYear and a
 * chosen std. Returns the alternating-series approximation.
 */
function buildSeriesForSharpe(
  n: number,
  targetSharpe: number,
  std: number,
  periodsPerYear = 252,
): number[] {
  // sharpe = mean/sampleStd * sqrt(ppy); sampleStd = std * sqrt(n/(n-1))
  // mean = targetSharpe * sampleStd / sqrt(ppy)
  const sampleStd = std * Math.sqrt(n / (n - 1));
  const mean = (targetSharpe * sampleStd) / Math.sqrt(periodsPerYear);
  return buildSeries(n, mean, std);
}

const sumTo1 = (arr: number[]): boolean =>
  Math.abs(arr.reduce((a, b) => a + b, 0) - 1) < 1e-10;

describe("sharpeTiltWeights — invariants", () => {
  it("weights sum to 1", () => {
    const a = buildSeriesForSharpe(252, 0.5, 0.01);
    const b = buildSeriesForSharpe(252, 1.0, 0.01);
    const res = sharpeTiltWeights([a, b], {
      baseline: [0.5, 0.5],
      tiltStrength: 0.5,
    });
    expect(sumTo1(res.weights)).toBe(true);
  });

  it("throws when baseline length mismatches", () => {
    expect(() =>
      sharpeTiltWeights([[0.01], [0.02]], { baseline: [1.0] }),
    ).toThrow();
  });

  it("returns baseline when tiltStrength = 0", () => {
    const a = buildSeriesForSharpe(252, 0.1, 0.01);
    const b = buildSeriesForSharpe(252, 2.0, 0.01);
    const res = sharpeTiltWeights([a, b], {
      baseline: [0.4, 0.6],
      tiltStrength: 0,
    });
    expect(res.weights[0]).toBeCloseTo(0.4, 10);
    expect(res.weights[1]).toBeCloseTo(0.6, 10);
  });
});

describe("sharpeTiltWeights — Test 1: Sharpe non-redundancy vs Sortino (sharpe side)", () => {
  it("ranks A > B (corrected v3.2 fixture: tail-risk A has tighter total spread than balanced B)", () => {
    // Plan v3.2 fixture — direction flip vs sortino on the same data.
    // A: 190 × +0.001, 10 × −0.005 (mild tail risk, downside-concentrated vol)
    // B: 100 × +0.0027, 100 × −0.0013 (balanced upside/downside, same mean as A)
    // Reference: sharpe(A) ≈ 8.48, sharpe(B) ≈ 5.54 → Sharpe ranks A first.
    // Sortino ranks B first (verified in sortinoTilt.test.ts) — true non-redundancy.
    const a: number[] = [];
    for (let i = 0; i < 190; i++) a.push(0.001);
    for (let i = 0; i < 10; i++) a.push(-0.005);
    const b: number[] = [];
    for (let i = 0; i < 100; i++) b.push(0.0027);
    for (let i = 0; i < 100; i++) b.push(-0.0013);

    // Sanity: confirm fixtures produce the documented Sharpe values.
    expect(sharpe(a, { periodsPerYear: 252 })).toBeCloseTo(8.48, 1);
    expect(sharpe(b, { periodsPerYear: 252 })).toBeCloseTo(5.54, 1);

    const res = sharpeTiltWeights([a, b], {
      baseline: [0.5, 0.5],
      tiltStrength: 0.8,
      temperature: 1.0,
      mode: "live",
    });
    expect(res.weights[0]).toBeGreaterThan(res.weights[1] + 0.05);
    expect(sumTo1(res.weights)).toBe(true);
  });
});

describe("sharpeTiltWeights — Test 2: tiltMode orthogonality", () => {
  it("ranks by live in 'live' mode, by delta in 'delta' mode", () => {
    // A: live ≈ 0.6, backtest ≈ 0.4  → delta = +0.2
    // B: live ≈ 1.0, backtest ≈ 1.5  → delta = -0.5
    const aLive = buildSeriesForSharpe(252, 0.6, 0.01);
    const aBack = buildSeriesForSharpe(252, 0.4, 0.01);
    const bLive = buildSeriesForSharpe(252, 1.0, 0.01);
    const bBack = buildSeriesForSharpe(252, 1.5, 0.01);

    // Sanity-check fixtures actually have the Sharpe values we want.
    expect(sharpe(aLive, { periodsPerYear: 252 })).toBeCloseTo(0.6, 1);
    expect(sharpe(aBack, { periodsPerYear: 252 })).toBeCloseTo(0.4, 1);
    expect(sharpe(bLive, { periodsPerYear: 252 })).toBeCloseTo(1.0, 1);
    expect(sharpe(bBack, { periodsPerYear: 252 })).toBeCloseTo(1.5, 1);

    const liveRes = sharpeTiltWeights([aLive, bLive], {
      baseline: [0.5, 0.5],
      tiltStrength: 0.8,
      mode: "live",
    });
    expect(liveRes.weights[1]).toBeGreaterThan(liveRes.weights[0] + 0.05);

    const deltaRes = sharpeTiltWeights([aLive, bLive], {
      baseline: [0.5, 0.5],
      tiltStrength: 0.8,
      mode: "delta",
      backtestReturns: [aBack, bBack],
    });
    expect(deltaRes.weights[0]).toBeGreaterThan(deltaRes.weights[1] + 0.05);
  });
});

describe("sharpeTiltWeights — Test 3: absolute-floor guardrail", () => {
  it("near-zeroes a strategy with negative live Sharpe", () => {
    // Three strategies. C has negative-mean returns → negative Sharpe.
    const a = buildSeriesForSharpe(252, 0.8, 0.01);
    const b = buildSeriesForSharpe(252, 0.6, 0.01);
    const c = buildSeriesForSharpe(252, -0.8, 0.01);

    expect(sharpe(c, { periodsPerYear: 252 })).toBeLessThan(0);

    const baseline = [1 / 3, 1 / 3, 1 / 3];
    const tiltStrength = 0.8;
    const res = sharpeTiltWeights([a, b, c], {
      baseline,
      tiltStrength,
    });

    // Negative-Sharpe strategy gets only the (1 - tiltStrength) * baseline_i
    // share, since its softmax contribution is ~0 (-Infinity score).
    const expectedMax = (1 - tiltStrength) * (1 / 3);
    expect(res.weights[2]).toBeLessThanOrEqual(expectedMax + 1e-9);
    expect(sumTo1(res.weights)).toBe(true);
  });
});

describe("sharpeTiltWeights — Test 4: minimum-history fallback", () => {
  it("flags short-history strategies and uses live-only scoring for them", () => {
    // A: 200 days, B: 30 days (under default 60 threshold).
    const aLive = buildSeriesForSharpe(200, 0.5, 0.01);
    const aBack = buildSeriesForSharpe(200, 0.3, 0.01);
    const bLive = buildSeriesForSharpe(30, 0.5, 0.01);
    const bBack = buildSeriesForSharpe(200, 0.3, 0.01);

    const res = sharpeTiltWeights([aLive, bLive], {
      baseline: [0.5, 0.5],
      tiltStrength: 0.5,
      mode: "delta",
      backtestReturns: [aBack, bBack],
    });
    expect(res.usedAbsoluteFallback).toEqual([false, true]);
    expect(sumTo1(res.weights)).toBe(true);
  });

  it("counts only observed returns as live history", () => {
    // B is padded with missing values to A's length but has 30 observations.
    const aLive = buildSeriesForSharpe(200, 0.5, 0.01);
    const bLive = [
      ...new Array<number>(170).fill(NaN),
      ...buildSeriesForSharpe(30, 0.5, 0.01),
    ];
    const back = buildSeriesForSharpe(200, 0.3, 0.01);

    const res = sharpeTiltWeights([aLive, bLive], {
      baseline: [0.5, 0.5],
      mode: "delta",
      backtestReturns: [back, back],
    });
    expect(res.usedAbsoluteFallback).toEqual([false, true]);
  });
});

describe("sharpeTiltWeights — Test 5: ratio mode basic", () => {
  it("ranks strategies by live/backtest ratio when both backtests are positive", () => {
    // A: live=1.2, backtest=0.6  → ratio 2.0
    // B: live=0.9, backtest=0.6  → ratio 1.5
    const aLive = buildSeriesForSharpe(252, 1.2, 0.01);
    const aBack = buildSeriesForSharpe(252, 0.6, 0.01);
    const bLive = buildSeriesForSharpe(252, 0.9, 0.01);
    const bBack = buildSeriesForSharpe(252, 0.6, 0.01);

    const res = sharpeTiltWeights([aLive, bLive], {
      baseline: [0.5, 0.5],
      tiltStrength: 0.8,
      mode: "ratio",
      backtestReturns: [aBack, bBack],
    });
    expect(res.excludedByBacktestSign).toEqual([false, false]);
    expect(res.weights[0]).toBeGreaterThan(res.weights[1]);
    expect(sumTo1(res.weights)).toBe(true);
  });
});

describe("sharpeTiltWeights — Test 6: ratio mode exclusion", () => {
  it("excludes strategies whose backtest Sharpe is at or below epsilon (incl. negative)", () => {
    // A: live=0.6, backtest=0.4 (eligible)
    // B: live=0.5, backtest=0.0005 (below epsilon → excluded)
    // C: live=0.7, backtest=-0.2 (negative → excluded)
    const aLive = buildSeriesForSharpe(252, 0.6, 0.01);
    const aBack = buildSeriesForSharpe(252, 0.4, 0.01);
    const bLive = buildSeriesForSharpe(252, 0.5, 0.01);
    const bBack = buildSeriesForSharpe(252, 0.0005, 0.01);
    const cLive = buildSeriesForSharpe(252, 0.7, 0.01);
    const cBack = buildSeriesForSharpe(252, -0.2, 0.01);

    const tiltStrength = 0.8;
    const res = sharpeTiltWeights([aLive, bLive, cLive], {
      baseline: [1 / 3, 1 / 3, 1 / 3],
      tiltStrength,
      mode: "ratio",
      backtestReturns: [aBack, bBack, cBack],
    });

    expect(res.excludedByBacktestSign).toEqual([false, true, true]);

    // B and C combined receive at most ~ (1 - tiltStrength) * 2/3 + tolerance,
    // since their softmax contribution is 0.
    const bcCombined = res.weights[1] + res.weights[2];
    const upperBound = (1 - tiltStrength) * (2 / 3) + 0.05;
    expect(bcCombined).toBeLessThanOrEqual(upperBound);
    expect(sumTo1(res.weights)).toBe(true);
  });
});
