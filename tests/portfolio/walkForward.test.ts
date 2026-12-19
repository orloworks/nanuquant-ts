import { describe, it, expect } from "vitest";
import {
  runWalkForward,
  type Allocator,
} from "../../src/portfolio/walkForward";

function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function makeNormal(seed: number): () => number {
  const rng = lcg(seed);
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    const mag = Math.sqrt(-2 * Math.log(u));
    const z0 = mag * Math.cos(2 * Math.PI * v);
    const z1 = mag * Math.sin(2 * Math.PI * v);
    spare = z1;
    return z0;
  };
}

function makeAssetReturns(
  T: number,
  mu: number,
  sigma: number,
  seed: number,
): number[] {
  const norm = makeNormal(seed);
  const dailyMu = mu / 252;
  const dailySigma = sigma / Math.sqrt(252);
  const out = new Array<number>(T);
  for (let t = 0; t < T; t++) out[t] = dailyMu + dailySigma * norm();
  return out;
}

function makeBasket(
  T: number,
  mus: number[],
  sigmas: number[],
  seedBase: number,
): number[][] {
  const n = mus.length;
  const out: number[][] = [];
  for (let i = 0; i < n; i++) {
    out.push(makeAssetReturns(T, mus[i], sigmas[i], seedBase + i * 17));
  }
  return out;
}

const equalWeightAllocator: Allocator = ({ legIndices }) => {
  const n = legIndices.length;
  return new Array<number>(n).fill(1 / n);
};

const winnerTakeAllAllocator: Allocator = ({ trainReturns }) => {
  const n = trainReturns.length;
  let bestIdx = 0;
  let bestCum = -Infinity;
  for (let i = 0; i < n; i++) {
    let cum = 1;
    for (const r of trainReturns[i]) cum *= 1 + r;
    if (cum > bestCum) {
      bestCum = cum;
      bestIdx = i;
    }
  }
  const w = new Array<number>(n).fill(0);
  w[bestIdx] = 1;
  return w;
};

describe("runWalkForward", () => {
  it("produces contiguous, non-overlapping test windows when stepDays === testDays", () => {
    const T = 252 * 6;
    const returns = makeBasket(T, [0.08, 0.06, 0.1], [0.15, 0.12, 0.2], 7);
    const result = runWalkForward(returns, equalWeightAllocator, {
      trainDays: 252 * 3,
      testDays: 252,
    });
    expect(result.windows.length).toBeGreaterThanOrEqual(3);
    let totalTestDays = 0;
    for (let i = 0; i < result.windows.length; i++) {
      const w = result.windows[i];
      totalTestDays += w.testEnd - w.testStart;
      if (i + 1 < result.windows.length) {
        expect(result.windows[i + 1].testStart).toBe(w.testEnd);
      }
    }
    expect(result.stitchedReturns.length).toBe(totalTestDays);
    expect(result.stitchedEquity.length).toBe(totalTestDays + 1);
  });

  it("equal-weight allocator yields sharpeDropRatio near 1.0 across many windows (no in-sample fit)", () => {
    const T = 252 * 20;
    const returns = makeBasket(T, [0.08, 0.07, 0.09], [0.16, 0.14, 0.18], 21);
    const result = runWalkForward(returns, equalWeightAllocator, {
      trainDays: 252 * 3,
      testDays: 252,
    });
    expect(result.overfitFlags.sharpeDropRatio).toBeGreaterThan(0.7);
    expect(result.overfitFlags.sharpeDropRatio).toBeLessThan(1.3);
    expect(result.overfitFlags.isOverfitProne).toBe(false);
  });

  it("winner-take-all allocator is flagged overfit-prone on similar-mean noisy basket", () => {
    const T = 252 * 8;
    const returns = makeBasket(
      T,
      [0.07, 0.07, 0.07, 0.07],
      [0.2, 0.2, 0.2, 0.2],
      101,
    );
    const result = runWalkForward(returns, winnerTakeAllAllocator, {
      trainDays: 252 * 2,
      testDays: 126,
      minTrainDays: 252 * 2,
    });
    expect(result.overfitFlags.sharpeDropRatio).toBeLessThan(0.7);
    expect(result.overfitFlags.isOverfitProne).toBe(true);
  });

  it("throws on allocator returning wrong-length weights", () => {
    const T = 252 * 5;
    const returns = makeBasket(T, [0.08, 0.07, 0.09], [0.16, 0.14, 0.18], 13);
    expect(() =>
      runWalkForward(returns, () => [0.5, 0.5], {
        trainDays: 252 * 2,
        testDays: 252,
        minTrainDays: 252 * 2,
      }),
    ).toThrow(/length/);
  });

  it("throws on allocator returning weights summing to 0.5", () => {
    const T = 252 * 5;
    const returns = makeBasket(T, [0.08, 0.07, 0.09], [0.16, 0.14, 0.18], 13);
    expect(() =>
      runWalkForward(returns, () => [0.2, 0.2, 0.1], {
        trainDays: 252 * 2,
        testDays: 252,
        minTrainDays: 252 * 2,
      }),
    ).toThrow(/sum/);
  });

  it("throws on allocator returning negative weights", () => {
    const T = 252 * 5;
    const returns = makeBasket(T, [0.08, 0.07, 0.09], [0.16, 0.14, 0.18], 13);
    expect(() =>
      runWalkForward(returns, () => [1.2, -0.1, -0.1], {
        trainDays: 252 * 2,
        testDays: 252,
        minTrainDays: 252 * 2,
      }),
    ).toThrow(/outside/);
  });

  it("throws when history too short for one window", () => {
    const T = 252 * 2;
    const returns = makeBasket(T, [0.08, 0.07, 0.09], [0.16, 0.14, 0.18], 31);
    expect(() =>
      runWalkForward(returns, equalWeightAllocator, {
        trainDays: 252 * 2,
        testDays: 252,
        minTrainDays: 252 * 2,
      }),
    ).toThrow(/too short/);
  });

  it("produces exactly one window when T === trainDays + testDays", () => {
    const trainDays = 252 * 2;
    const testDays = 252;
    const T = trainDays + testDays;
    const returns = makeBasket(T, [0.08, 0.07, 0.09], [0.16, 0.14, 0.18], 41);
    const result = runWalkForward(returns, equalWeightAllocator, {
      trainDays,
      testDays,
      minTrainDays: trainDays,
    });
    expect(result.windows.length).toBe(1);
    expect(result.stitchedReturns.length).toBe(testDays);
    expect(Number.isFinite(result.oosMetrics.sharpe)).toBe(true);
  });

  it("oosMetrics has all 7 PortfolioMetrics fields, all finite", () => {
    const T = 252 * 6;
    const returns = makeBasket(T, [0.08, 0.06, 0.1], [0.15, 0.12, 0.2], 53);
    const result = runWalkForward(returns, equalWeightAllocator, {
      trainDays: 252 * 3,
      testDays: 252,
    });
    const m = result.oosMetrics;
    for (const key of [
      "annualizedReturn",
      "volatility",
      "maxDrawdown",
      "sharpe",
      "sortino",
      "calmar",
      "ulcerIndex",
    ] as const) {
      expect(Number.isFinite(m[key])).toBe(true);
    }
  });
});
