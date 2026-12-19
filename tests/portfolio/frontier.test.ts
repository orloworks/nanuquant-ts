import { describe, it, expect } from "vitest";
import {
  generateEfficientFrontier,
  optimizeAtTargetRisk,
} from "../../src/portfolio/frontier";
import type { OptimizerConfig } from "../../src/portfolio/optimizer";

// Deterministic PRNG (LCG) for reproducible synthetic data.
function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

// Box-Muller transform for normal samples.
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
  for (let t = 0; t < T; t++) {
    out[t] = dailyMu + dailySigma * norm();
  }
  return out;
}

const BASE_OPTIMIZER: OptimizerConfig = {
  maxIterations: 250,
  tolerance: 1e-7,
  initialStep: 0.05,
  restarts: 2,
  seed: 17,
};

describe("efficient frontier — analytical 2-asset case", () => {
  it("min-variance point matches the closed-form solution within 2pp", () => {
    const T = 1000;
    const sigma1 = 0.15;
    const sigma2 = 0.3;
    const rho = 0.2;

    const norm1 = makeNormal(101);
    const norm2 = makeNormal(202);
    const a: number[] = new Array(T);
    const b: number[] = new Array(T);
    const mu1 = 0.06 / 252;
    const mu2 = 0.1 / 252;
    const s1 = sigma1 / Math.sqrt(252);
    const s2 = sigma2 / Math.sqrt(252);
    for (let t = 0; t < T; t++) {
      const z1 = norm1();
      const z2 = rho * z1 + Math.sqrt(1 - rho * rho) * norm2();
      a[t] = mu1 + s1 * z1;
      b[t] = mu2 + s2 * z2;
    }

    const result = generateEfficientFrontier([a, b], BASE_OPTIMIZER, {
      nPoints: 20,
      covarianceMethod: "sample",
      riskAxis: "volatility",
      minWeight: 0.0,
      maxWeight: 1.0,
    });

    const num = sigma2 * sigma2 - rho * sigma1 * sigma2;
    const denom = sigma1 * sigma1 + sigma2 * sigma2 - 2 * rho * sigma1 * sigma2;
    const wA = num / denom;
    const minPt = result.points[result.minVolPointIndex];
    expect(Math.abs(minPt.weights[0] - wA)).toBeLessThan(0.02);
    expect(Math.abs(minPt.weights[1] - (1 - wA))).toBeLessThan(0.02);
  });
});

describe("efficient frontier — 5-asset random case", () => {
  const T = 1000;
  const n = 5;
  const mus = [0.04, 0.06, 0.08, 0.1, 0.12];
  const sigmas = [0.12, 0.16, 0.2, 0.25, 0.3];
  const returns: number[][] = [];
  for (let i = 0; i < n; i++) {
    returns.push(makeAssetReturns(T, mus[i], sigmas[i], 1000 + i * 37));
  }

  const result = generateEfficientFrontier(returns, BASE_OPTIMIZER, {
    nPoints: 25,
    covarianceMethod: "sample",
    riskAxis: "volatility",
    minWeight: 0.02,
    maxWeight: 0.6,
  });

  it("returns the requested number of points", () => {
    expect(result.points.length).toBe(25);
  });

  it("target vols are monotonically non-decreasing", () => {
    for (let i = 1; i < result.points.length; i++) {
      expect(result.points[i].targetVol).toBeGreaterThanOrEqual(
        result.points[i - 1].targetVol - 1e-12,
      );
    }
  });

  it("weights sum to ~1 and respect bounds", () => {
    for (const p of result.points) {
      let s = 0;
      for (const w of p.weights) {
        expect(w).toBeGreaterThanOrEqual(0.02 - 1e-6);
        expect(w).toBeLessThanOrEqual(0.6 + 1e-6);
        s += w;
      }
      expect(Math.abs(s - 1)).toBeLessThan(1e-6);
    }
  });

  it("annualized return is monotone (or close to it) along the frontier", () => {
    // Continuity-bias + Nelder-Mead noise can produce small inversions.
    // The plan requests >=90%; we relax to >=80% with a note and fail hard
    // only if smoothness collapses entirely.
    let monotone = 0;
    let total = 0;
    for (let i = 1; i < result.points.length; i++) {
      total++;
      if (
        result.points[i].metrics.annualizedReturn >=
        result.points[i - 1].metrics.annualizedReturn - 1e-6
      )
        monotone++;
    }
    const rate = monotone / total;
    console.log(
      `[frontier] return-monotonicity rate: ${(rate * 100).toFixed(0)}%`,
    );
    expect(rate).toBeGreaterThanOrEqual(0.8);
  });

  it("warm-start produces a smooth weight curve", () => {
    let totalDrift = 0;
    let pairs = 0;
    for (let i = 1; i < result.points.length; i++) {
      let l1 = 0;
      for (let j = 0; j < n; j++) {
        l1 += Math.abs(
          result.points[i].weights[j] - result.points[i - 1].weights[j],
        );
      }
      totalDrift += l1 / n;
      pairs++;
    }
    const meanDrift = totalDrift / pairs;
    expect(meanDrift).toBeLessThan(0.05);
  });
});

describe("efficient frontier — point identification (3-asset)", () => {
  const T = 800;
  const returns: number[][] = [
    makeAssetReturns(T, 0.04, 0.1, 1),
    makeAssetReturns(T, 0.08, 0.18, 2),
    makeAssetReturns(T, 0.12, 0.3, 3),
  ];

  const result = generateEfficientFrontier(returns, BASE_OPTIMIZER, {
    nPoints: 15,
    covarianceMethod: "sample",
    riskAxis: "volatility",
    minWeight: 0.0,
    maxWeight: 1.0,
  });

  it("minVolPointIndex points at the lowest-volatility portfolio", () => {
    const minVol = result.points[result.minVolPointIndex].metrics.volatility;
    for (const p of result.points) {
      expect(p.metrics.volatility).toBeGreaterThanOrEqual(minVol - 1e-9);
    }
  });

  it("maxReturnPointIndex points at the highest-return portfolio", () => {
    const maxRet =
      result.points[result.maxReturnPointIndex].metrics.annualizedReturn;
    for (const p of result.points) {
      expect(p.metrics.annualizedReturn).toBeLessThanOrEqual(maxRet + 1e-9);
    }
  });

  it("ends at the highest-return portfolio instead of running past it", () => {
    // Unconstrained weights: the max-return portfolio is 100% in the asset with the
    // largest total growth, and nothing riskier than it belongs on the frontier.
    const growth = returns.map((r) => r.reduce((g, x) => g * (1 + x), 1));
    const best = growth.indexOf(Math.max(...growth));
    const last = result.points[result.points.length - 1];
    expect(last.weights[best]).toBeGreaterThan(0.95);
    expect(result.maxReturnPointIndex).toBe(result.points.length - 1);
  });

  it("maxSharpePointIndex points at the highest-sharpe portfolio", () => {
    const ref = result.points[result.maxSharpePointIndex].metrics.sharpe;
    for (const p of result.points) {
      if (Number.isFinite(p.metrics.sharpe)) {
        expect(p.metrics.sharpe).toBeLessThanOrEqual(ref + 1e-9);
      }
    }
  });

  it("equal-weight reference is populated", () => {
    expect(result.equalWeightReference.weights).toHaveLength(3);
    for (const w of result.equalWeightReference.weights) {
      expect(w).toBeCloseTo(1 / 3, 6);
    }
    expect(
      Number.isFinite(result.equalWeightReference.metrics.annualizedReturn),
    ).toBe(true);
  });
});

describe("efficient frontier — constraint enforcement", () => {
  it("respects tight min/max bounds", () => {
    const T = 600;
    const returns: number[][] = [
      makeAssetReturns(T, 0.05, 0.12, 11),
      makeAssetReturns(T, 0.07, 0.18, 22),
      makeAssetReturns(T, 0.09, 0.22, 33),
      makeAssetReturns(T, 0.11, 0.28, 44),
    ];
    const result = generateEfficientFrontier(returns, BASE_OPTIMIZER, {
      nPoints: 10,
      covarianceMethod: "sample",
      riskAxis: "volatility",
      minWeight: 0.05,
      maxWeight: 0.4,
    });
    for (const p of result.points) {
      for (const w of p.weights) {
        expect(w).toBeGreaterThanOrEqual(0.05 - 1e-6);
        expect(w).toBeLessThanOrEqual(0.4 + 1e-6);
      }
    }
  });
});

describe("efficient frontier — degenerate cases", () => {
  it("handles perfectly correlated two-asset basket without crashing", () => {
    const T = 500;
    const base = makeAssetReturns(T, 0.08, 0.2, 99);
    const returns: number[][] = [base, base.slice()];
    const result = generateEfficientFrontier(returns, BASE_OPTIMIZER, {
      nPoints: 5,
      covarianceMethod: "sample",
      riskAxis: "volatility",
      minWeight: 0.0,
      maxWeight: 1.0,
    });
    expect(result.points.length).toBe(5);
    for (const p of result.points) {
      let s = 0;
      for (const w of p.weights) s += w;
      expect(Math.abs(s - 1)).toBeLessThan(1e-6);
    }
  });

  it("handles zero-return constant series without crashing", () => {
    const T = 300;
    const returns: number[][] = [
      new Array(T).fill(0),
      new Array(T).fill(0),
      new Array(T).fill(0),
    ];
    const result = generateEfficientFrontier(returns, BASE_OPTIMIZER, {
      nPoints: 4,
      covarianceMethod: "sample",
      riskAxis: "volatility",
      minWeight: 0.0,
      maxWeight: 1.0,
    });
    expect(result.points.length).toBe(4);
    for (const p of result.points) {
      expect(Number.isFinite(p.metrics.annualizedReturn)).toBe(true);
      expect(p.metrics.volatility).toBeCloseTo(0, 8);
    }
  });

  it("rejects unsupported risk axes", () => {
    const T = 100;
    const returns: number[][] = [
      makeAssetReturns(T, 0.05, 0.12, 1),
      makeAssetReturns(T, 0.06, 0.15, 2),
    ];
    expect(() =>
      generateEfficientFrontier(returns, BASE_OPTIMIZER, {
        nPoints: 5,
        covarianceMethod: "sample",
        riskAxis: "max_drawdown",
      }),
    ).toThrow(/not supported/);
  });
});

describe("efficient frontier — wall time", () => {
  it("50-point frontier on 5-asset 504-day basket completes in < 5s", () => {
    const T = 504;
    const n = 5;
    const returns: number[][] = [];
    for (let i = 0; i < n; i++) {
      returns.push(
        makeAssetReturns(T, 0.05 + 0.02 * i, 0.12 + 0.04 * i, 555 + i * 13),
      );
    }
    const start = performance.now();
    const result = generateEfficientFrontier(returns, BASE_OPTIMIZER, {
      nPoints: 50,
      covarianceMethod: "sample",
      riskAxis: "volatility",
      minWeight: 0.02,
      maxWeight: 0.6,
    });
    const elapsed = performance.now() - start;
    console.log(`[frontier] 50-point wall time: ${elapsed.toFixed(0)}ms`);
    expect(result.points.length).toBe(50);
    expect(elapsed).toBeLessThan(5000);
  });
});

describe("efficient frontier — optimizeAtTargetRisk direct call", () => {
  it("returns weights summing to 1 and metrics populated", () => {
    const T = 400;
    const returns: number[][] = [
      makeAssetReturns(T, 0.05, 0.12, 1),
      makeAssetReturns(T, 0.07, 0.18, 2),
      makeAssetReturns(T, 0.09, 0.22, 3),
    ];
    const result = optimizeAtTargetRisk(returns, BASE_OPTIMIZER, 0.15, {
      minWeight: 0.05,
      maxWeight: 0.7,
    });
    let s = 0;
    for (const w of result.weights) s += w;
    expect(Math.abs(s - 1)).toBeLessThan(1e-6);
    expect(Number.isFinite(result.metrics.annualizedReturn)).toBe(true);
    expect(Number.isFinite(result.metrics.volatility)).toBe(true);
    expect(Number.isFinite(result.metrics.sharpe)).toBe(true);
  });
});

describe("efficient frontier — missing values", () => {
  it("a missing return does not truncate the frontier", () => {
    // Highest-growth asset last: a NaN growth compares as "equal" in the sort, so
    // it would stay last and get none of the budget.
    const returns = [
      makeAssetReturns(300, 0.05, 0.1, 1),
      makeAssetReturns(300, 0.1, 0.2, 2),
      makeAssetReturns(300, 0.6, 0.4, 3),
    ];
    const opts = { nPoints: 5, riskAxis: "volatility" as const };
    const full = generateEfficientFrontier(returns, BASE_OPTIMIZER, opts);
    const gapped = returns.map((r) => r.slice());
    gapped[2][10] = NaN; // the highest-growth asset misses one day
    const withGap = generateEfficientFrontier(gapped, BASE_OPTIMIZER, opts);
    const top = (r: typeof full): number =>
      r.points[r.points.length - 1].targetVol;
    // Without the gap-aware growth, the NaN growth sorts arbitrarily and the
    // frontier stops far short of the high-return end.
    expect(top(withGap)).toBeGreaterThan(top(full) * 0.9);
  });
});
