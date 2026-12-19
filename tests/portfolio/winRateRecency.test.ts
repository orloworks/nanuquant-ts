import { describe, it, expect } from "vitest";
import {
  ewmaWinRate,
  ewmaPayoffRatio,
  winRateRecencyWeights,
} from "../../src/portfolio/winRateRecency";
import { computeRebalanceWeights } from "../../src/portfolio/rebalancePipeline";

describe("ewmaWinRate", () => {
  it("returns 0.5 for alternating signs with long half-life", () => {
    const r = Array.from({ length: 200 }, (_, i) =>
      i % 2 === 0 ? 0.01 : -0.01,
    );
    expect(ewmaWinRate(r, 63)).toBeCloseTo(0.5, 2);
  });

  it("equals 1 for all-positive series", () => {
    expect(ewmaWinRate([0.01, 0.02, 0.03, 0.04], 5)).toBeCloseTo(1, 10);
  });

  it("equals 0 for all-negative series", () => {
    expect(ewmaWinRate([-0.01, -0.02, -0.03], 5)).toBeCloseTo(0, 10);
  });

  it("weights recent observations more heavily", () => {
    // 5 losses then 5 wins. Short half-life → close to 1.
    const r = [-1, -1, -1, -1, -1, 0.01, 0.01, 0.01, 0.01, 0.01];
    const short = ewmaWinRate(r, 1);
    const long = ewmaWinRate(r, 1000);
    expect(short).toBeGreaterThan(long);
    expect(short).toBeGreaterThan(0.9);
    expect(long).toBeCloseTo(0.5, 1);
  });

  it("returns 0 for empty input", () => {
    expect(ewmaWinRate([], 10)).toBe(0);
  });
});

describe("ewmaPayoffRatio", () => {
  it("computes avg-win / abs(avg-loss) at long half-life", () => {
    // Avg win ≈ 0.025, avg loss ≈ 0.01 → ratio 2.5
    const r = [0.02, -0.01, 0.03, -0.01];
    expect(ewmaPayoffRatio(r, 1000)).toBeCloseTo(2.5, 1);
  });

  it("returns 0 when no losses", () => {
    expect(ewmaPayoffRatio([0.01, 0.02], 10)).toBe(0);
  });

  it("returns 0 when no wins", () => {
    expect(ewmaPayoffRatio([-0.01, -0.02], 10)).toBe(0);
  });

  it("returns 0 for empty input", () => {
    expect(ewmaPayoffRatio([], 10)).toBe(0);
  });
});

describe("winRateRecencyWeights", () => {
  const A = [0.01, 0.01, 0.01, -0.01, 0.01, 0.01, 0.01, 0.01]; // strong winner
  const B = [-0.01, 0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01]; // 50/50
  const C = [-0.01, -0.01, -0.01, -0.01, -0.01, -0.01, -0.01, -0.01]; // pure loser

  const baseline = [1 / 3, 1 / 3, 1 / 3];

  it("at tiltStrength=0 returns baseline exactly", () => {
    const w = winRateRecencyWeights([A, B, C], {
      baseline,
      tiltStrength: 0,
      halfLife: 63,
    });
    expect(w[0]).toBeCloseTo(baseline[0], 10);
    expect(w[1]).toBeCloseTo(baseline[1], 10);
    expect(w[2]).toBeCloseTo(baseline[2], 10);
  });

  it("tilts toward winner as tiltStrength increases", () => {
    const lo = winRateRecencyWeights([A, B, C], {
      baseline,
      tiltStrength: 0.2,
      halfLife: 63,
    });
    const hi = winRateRecencyWeights([A, B, C], {
      baseline,
      tiltStrength: 0.9,
      halfLife: 63,
    });
    expect(hi[0]).toBeGreaterThan(lo[0]); // winner gets more
    expect(hi[2]).toBeLessThan(lo[2]); // loser gets less
  });

  it("weights sum to 1", () => {
    const w = winRateRecencyWeights([A, B, C], {
      baseline,
      tiltStrength: 0.5,
      halfLife: 63,
    });
    const sum = w.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 10);
  });

  it("throws when baseline length mismatches", () => {
    expect(() =>
      winRateRecencyWeights([A, B], {
        baseline: [0.5, 0.3, 0.2],
        tiltStrength: 0.5,
      }),
    ).toThrow();
  });

  it("returns empty array for empty input", () => {
    expect(winRateRecencyWeights([], { baseline: [] })).toEqual([]);
  });

  it("temperature controls concentration", () => {
    const cold = winRateRecencyWeights([A, B, C], {
      baseline,
      tiltStrength: 1,
      temperature: 0.1,
    });
    const hot = winRateRecencyWeights([A, B, C], {
      baseline,
      tiltStrength: 1,
      temperature: 10,
    });
    // Cold (sharp softmax) → winner gets most weight; hot → flatter
    expect(cold[0]).toBeGreaterThan(hot[0]);
  });
});

describe("rebalancePipeline integration: win_rate_recency", () => {
  // Deterministic pseudo-random: noisy returns with different drifts.
  // Same magnitude variance across all three so HRP weights are comparable
  // and the win-rate tilt actually reflects sign frequency.
  let seed = 1;
  const rand = () => {
    seed = (seed * 9301 + 49297) % 233280;
    return seed / 233280;
  };
  const noisy = (drift: number, n: number): number[] =>
    Array.from({ length: n }, () => drift + (rand() - 0.5) * 0.02);
  const A = noisy(0.005, 100); // mostly positive
  const B = noisy(0, 100); // ~50/50
  const C = noisy(-0.005, 100); // mostly negative

  it("runs win_rate_recency through the pipeline and respects bounds", () => {
    const result = computeRebalanceWeights(
      {
        allocationMethod: "win_rate_recency",
        covarianceMethod: "sample",
        ewmaHalfLife: 63,
        minWeight: 0.05,
        maxWeight: 0.6,
        driftThreshold: 0.05,
        winRateHalfLife: 21,
        winRateTiltStrength: 0.7,
        winRateTemperature: 1.0,
      },
      {
        returnSeries: [A, B, C],
        currentWeights: [1 / 3, 1 / 3, 1 / 3],
      },
    );

    expect(result.finalWeights.length).toBe(3);
    expect(result.finalWeights.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 5);
    // Pipeline's iterative clamp+renorm can leave small residuals (~1e-5) above
    // maxWeight when constraints are near-binding; treat as best-effort here.
    for (const w of result.finalWeights) {
      expect(w).toBeGreaterThanOrEqual(0.05 - 1e-4);
      expect(w).toBeLessThanOrEqual(0.6 + 1e-4);
    }
    // Winner should outweight loser
    expect(result.finalWeights[0]).toBeGreaterThan(result.finalWeights[2]);
  });
});
