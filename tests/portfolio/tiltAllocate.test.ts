import { describe, it, expect } from "vitest";
import { tiltAllocate } from "../../src/portfolio/tiltAllocate";

const baseline3 = [0.2, 0.3, 0.5];

function pureSoftmax(scores: number[], temperature = 1): number[] {
  const maxS = Math.max(...scores);
  const exps = scores.map((s) => Math.exp((s - maxS) / temperature));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total);
}

describe("tiltAllocate", () => {
  it("returns baseline exactly when tiltStrength = 0", () => {
    const scores = [0.1, 0.5, 0.9];
    const { weights } = tiltAllocate(scores, {
      baseline: baseline3,
      tiltStrength: 0,
    });
    for (let i = 0; i < weights.length; i++) {
      expect(weights[i]).toBeCloseTo(baseline3[i], 15);
    }
  });

  it("returns pure softmax when tiltStrength = 1", () => {
    const scores = [0.1, 0.5, 0.9];
    const { weights } = tiltAllocate(scores, {
      baseline: baseline3,
      tiltStrength: 1,
    });
    const expected = pureSoftmax(scores, 1);
    for (let i = 0; i < weights.length; i++) {
      expect(weights[i]).toBeCloseTo(expected[i], 15);
    }
  });

  it("mode='delta' with baseScores=[0,...] equals mode='live'", () => {
    const scores = [0.2, 0.6, 1.1];
    const live = tiltAllocate(scores, {
      baseline: baseline3,
      tiltStrength: 0.7,
      mode: "live",
    }).weights;
    const delta = tiltAllocate(scores, {
      baseline: baseline3,
      tiltStrength: 0.7,
      mode: "delta",
      baseScores: [0, 0, 0],
    }).weights;
    for (let i = 0; i < live.length; i++) {
      expect(delta[i]).toBeCloseTo(live[i], 15);
    }
  });

  it("mode='delta' with non-zero baseScores differs from live in expected direction", () => {
    // A: live 0.6, base 0.4 → delta +0.2 (good)
    // B: live 1.0, base 1.5 → delta -0.5 (bad)
    const scores = [0.6, 1.0];
    const baseline = [0.5, 0.5];
    const live = tiltAllocate(scores, {
      baseline,
      tiltStrength: 0.8,
      mode: "live",
    }).weights;
    const delta = tiltAllocate(scores, {
      baseline,
      tiltStrength: 0.8,
      mode: "delta",
      baseScores: [0.4, 1.5],
    }).weights;
    // Live: B has higher live → B gets more weight than A
    expect(live[1]).toBeGreaterThan(live[0]);
    // Delta: A's delta (+0.2) > B's delta (-0.5) → ranking flips
    expect(delta[0]).toBeGreaterThan(delta[1]);
  });

  it("mode='ratio' with baseScores=[1,...] equals mode='live'", () => {
    const scores = [0.2, 0.6, 1.1];
    const live = tiltAllocate(scores, {
      baseline: baseline3,
      tiltStrength: 0.7,
      mode: "live",
    }).weights;
    const ratio = tiltAllocate(scores, {
      baseline: baseline3,
      tiltStrength: 0.7,
      mode: "ratio",
      baseScores: [1, 1, 1],
    }).weights;
    for (let i = 0; i < live.length; i++) {
      expect(ratio[i]).toBeCloseTo(live[i], 15);
    }
  });

  it("negative-live guardrail: strategy with score<0 receives ~ (1-tiltStrength)*baseline[i]", () => {
    const tiltStrength = 0.8;
    const baseline = [1 / 3, 1 / 3, 1 / 3];
    // Two normal strategies + one with negative score.
    const scores = [0.5, 0.6, -1.5];
    const { weights } = tiltAllocate(scores, {
      baseline,
      tiltStrength,
    });
    // The negative-score strategy's softmax contribution is e^-Inf = 0, so
    // its weight should be (1-tiltStrength)*baseline[i] / total — and total ≈ 1.
    // (Defensive renormalize keeps it close.)
    const expected = (1 - tiltStrength) * baseline[2];
    expect(weights[2]).toBeCloseTo(expected, 6);
  });

  it("perStrategyExcluded zeros out the softmax contribution of the excluded index", () => {
    const tiltStrength = 0.8;
    const baseline = [1 / 3, 1 / 3, 1 / 3];
    const scores = [0.5, 0.7, 0.6];
    const { weights } = tiltAllocate(scores, {
      baseline,
      tiltStrength,
      perStrategyExcluded: [false, true, false],
    });
    const expected = (1 - tiltStrength) * baseline[1];
    expect(weights[1]).toBeCloseTo(expected, 6);
    // The other two should split the tilt mass between them.
    expect(weights[0]).toBeGreaterThan(weights[1]);
    expect(weights[2]).toBeGreaterThan(weights[1]);
  });

  it("throws when baseline length mismatches", () => {
    expect(() =>
      tiltAllocate([0.1, 0.2], {
        baseline: [0.5, 0.3, 0.2],
        tiltStrength: 0.5,
      }),
    ).toThrow();
  });

  it("all -Infinity working scores → uniform softmax fallback (blended with baseline)", () => {
    const tiltStrength = 0.8;
    const baseline = [0.2, 0.3, 0.5];
    // All scores negative → all hit the absolute floor → all -Infinity.
    const scores = [-0.1, -0.5, -1.0];
    const { weights } = tiltAllocate(scores, {
      baseline,
      tiltStrength,
    });
    // Expect blend of (1-tiltStrength)*baseline + tiltStrength*(1/n).
    const n = 3;
    for (let i = 0; i < n; i++) {
      const expected =
        (1 - tiltStrength) * baseline[i] + tiltStrength * (1 / n);
      expect(weights[i]).toBeCloseTo(expected, 12);
    }
  });

  it("perStrategyAbsoluteFallback overrides mode for that index", () => {
    // Strategy 0: live=0.6, base=0.4. Strategy 1: live=1.0, base=1.5.
    // In delta mode, strategy 0 would have working=0.2, strategy 1 working=-0.5.
    // With fallback[0]=true, strategy 0 reverts to live=0.6 (NOT 0.2).
    const scores = [0.6, 1.0];
    const baseline = [0.5, 0.5];
    const out = tiltAllocate(scores, {
      baseline,
      tiltStrength: 0.8,
      mode: "delta",
      baseScores: [0.4, 1.5],
      perStrategyAbsoluteFallback: [true, false],
    }).weights;
    // Compute expected by manual softmax of [0.6, -0.5]
    const expectedSoftmax = pureSoftmax([0.6, -0.5], 1);
    const expected = [
      0.2 * baseline[0] + 0.8 * expectedSoftmax[0],
      0.2 * baseline[1] + 0.8 * expectedSoftmax[1],
    ];
    const total = expected[0] + expected[1];
    expect(out[0]).toBeCloseTo(expected[0] / total, 12);
    expect(out[1]).toBeCloseTo(expected[1] / total, 12);
  });

  it("temperature controls softmax concentration", () => {
    const scores = [0.1, 0.5, 0.9];
    const cold = tiltAllocate(scores, {
      baseline: baseline3,
      tiltStrength: 1,
      temperature: 0.1,
    }).weights;
    const hot = tiltAllocate(scores, {
      baseline: baseline3,
      tiltStrength: 1,
      temperature: 10,
    }).weights;
    // Cold: max-score gets near-1; hot: nearly uniform.
    expect(cold[2]).toBeGreaterThan(hot[2]);
  });

  it("returns empty array for empty input", () => {
    const { weights } = tiltAllocate([], {
      baseline: [],
      tiltStrength: 0.5,
    });
    expect(weights).toEqual([]);
  });

  it("weights sum to 1", () => {
    const scores = [0.1, 0.5, 0.9];
    const { weights } = tiltAllocate(scores, {
      baseline: baseline3,
      tiltStrength: 0.5,
    });
    const sum = weights.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 12);
  });
});
