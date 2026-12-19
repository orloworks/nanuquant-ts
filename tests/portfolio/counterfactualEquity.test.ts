import { describe, it, expect } from "vitest";
import { counterfactualEquity } from "../../src/portfolio/counterfactualEquity";
import { drawdownBrake } from "../../src/core/drawdown";
import {
  TEST4_RETURNS,
  TEST4_OVERLAY,
  TEST4_OVERLAY_START_DAY,
} from "../fixtures/cashOverlay/test4";

describe("counterfactualEquity — 3-period synthetic reconstruction", () => {
  it("reconstructs equity exactly to within 1e-12", () => {
    // 2 algos, 3 days, equal weight. Returns:
    //   day 0: [+0.01, -0.01]   → portfolio 0
    //   day 1: [+0.02, +0.04]   → portfolio +0.03
    //   day 2: [-0.05, -0.01]   → portfolio -0.03
    const returns = [
      [0.01, 0.02, -0.05],
      [-0.01, 0.04, -0.01],
    ];
    const w = [0.5, 0.5];
    const eq = counterfactualEquity(returns, [
      { date: "2024-01-01", weights: w },
    ]);
    expect(eq).toHaveLength(4);
    expect(eq[0]).toBe(1);
    expect(Math.abs(eq[1] - 1.0 * (1 + 0))).toBeLessThan(1e-12);
    expect(Math.abs(eq[2] - 1.0 * 1 * (1 + 0.03))).toBeLessThan(1e-12);
    expect(Math.abs(eq[3] - 1.0 * 1 * 1.03 * (1 - 0.03))).toBeLessThan(1e-12);
  });
});

describe("counterfactualEquity — Test 4 feedback test", () => {
  it("counterfactual triggers drawdownBrake; live (overlay-applied) does not", () => {
    const k = TEST4_RETURNS.length;
    const days = TEST4_RETURNS[0].length;
    const w = new Array<number>(k).fill(1 / k);
    const eqCf = counterfactualEquity(TEST4_RETURNS, [
      { date: "2024-01-01", weights: w },
    ]);
    // Live equity: from day 0 to 29 no overlay; from day 30 onward overlay 0.5
    // applied multiplicatively to the per-step return.
    const eqLive = new Array<number>(days + 1);
    eqLive[0] = 1;
    for (let t = 0; t < days; t++) {
      let r = 0;
      for (let a = 0; a < k; a++) r += w[a] * TEST4_RETURNS[a][t];
      const overlay = t >= TEST4_OVERLAY_START_DAY ? TEST4_OVERLAY : 0;
      eqLive[t + 1] = eqLive[t] * (1 + r * (1 - overlay));
    }

    const cfDD =
      (Math.max(...eqCf) - eqCf[eqCf.length - 1]) / Math.max(...eqCf);
    const liveDD =
      (Math.max(...eqLive) - eqLive[eqLive.length - 1]) / Math.max(...eqLive);
    // cf DD ≈ 11.34% live DD ≈ 5.83% (per fixture math).
    expect(Math.abs(liveDD - 0.06)).toBeLessThan(0.01);
    expect(cfDD).toBeGreaterThan(0.1);

    const cfBrake = drawdownBrake(eqCf, { triggerDD: 0.05, fullDD: 0.25 });
    const liveBrake = drawdownBrake(eqLive, { triggerDD: 0.05, fullDD: 0.25 });
    // Counterfactual brake fires substantially; live brake is much smaller
    // (within the [trigger, fullDD] ramp but well below counterfactual).
    expect(cfBrake.value).toBeGreaterThan(0.25);
    expect(liveBrake.value).toBeLessThan(cfBrake.value / 2);
    expect(liveBrake.value).toBeLessThan(0.15);
  });
});

describe("counterfactualEquity — empty / fallback cases", () => {
  it("returns flat 1s when no weights history given", () => {
    const eq = counterfactualEquity(
      [
        [0.01, 0.02],
        [0.03, -0.01],
      ],
      [],
    );
    expect(eq).toEqual([1, 1, 1]);
  });

  it("with options.dates uses date-based activation", () => {
    const returns = [[0.01, 0.02, 0.03]];
    const dates = ["2024-01-01", "2024-01-02", "2024-01-03"];
    const eq = counterfactualEquity(
      returns,
      [{ date: "2024-01-02", weights: [1] }],
      { dates },
    );
    // Day 0 has no active weights → equity stays at 1.
    expect(eq[0]).toBe(1);
    expect(eq[1]).toBe(1);
    expect(Math.abs(eq[2] - 1 * (1 + 0.02))).toBeLessThan(1e-12);
    expect(Math.abs(eq[3] - 1.02 * (1 + 0.03))).toBeLessThan(1e-12);
  });
});
