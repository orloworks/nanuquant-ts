import { describe, it, expect } from "vitest";
import {
  cashOverlayBacktest,
  runMultiProfileBacktest,
} from "../../src/portfolio/cashOverlayBacktest";
import { TEST6_RETURNS } from "../fixtures/cashOverlay/test6";

describe("cashOverlayBacktest — Test 6 replay determinism", () => {
  const k = TEST6_RETURNS.length;
  const days = TEST6_RETURNS[0].length;
  const eqWeights = new Array<number>(k).fill(1 / k);
  // Rebalance weekly starting at day 0.
  const tilted: { dayIndex: number; weights: number[] }[] = [];
  for (let d = 0; d < days; d += 5)
    tilted.push({ dayIndex: d, weights: eqWeights });

  const opts = {
    correlationWindow: 60,
    correlationBaselineDays: 200, // shrink baseline so signals can fire within 252d
    sharpeShortDays: 60,
    sharpeLongDays: 200,
    breadthWindow: 20,
    warmupDays: 200,
  };

  it("produces non-vacuous overlay activity over the stress segment", () => {
    const r = cashOverlayBacktest(
      TEST6_RETURNS,
      eqWeights,
      tilted,
      "moderate",
      opts,
    );
    expect(r.entries.length).toBeGreaterThan(0);
    expect(r.triggerCount).toBeGreaterThan(0);
    expect(Number.isFinite(r.dragBps)).toBe(true);
    expect(r.maxDDAvoided).toBeGreaterThanOrEqual(0);
    expect(r.withOverlayEquity.length).toBe(days + 1);
    expect(r.counterfactualEquity.length).toBe(days + 1);
  });

  it("cash earns the risk-free rate while the overlay is active", () => {
    const flat = cashOverlayBacktest(
      TEST6_RETURNS,
      eqWeights,
      tilted,
      "moderate",
      opts,
    );
    const rf = 0.05;
    const paid = cashOverlayBacktest(
      TEST6_RETURNS,
      eqWeights,
      tilted,
      "moderate",
      {
        ...opts,
        riskFreeRate: rf,
      },
    );
    expect(paid.counterfactualEquity).toEqual(flat.counterfactualEquity);
    // Replaying the overlay schedule by hand: each active day adds overlay * daily rf.
    const daily = rf / 252;
    const byDay = new Map<number, number>();
    let active = 0;
    const entries = new Map(flat.entries.map((e) => [e.dayIndex, e.overlay]));
    for (let t = 0; t < TEST6_RETURNS[0].length; t++) {
      if (entries.has(t)) active = entries.get(t)!;
      byDay.set(t, active);
    }
    let eq = 1;
    for (let t = 0; t < TEST6_RETURNS[0].length; t++) {
      const cf =
        flat.counterfactualEquity[t + 1] / flat.counterfactualEquity[t] - 1;
      const o = byDay.get(t)!;
      eq *= 1 + cf * (1 - o) + o * daily;
    }
    const last = paid.withOverlayEquity[paid.withOverlayEquity.length - 1];
    expect(Math.abs(last / eq - 1)).toBeLessThan(1e-9);
    expect(last).toBeGreaterThan(
      flat.withOverlayEquity[flat.withOverlayEquity.length - 1],
    );
  });

  it("rMultiple is Infinity when the overlay cut drawdown without giving up return", () => {
    // A high cash yield makes the overlay add return, so there is no drag.
    const r = cashOverlayBacktest(
      TEST6_RETURNS,
      eqWeights,
      tilted,
      "moderate",
      {
        ...opts,
        riskFreeRate: 5,
      },
    );
    expect(r.triggerCount).toBeGreaterThan(0);
    expect(r.dragBps).toBeLessThan(0);
    expect(r.maxDDAvoided).toBeGreaterThan(0);
    expect(r.rMultiple).toBe(Infinity);
  });

  it("a missing asset return is a gap, not a NaN for the rest of the curve", () => {
    const gap = Math.floor(days * 0.8); // after warm-up, inside the replay
    const gappy = TEST6_RETURNS.map((row) => row.slice());
    gappy[0][gap] = NaN;
    const r = cashOverlayBacktest(gappy, eqWeights, tilted, "moderate", opts);
    expect(r.withOverlayEquity.every(Number.isFinite)).toBe(true);
    expect(r.counterfactualEquity.every(Number.isFinite)).toBe(true);
    expect(r.counterfactualEquity[gap + 1]).toBe(r.counterfactualEquity[gap]);
    expect(Number.isFinite(r.dragBps)).toBe(true);
    expect(Number.isFinite(r.maxDDNoOverlay)).toBe(true);
  });

  it("a null asset return (from JSON) is a gap like NaN, not a 0% return", () => {
    const gap = Math.floor(days * 0.8);
    const withNull = TEST6_RETURNS.map((row) => row.slice());
    (withNull[0] as Array<number | null>)[gap] = null;
    const withNaN = TEST6_RETURNS.map((row) => row.slice());
    withNaN[0][gap] = NaN;
    const a = cashOverlayBacktest(
      withNull,
      eqWeights,
      tilted,
      "moderate",
      opts,
    );
    const b = cashOverlayBacktest(withNaN, eqWeights, tilted, "moderate", opts);
    expect(a.counterfactualEquity[gap + 1]).toBe(a.counterfactualEquity[gap]);
    expect(a.dragBps).toBe(b.dragBps);
  });

  it("re-running with the same fixture produces bit-identical metrics", () => {
    const a = cashOverlayBacktest(
      TEST6_RETURNS,
      eqWeights,
      tilted,
      "moderate",
      opts,
    );
    const b = cashOverlayBacktest(
      TEST6_RETURNS,
      eqWeights,
      tilted,
      "moderate",
      opts,
    );
    expect(b.dragBps).toBe(a.dragBps);
    expect(b.maxDDDelta).toBe(a.maxDDDelta);
    expect(b.maxDDAvoided).toBe(a.maxDDAvoided);
    expect(b.turnoverFromOverlayBps).toBe(a.turnoverFromOverlayBps);
    expect(b.triggerCount).toBe(a.triggerCount);
    expect(b.triggerBreakdown).toEqual(a.triggerBreakdown);
    expect(b.maxDDWithOverlay).toBe(a.maxDDWithOverlay);
    expect(b.maxDDNoOverlay).toBe(a.maxDDNoOverlay);
    expect(b.rMultiple).toBe(a.rMultiple);
    expect(b.timeInCash).toBe(a.timeInCash);
    expect(b.worstTriggerOutcome).toEqual(a.worstTriggerOutcome);
    expect(b.triggerDays).toEqual(a.triggerDays);
    for (let i = 0; i < a.withOverlayEquity.length; i++) {
      expect(b.withOverlayEquity[i]).toBe(a.withOverlayEquity[i]);
      expect(b.counterfactualEquity[i]).toBe(a.counterfactualEquity[i]);
    }
  });

  it("returns empty result for empty return series", () => {
    const r = cashOverlayBacktest([], [], [], "moderate");
    expect(r.entries).toHaveLength(0);
    expect(r.triggerCount).toBe(0);
    expect(r.rMultiple).toBe(0);
    expect(r.timeInCash).toBe(0);
    expect(r.triggerDays).toEqual([]);
  });
});

describe("cashOverlayBacktest — spec 025 extensions", () => {
  // Build a returns matrix that never triggers (all zero returns). Signals
  // remain zero so the overlay never fires.
  const FLAT_DAYS = 300;
  const FLAT_RETURNS: number[][] = [
    new Array<number>(FLAT_DAYS).fill(0),
    new Array<number>(FLAT_DAYS).fill(0),
  ];
  const eqWeights = [0.5, 0.5];
  const tilted: { dayIndex: number; weights: number[] }[] = [];
  for (let d = 0; d < FLAT_DAYS; d += 5)
    tilted.push({ dayIndex: d, weights: eqWeights });

  it("rMultiple === 0 when triggerCount === 0 (not Infinity)", () => {
    const r = cashOverlayBacktest(FLAT_RETURNS, eqWeights, tilted, "moderate", {
      warmupDays: 100,
    });
    expect(r.triggerCount).toBe(0);
    expect(r.rMultiple).toBe(0);
    expect(Number.isFinite(r.rMultiple)).toBe(true);
  });

  it("triggerDays + timeInCash are populated when triggers fire", () => {
    const r = cashOverlayBacktest(
      TEST6_RETURNS,
      new Array<number>(TEST6_RETURNS.length).fill(1 / TEST6_RETURNS.length),
      Array.from({ length: TEST6_RETURNS[0].length / 5 }, (_, i) => ({
        dayIndex: i * 5,
        weights: new Array<number>(TEST6_RETURNS.length).fill(
          1 / TEST6_RETURNS.length,
        ),
      })),
      "moderate",
      {
        correlationWindow: 60,
        correlationBaselineDays: 200,
        sharpeShortDays: 60,
        sharpeLongDays: 200,
        breadthWindow: 20,
        warmupDays: 200,
      },
    );
    expect(r.triggerCount).toBeGreaterThan(0);
    expect(r.triggerDays.length).toBeGreaterThan(0);
    expect(r.timeInCash).toBeGreaterThan(0);
    expect(r.timeInCash).toBeLessThanOrEqual(1);
    // triggerDays are strictly within [0, days)
    for (const d of r.triggerDays) {
      expect(d).toBeGreaterThanOrEqual(0);
      expect(d).toBeLessThan(TEST6_RETURNS[0].length);
    }
  });

  it("maxDDWithOverlay and maxDDNoOverlay are both negative or zero", () => {
    const r = cashOverlayBacktest(
      TEST6_RETURNS,
      new Array<number>(TEST6_RETURNS.length).fill(1 / TEST6_RETURNS.length),
      [
        {
          dayIndex: 0,
          weights: new Array<number>(TEST6_RETURNS.length).fill(
            1 / TEST6_RETURNS.length,
          ),
        },
      ],
      "moderate",
      { warmupDays: 200 },
    );
    expect(r.maxDDNoOverlay).toBeLessThanOrEqual(0);
    expect(r.maxDDWithOverlay).toBeLessThanOrEqual(0);
  });

  it("worstTriggerOutcome dd is <= 0 and days >= 0", () => {
    const r = cashOverlayBacktest(
      TEST6_RETURNS,
      new Array<number>(TEST6_RETURNS.length).fill(1 / TEST6_RETURNS.length),
      Array.from({ length: TEST6_RETURNS[0].length / 5 }, (_, i) => ({
        dayIndex: i * 5,
        weights: new Array<number>(TEST6_RETURNS.length).fill(
          1 / TEST6_RETURNS.length,
        ),
      })),
      "moderate",
      {
        correlationWindow: 60,
        correlationBaselineDays: 200,
        sharpeShortDays: 60,
        sharpeLongDays: 200,
        breadthWindow: 20,
        warmupDays: 200,
      },
    );
    expect(r.worstTriggerOutcome.dd).toBeLessThanOrEqual(0);
    expect(r.worstTriggerOutcome.days).toBeGreaterThanOrEqual(0);
  });

  it("runMultiProfileBacktest returns aligned results for all three profiles", () => {
    const result = runMultiProfileBacktest(
      TEST6_RETURNS,
      new Array<number>(TEST6_RETURNS.length).fill(1 / TEST6_RETURNS.length),
      Array.from({ length: TEST6_RETURNS[0].length / 5 }, (_, i) => ({
        dayIndex: i * 5,
        weights: new Array<number>(TEST6_RETURNS.length).fill(
          1 / TEST6_RETURNS.length,
        ),
      })),
      {
        correlationWindow: 60,
        correlationBaselineDays: 200,
        sharpeShortDays: 60,
        sharpeLongDays: 200,
        breadthWindow: 20,
        warmupDays: 200,
      },
    );
    expect(Object.keys(result).sort()).toEqual([
      "aggressive",
      "conservative",
      "moderate",
    ]);
    const len = result.moderate.withOverlayEquity.length;
    expect(result.conservative.withOverlayEquity.length).toBe(len);
    expect(result.aggressive.withOverlayEquity.length).toBe(len);
    // Same counterfactual across profiles (overlay-independent).
    expect(result.conservative.counterfactualEquity).toEqual(
      result.moderate.counterfactualEquity,
    );
    expect(result.aggressive.counterfactualEquity).toEqual(
      result.moderate.counterfactualEquity,
    );
  });
});
