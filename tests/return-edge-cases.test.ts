import { describe, it, expect } from "vitest";
import {
  currentDrawdownFromReturns,
  drawdownDetails,
  maxDrawdown,
  maxDrawdownDuration,
  toDrawdownSeries,
  mwr,
  geometricMean,
  logReturns,
  simpleReturns,
} from "../src";

describe("drawdown of period returns", () => {
  it("currentDrawdownFromReturns is the last observed drawdown, skipping trailing gaps", () => {
    expect(currentDrawdownFromReturns([])).toBe(0);
    expect(currentDrawdownFromReturns([NaN])).toBe(0);
    expect(currentDrawdownFromReturns([0.1, -0.2])).toBeCloseTo(-0.2, 12);
    expect(currentDrawdownFromReturns([0.1, -0.2, NaN])).toBeCloseTo(-0.2, 12);
  });

  it("a total loss in the first period is a -100% drawdown, not missing", () => {
    expect(toDrawdownSeries([-1, 0.1])).toEqual([-1, -1]);
    expect(currentDrawdownFromReturns([-1, 0.1, -0.1])).toBe(-1);
  });

  it("drawdownDetails agrees with maxDrawdown on a first-period total loss", () => {
    const rets = [-1, 0, 0.1];
    expect(maxDrawdown(rets)).toBe(-1);
    const episodes = drawdownDetails(rets);
    expect(episodes.length).toBe(1);
    expect(episodes[0].depth).toBe(-1);
    expect(episodes[0].recoveryIndex).toBe(-1);
    expect(episodes[0].peakIndex).toBe(-1); // the starting capital
    // Open since the starting capital: all three periods.
    expect(maxDrawdownDuration(rets)).toBe(-1);
    expect(maxDrawdownDuration(rets, { includeOpen: true })).toBe(3);
  });

  it("a loss from the first period falls from the starting capital (peakIndex -1)", () => {
    const [episode] = drawdownDetails([NaN, NaN, -1, 0.1]);
    expect(episode.peakIndex).toBe(-1);
    expect(episode.troughIndex).toBe(2);
    expect(episode.depth).toBe(-1);
    // One observed period from the starting capital to the trough.
    expect(episode.drawdownDuration).toBe(1);
  });

  it("treats wealth at or below zero as ruin: -100% from then on", () => {
    expect(toDrawdownSeries([-1.5, -0.5, 0.2])).toEqual([-1, -1, -1]);
    expect(maxDrawdown([0.1, -1.2, 0.5])).toBe(-1);
    const [episode] = drawdownDetails([-1.5, -0.5, 0.2]);
    expect(episode.depth).toBe(-1);
    expect(episode.recoveryIndex).toBe(-1);
  });

  it("measures drawdown from the starting capital, not the first period (unlike QuantStats)", () => {
    expect(toDrawdownSeries([-0.05, -0.05])).toEqual([
      expect.closeTo(-0.05, 12),
      expect.closeTo(-0.0975, 12),
    ]);
    expect(maxDrawdown([-0.1, 0.05])).toBeCloseTo(-0.1, 12);
    expect(currentDrawdownFromReturns([-0.1, 0.05])).toBeCloseTo(-0.055, 12);
    const [episode] = drawdownDetails([-0.1, 0.05, 0.1]);
    expect(episode.peakIndex).toBe(-1);
    expect(episode.recoveryIndex).toBe(2);
  });

  it("reports indices into the input when returns are missing", () => {
    // Same series as the single-episode case, with gaps before the peak and trough.
    const clean = drawdownDetails([0.1, -0.05, -0.03, 0.04, 0.06]);
    const gapped = drawdownDetails([NaN, 0.1, -0.05, NaN, -0.03, 0.04, 0.06]);
    expect(gapped.length).toBe(1);
    expect(gapped[0].peakIndex).toBe(1);
    expect(gapped[0].troughIndex).toBe(4);
    expect(gapped[0].recoveryIndex).toBe(6);
    expect(gapped[0].depth).toBeCloseTo(clean[0].depth, 12);
    // Durations count observed periods, so the gap inside the episode doesn't add one.
    expect(gapped[0].drawdownDuration).toBe(clean[0].drawdownDuration);
    expect(gapped[0].recoveryDuration).toBe(clean[0].recoveryDuration);
    expect(gapped[0].totalDuration).toBe(clean[0].totalDuration);
    expect(maxDrawdownDuration([NaN, 0.1, -0.05, NaN, -0.03, 0.04, 0.06])).toBe(
      gapped[0].totalDuration,
    );
  });
});

describe("return conversions", () => {
  it("logReturns and simpleReturns keep a missing value in place", () => {
    const log = logReturns([0.01, NaN, 0.02], { preserveMissing: true });
    expect(log).toHaveLength(3);
    expect(Number.isNaN(log[1])).toBe(true);
    expect(log[2]).toBeCloseTo(Math.log(1.02), 12);
    const back = simpleReturns(log, { preserveMissing: true });
    expect(back).toHaveLength(3);
    expect(Number.isNaN(back[1])).toBe(true);
  });

  it("geometricMean does not underflow on a long series", () => {
    expect(geometricMean(new Array(1200).fill(-0.5))).toBeCloseTo(-0.5, 12);
    expect(geometricMean(new Array(1100).fill(1.0))).toBeCloseTo(1.0, 12);
  });
});

describe("annualized money-weighted returns", () => {
  it("is not capped at 1000% for short, strong periods", () => {
    // +20% in 14 days annualizes to about 115x.
    const result = mwr([
      { date: new Date("2023-01-01"), amount: -100 },
      { date: new Date("2023-01-15"), amount: 120 },
    ]);
    const expected = Math.pow(1.2, 365.25 / 14) - 1;
    expect(result).toBeCloseTo(expected, 4);
    expect(result).toBeGreaterThan(10);
  });

  it("converges for large account balances", () => {
    const result = mwr([
      { date: new Date("2023-01-01"), amount: -10_000_000 },
      { date: new Date("2023-06-01"), amount: -2_500_000 },
      { date: new Date("2024-01-01"), amount: 13_600_000 },
    ]);
    expect(Number.isFinite(result)).toBe(true);
    expect(result).toBeGreaterThan(0.08);
    expect(result).toBeLessThan(0.12);
  });

  // =========================================================================
  // Extreme rates
  // =========================================================================

  it("converges for high-return scenario", () => {
    // 100 → 900 in 1 year = 800% return
    const result = mwr([
      { date: new Date("2023-01-01"), amount: -100 },
      { date: new Date("2024-01-01"), amount: 900 },
    ]);
    expect(result).toBeCloseTo(Math.pow(9, 365.25 / 365) - 1, 6);
  });

  it("solves a short loss that annualizes to within 1e-9 of -100%", () => {
    // -20% over 3 days: 0.8^(365.25/3) - 1 ≈ -1 + 1.6e-12
    const result = mwr([
      { date: new Date("2024-01-02"), amount: -100 },
      { date: new Date("2024-01-05"), amount: 80 },
    ]);
    const expected = Math.pow(0.8, 365.25 / 3) - 1;
    expect(1 + result).toBeGreaterThan(0);
    expect((1 + result) / (1 + expected)).toBeCloseTo(1, 2);
  });

  it("is -1 when the rate is closer to -100% than a double can represent", () => {
    // -10% in one day annualizes to 0.9^365.25 - 1 ≈ -1 + 2e-17
    const result = mwr([
      { date: new Date("2024-01-02"), amount: -100 },
      { date: new Date("2024-01-03"), amount: 90 },
    ]);
    expect(result).toBe(-1);
  });
});
