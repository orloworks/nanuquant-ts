import { describe, it, expect } from "vitest";
import { drawdownBrake } from "../../src/core/drawdown";

describe("drawdownBrake", () => {
  it("returns 0 below triggerDD", () => {
    const equity = [1, 1.05, 1.02]; // ~2.86% DD from peak — below 5%
    const res = drawdownBrake(equity);
    expect(res.value).toBe(0);
    expect(res.currentDD).toBeGreaterThan(0);
  });

  it("returns 1 at fullDD or worse", () => {
    const equity = [1, 0.7]; // 30% DD — above fullDD 25%
    const res = drawdownBrake(equity);
    expect(res.value).toBe(1);
  });

  it("monotonic + continuous between trigger and full", () => {
    const e1 = [1, 0.92]; // 8% DD
    const e2 = [1, 0.85]; // 15% DD
    const e3 = [1, 0.78]; // 22% DD
    const v1 = drawdownBrake(e1).value;
    const v2 = drawdownBrake(e2).value;
    const v3 = drawdownBrake(e3).value;
    expect(v1).toBeGreaterThan(0);
    expect(v1).toBeLessThan(v2);
    expect(v2).toBeLessThan(v3);
    expect(v3).toBeLessThan(1);
    // Continuous: 8% DD → (0.08 - 0.05)/0.20 = 0.15.
    expect(v1).toBeCloseTo(0.15, 12);
  });

  it("returns 0 for empty equity series", () => {
    const res = drawdownBrake([]);
    expect(res.value).toBe(0);
    expect(res.currentDD).toBe(0);
  });
});
