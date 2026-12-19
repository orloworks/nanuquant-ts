import { describe, it, expect } from "vitest";
import { breadthCollapse } from "../../src/core/breadth";

describe("breadthCollapse", () => {
  it("returns 0 when half (or more) of algos are positive", () => {
    // 4 algos, last 20 days each have cumulative pos return for 2 of 4 → breadth = 0.5.
    const series: number[][] = [
      new Array(20).fill(0.001),
      new Array(20).fill(0.001),
      new Array(20).fill(-0.001),
      new Array(20).fill(-0.001),
    ];
    const res = breadthCollapse(series, { window: 20 });
    expect(res.breadth).toBeCloseTo(0.5, 12);
    expect(res.value).toBe(0);
  });

  it("returns 1 when all algos are negative", () => {
    const series: number[][] = [
      new Array(20).fill(-0.001),
      new Array(20).fill(-0.001),
      new Array(20).fill(-0.001),
    ];
    const res = breadthCollapse(series, { window: 20 });
    expect(res.breadth).toBe(0);
    expect(res.value).toBe(1);
  });

  it("returns 0.6 with breadth 0.2 (1 of 5 positive)", () => {
    const series: number[][] = [
      new Array(20).fill(0.001),
      new Array(20).fill(-0.001),
      new Array(20).fill(-0.001),
      new Array(20).fill(-0.001),
      new Array(20).fill(-0.001),
    ];
    const res = breadthCollapse(series, { window: 20 });
    expect(res.breadth).toBeCloseTo(0.2, 12);
    expect(res.value).toBeCloseTo(0.6, 12);
  });
  it("leaves an algo with no return in the window out of the breadth", () => {
    const series: number[][] = [
      new Array(20).fill(0.001),
      new Array(20).fill(NaN),
    ];
    const res = breadthCollapse(series, { window: 20 });
    expect(res.breadth).toBe(1);
    expect(res.value).toBe(0);
  });

  it("gives no signal when no algo has a return in the window", () => {
    const res = breadthCollapse([new Array(20).fill(NaN)], { window: 20 });
    expect(res).toEqual({ value: 0, breadth: 0 });
  });
});
