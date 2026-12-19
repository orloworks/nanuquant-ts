import { describe, it, expect } from "vitest";
import { sharpeDecay } from "../../src/core/sharpe";

describe("sharpeDecay", () => {
  it("returns value 0 when sharpeLong <= 0", () => {
    const ret = new Array<number>(252).fill(-0.001);
    const res = sharpeDecay(ret);
    expect(res.value).toBe(0);
  });

  it("returns value 0 when shorter than longDays of history", () => {
    const ret = new Array<number>(100).fill(0.001);
    const res = sharpeDecay(ret);
    expect(res.value).toBe(0);
  });

  it("upper-clips to 1 when sharpeShort is strongly negative vs positive long", () => {
    const ret = new Array<number>(252);
    for (let t = 0; t < 252; t++) ret[t] = t < 192 ? 0.002 : -0.005;
    const res = sharpeDecay(ret);
    expect(res.value).toBeGreaterThan(0);
    expect(res.value).toBeLessThanOrEqual(1);
    // For this fixture short Sharpe is strongly negative, long Sharpe positive,
    // so 1 - sShort/sLong > 1 → clipped to 1.
    expect(res.value).toBe(1);
  });

  it("returns value in [0,1] for healthy series", () => {
    const ret = new Array<number>(252);
    for (let t = 0; t < 252; t++) ret[t] = 0.0005 + 0.0001 * Math.sin(t);
    const res = sharpeDecay(ret);
    expect(res.value).toBeGreaterThanOrEqual(0);
    expect(res.value).toBeLessThanOrEqual(1);
  });
});
