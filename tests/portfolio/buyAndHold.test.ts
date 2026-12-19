import { describe, expect, it } from "vitest";
import { buyAndHoldReturns } from "../../src/portfolio/holdings";

describe("buyAndHoldReturns", () => {
  it("drifts the weights with each asset's returns", () => {
    // 50/50, asset A +10% then +0%, asset B 0% then +10%
    const out = buyAndHoldReturns(
      [
        [0.1, 0],
        [0, 0.1],
      ],
      [0.5, 0.5],
    );
    expect(out[0]).toBeCloseTo(0.05, 12);
    // A is now 0.55 of 1.05, B is 0.5 of 1.05: B's +10% is worth 0.05/1.05
    expect(out[1]).toBeCloseTo(0.05 / 1.05, 12);
  });

  it("leaves a missing period missing instead of zeroing everything after it", () => {
    const withGap = buyAndHoldReturns(
      [
        [0.01, NaN, 0.02, -0.01],
        [0.0, 0.01, 0.01, 0.02],
      ],
      [0.6, 0.4],
    );
    const without = buyAndHoldReturns(
      [
        [0.01, 0.02, -0.01],
        [0.0, 0.01, 0.02],
      ],
      [0.6, 0.4],
    );
    expect(Number.isNaN(withGap[1])).toBe(true);
    expect(withGap[0]).toBeCloseTo(without[0], 12);
    expect(withGap[2]).toBeCloseTo(without[1], 12);
    expect(withGap[3]).toBeCloseTo(without[2], 12);
  });

  it("ignores a gap in an asset held at zero weight", () => {
    const out = buyAndHoldReturns(
      [
        [0.01, 0.02],
        [NaN, NaN],
      ],
      [1, 0],
    );
    expect(out[0]).toBeCloseTo(0.01, 12);
    expect(out[1]).toBeCloseTo(0.02, 12);
  });
});
