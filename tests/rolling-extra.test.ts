import { describe, it, expect } from "vitest";
import {
  rollingWinRate,
  rollingMaxDrawdown,
  rollingCalmar,
  rollingPayoffRatio,
  rollingExpectancy,
} from "../src/core/rolling";
import { loadInputs } from "./helpers";
import { winRate } from "../src/core/returns";
import { calmar } from "../src/core/performance";
describe("rollingMaxDrawdown", () => {
  it("is all NaN at the input length when input length < period", () => {
    const r = [0.01, -0.02, 0.03];
    expect(rollingMaxDrawdown(r, { rollingPeriod: 5 })).toEqual(
      r.map(() => NaN),
    );
  });

  it("returns array of length === returns.length, first period-1 NaN", () => {
    const r = [0.01, -0.02, 0.03, -0.01, 0.02, 0.01, -0.005];
    const result = rollingMaxDrawdown(r, { rollingPeriod: 5 });
    expect(result.length).toBe(r.length);
    for (let i = 0; i < 4; i++) {
      expect(Number.isNaN(result[i])).toBe(true);
    }
    for (let i = 4; i < r.length; i++) {
      expect(Number.isFinite(result[i])).toBe(true);
    }
  });

  it("all finite values are <= 0", () => {
    const r = [0.01, -0.02, 0.015, -0.01, 0.02, 0.01, -0.03, 0.04, -0.02, 0.01];
    const result = rollingMaxDrawdown(r, { rollingPeriod: 5 });
    for (const v of result) {
      if (Number.isFinite(v)) {
        expect(v).toBeLessThanOrEqual(0);
      }
    }
  });

  it("returns 0 (NOT NaN) for windows with no drawdown", () => {
    // Strictly positive returns → equity curve monotonically increasing → no DD
    const r = [0.01, 0.02, 0.01, 0.015, 0.02, 0.01, 0.005, 0.02, 0.01, 0.015];
    const result = rollingMaxDrawdown(r, { rollingPeriod: 5 });
    for (let i = 4; i < r.length; i++) {
      expect(result[i]).toBe(0);
      expect(Number.isNaN(result[i])).toBe(false);
    }
  });

  it("computes the worst peak-to-trough drawdown for a known series", () => {
    // [0.05, -0.10, 0.03, -0.05, 0.02], period 5
    // Equity: 1.05, 0.945, 0.97335, 0.92468..., 0.94318...
    // Peak = 1.05 at i=0; trough = 0.92468... at i=3
    // DD at trough = 0.92468.../1.05 - 1 ≈ -0.11935
    const r = [0.05, -0.1, 0.03, -0.05, 0.02];
    const result = rollingMaxDrawdown(r, { rollingPeriod: 5 });
    expect(result[4]).toBeLessThan(0);
    // Compute expected manually
    const eq = [1 * 1.05];
    eq.push(eq[0] * 0.9);
    eq.push(eq[1] * 1.03);
    eq.push(eq[2] * 0.95);
    eq.push(eq[3] * 1.02);
    let runMax = 1;
    let minDD = 0;
    for (const e of eq) {
      if (e > runMax) runMax = e;
      const dd = e / runMax - 1;
      if (dd < minDD) minDD = dd;
    }
    expect(result[4]).toBeCloseTo(minDD, 10);
  });
});

describe("rollingCalmar", () => {
  it("is all NaN at the input length when input length < period", () => {
    const r = [0.01, -0.02, 0.03];
    expect(rollingCalmar(r, { rollingPeriod: 5 })).toEqual(r.map(() => NaN));
  });

  it("first period-1 values are NaN, length matches input", () => {
    const r = [0.01, -0.02, 0.03, -0.01, 0.02, 0.01, -0.005, 0.01];
    const result = rollingCalmar(r, { rollingPeriod: 5 });
    expect(result.length).toBe(r.length);
    for (let i = 0; i < 4; i++) {
      expect(Number.isNaN(result[i])).toBe(true);
    }
  });

  it("matches point calmar() at index length-1 over the full series", () => {
    const inputs = loadInputs();
    const returns = inputs.returns;
    const period = returns.length;
    const result = rollingCalmar(returns, {
      rollingPeriod: period,
      periodsPerYear: 252,
      annualize: true,
    });
    const point = calmar(returns, { periodsPerYear: 252 });
    expect(result.length).toBe(returns.length);
    // Cumulative-return / annualization formula uses (1+cumRet)^(annFactor/period) - 1
    // which equals CAGR when periodsPerYear matches the point function. Use TIGHT tolerance.
    expect(result[period - 1]).toBeCloseTo(point, 8);
  });

  it("returns Infinity when no drawdown and positive return", () => {
    const r = [0.01, 0.02, 0.01, 0.015, 0.02, 0.01, 0.005, 0.02, 0.01, 0.015];
    const result = rollingCalmar(r, { rollingPeriod: 5 });
    for (let i = 4; i < r.length; i++) {
      expect(result[i]).toBe(Infinity);
    }
  });

  it("returns 0 when both return and drawdown are 0", () => {
    const r = [0, 0, 0, 0, 0, 0];
    const result = rollingCalmar(r, { rollingPeriod: 5 });
    for (let i = 4; i < r.length; i++) {
      expect(result[i]).toBe(0);
    }
  });
});

describe("rollingPayoffRatio", () => {
  it("is all NaN at the input length when input length < period", () => {
    expect(rollingPayoffRatio([0.01, 0.02], { rollingPeriod: 5 })).toEqual([
      NaN,
      NaN,
    ]);
  });

  it("first period-1 values are NaN, length matches input", () => {
    const r = [0.01, -0.02, 0.03, -0.01, 0.02, 0.01];
    const result = rollingPayoffRatio(r, { rollingPeriod: 5 });
    expect(result.length).toBe(r.length);
    for (let i = 0; i < 4; i++) {
      expect(Number.isNaN(result[i])).toBe(true);
    }
  });

  it("returns 0 for a window with only positive returns", () => {
    const r = [0.01, 0.02, 0.03, 0.04, 0.05];
    const result = rollingPayoffRatio(r, { rollingPeriod: 5 });
    expect(result[4]).toBe(0);
  });

  it("matches avgWin / |avgLoss| for a mixed window", () => {
    // wins: 0.02, 0.04 → avgWin = 0.03
    // losses: -0.01, -0.03 → avgLoss = -0.02 → |avgLoss| = 0.02
    // payoff = 0.03 / 0.02 = 1.5
    const r = [0.02, -0.01, 0.04, -0.03, 0.0];
    const result = rollingPayoffRatio(r, { rollingPeriod: 5 });
    expect(result[4]).toBeCloseTo(1.5, 10);
  });
});

describe("rollingExpectancy", () => {
  it("is all NaN at the input length when input length < period", () => {
    expect(rollingExpectancy([0.01, 0.02], { rollingPeriod: 5 })).toEqual([
      NaN,
      NaN,
    ]);
  });

  it("first period-1 values are NaN, length matches input", () => {
    const r = [0.01, -0.02, 0.03, -0.01, 0.02, 0.01];
    const result = rollingExpectancy(r, { rollingPeriod: 5 });
    expect(result.length).toBe(r.length);
    for (let i = 0; i < 4; i++) {
      expect(Number.isNaN(result[i])).toBe(true);
    }
  });

  it("equals winRate * payoffRatio componentwise", () => {
    // window: [0.02, -0.01, 0.04, -0.03, 0.0]
    // wins: 2 of 4 non-zero → winRate = 0.5 (0.4 counting the flat day)
    // payoff (per rollingPayoffRatio): 1.5
    const r = [0.02, -0.01, 0.04, -0.03, 0.0];
    const result = rollingExpectancy(r, { rollingPeriod: 5 });
    const wr = rollingWinRate(r, { rollingPeriod: 5, excludeZeros: true });
    const pr = rollingPayoffRatio(r, { rollingPeriod: 5 });
    expect(result[4]).toBeCloseTo(wr[4] * pr[4], 10);
    expect(result[4]).toBeCloseTo(0.75, 10);
    const all = rollingExpectancy(r, { rollingPeriod: 5, excludeZeros: false });
    expect(all[4]).toBeCloseTo(0.6, 10);
  });

  it("returns 0 when payoffRatio is 0 (window has only wins)", () => {
    const r = [0.01, 0.02, 0.03, 0.04, 0.05];
    const result = rollingExpectancy(r, { rollingPeriod: 5 });
    expect(result[4]).toBe(0);
  });
});

describe("rollingWinRate", () => {
  it("computes fraction of positive returns in window", () => {
    // 3 wins, 2 losses in window of 5 → 0.6
    const r = [0.01, -0.02, 0.03, -0.01, 0.02];
    const result = rollingWinRate(r, { rollingPeriod: 5 });
    expect(result.length).toBe(5);
    expect(Number.isNaN(result[0])).toBe(true);
    expect(result[4]).toBeCloseTo(0.6, 10);
  });

  it("slides correctly across windows", () => {
    // Window 3 over [+, -, +, +, -]: WRs at idx 2,3,4 = 2/3, 2/3, 2/3
    const r = [0.01, -0.01, 0.01, 0.01, -0.01];
    const result = rollingWinRate(r, { rollingPeriod: 3 });
    expect(result[2]).toBeCloseTo(2 / 3, 10);
    expect(result[3]).toBeCloseTo(2 / 3, 10);
    expect(result[4]).toBeCloseTo(2 / 3, 10);
  });

  it("leaves zero returns out of the denominator, like winRate", () => {
    const r = [0.01, 0, -0.01, 0.01];
    const result = rollingWinRate(r, { rollingPeriod: 4, excludeZeros: true });
    expect(result[3]).toBeCloseTo(2 / 3, 10);
    expect(result[3]).toBeCloseTo(winRate(r), 10);
  });

  it("counts zero returns as non-wins with excludeZeros: false", () => {
    const r = [0.01, 0, -0.01, 0.01];
    const result = rollingWinRate(r, {
      rollingPeriod: 4,
      excludeZeros: false,
    });
    expect(result[3]).toBeCloseTo(0.5, 10);
  });

  it("is all NaN at the input length for insufficient data", () => {
    expect(rollingWinRate([0.01, 0.02], { rollingPeriod: 5 })).toEqual([
      NaN,
      NaN,
    ]);
  });

  it("returns 1.0 for all-positive window", () => {
    const r = [0.01, 0.02, 0.03, 0.04];
    const result = rollingWinRate(r, { rollingPeriod: 4, excludeZeros: true });
    expect(result[3]).toBeCloseTo(1.0, 10);
  });

  it("returns 0.0 for all-negative window", () => {
    const r = [-0.01, -0.02, -0.03, -0.04];
    const result = rollingWinRate(r, { rollingPeriod: 4, excludeZeros: true });
    expect(result[3]).toBeCloseTo(0.0, 10);
  });

  it("uses default rollingPeriod=126", () => {
    // 200 alternating +/-, last window of 126 should be ~0.5
    const r = Array.from({ length: 200 }, (_, i) =>
      i % 2 === 0 ? 0.01 : -0.01,
    );
    const result = rollingWinRate(r);
    expect(result.length).toBe(200);
    expect(result[199]).toBeCloseTo(0.5, 1);
  });
});
