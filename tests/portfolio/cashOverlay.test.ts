import { describe, it, expect } from "vitest";
import {
  cashOverlay,
  CASH_OVERLAY_PROFILES,
} from "../../src/portfolio/cashOverlay";
import { sharpeDecay } from "../../src/core/sharpe";
import { breadthCollapse } from "../../src/core/breadth";
import { correlationExcess } from "../../src/core/correlation";
import { drawdownBrake } from "../../src/core/drawdown";
import { TEST1_RETURNS } from "../fixtures/cashOverlay/test1";
import { TEST2_RETURNS } from "../fixtures/cashOverlay/test2";
import { TEST3_RETURNS } from "../fixtures/cashOverlay/test3";

function bookReturns(series: number[][]): number[] {
  const k = series.length;
  const days = series[0].length;
  const out = new Array<number>(days);
  for (let t = 0; t < days; t++) {
    let s = 0;
    for (let a = 0; a < k; a++) s += series[a][t];
    out[t] = s / k;
  }
  return out;
}

function counterfactualEqualWeight(series: number[][]): number[] {
  const k = series.length;
  const days = series[0].length;
  const eq = new Array<number>(days + 1);
  eq[0] = 1;
  for (let t = 0; t < days; t++) {
    let r = 0;
    for (let a = 0; a < k; a++) r += series[a][t] / k;
    eq[t + 1] = eq[t] * (1 + r);
  }
  return eq;
}

describe("cashOverlay — Test 1: composite fires when all three endogenous signals confirm", () => {
  it("produces correlationExcess > 0.3, sharpeDecay = 1.0, breadthCollapse = 0.6, overlay >= 0.20", () => {
    // Use baselineDays=180 because a 252-day fixture only yields 193 rho-history
    // days (252 - window + 1 with window=60); 252 baselineDays cold-starts.
    const ce = correlationExcess(TEST1_RETURNS, {
      window: 60,
      baselineDays: 180,
    });
    const sd = sharpeDecay(bookReturns(TEST1_RETURNS), {
      shortDays: 60,
      longDays: 252,
    });
    const bc = breadthCollapse(TEST1_RETURNS, { window: 20 });
    expect(ce.value).toBeGreaterThan(0.3);
    expect(sd.value).toBe(1);
    expect(bc.value).toBeCloseTo(0.6, 12);

    const res = cashOverlay(
      {
        correlationExcess: ce.value,
        sharpeDecay: sd.value,
        breadthCollapse: bc.value,
        drawdownBrake: 0,
      },
      { profile: "moderate" },
    );
    expect(res.inefficacy).toBeGreaterThanOrEqual(0.4);
    expect(res.overlay).toBeGreaterThanOrEqual(0.2);
    expect(res.trigger).toBe("endogenous");
  });
});

describe("cashOverlay — Test 2: single-algo failure does not trigger composite", () => {
  it("breadthCollapse=0, correlationExcess≈0, inefficacy≈0", () => {
    const ce = correlationExcess(TEST2_RETURNS, {
      window: 60,
      baselineDays: 180,
    });
    const bc = breadthCollapse(TEST2_RETURNS, { window: 20 });
    expect(bc.value).toBe(0);
    expect(ce.value).toBeLessThan(0.1);

    const sd = sharpeDecay(bookReturns(TEST2_RETURNS), {
      shortDays: 60,
      longDays: 252,
    });
    const res = cashOverlay(
      {
        correlationExcess: ce.value,
        sharpeDecay: sd.value,
        breadthCollapse: bc.value,
        drawdownBrake: 0,
      },
      { profile: "moderate" },
    );
    expect(res.inefficacy).toBe(0);
    expect(res.overlay).toBe(0);
    expect(res.trigger).toBe("none");
  });
});

describe("cashOverlay — Test 3: drawdown brake fires independently", () => {
  it("endogenous near zero, drawdown rail dominates, trigger=drawdown, overlay≈0.26", () => {
    const ce = correlationExcess(TEST3_RETURNS, {
      window: 30,
      baselineDays: 20,
    });
    const bc = breadthCollapse(TEST3_RETURNS, { window: 20 });
    expect(ce.value).toBeLessThan(0.1);

    const sd = sharpeDecay(bookReturns(TEST3_RETURNS), {
      shortDays: 30,
      longDays: 60,
    });
    const eq = counterfactualEqualWeight(TEST3_RETURNS);
    const db = drawdownBrake(eq, { triggerDD: 0.05, fullDD: 0.25 });
    // (0.1134 − 0.05)/0.20 ≈ 0.317
    expect(db.value).toBeGreaterThan(0.25);
    expect(db.value).toBeLessThan(0.45);

    const res = cashOverlay(
      {
        correlationExcess: ce.value,
        sharpeDecay: sd.value,
        breadthCollapse: bc.value,
        drawdownBrake: db.value,
      },
      { profile: "moderate" },
    );
    expect(res.trigger).toBe("drawdown");
    // moderate ddMul = 0.75 → 0.317 * 0.75 ≈ 0.238; spec stated ~0.26 within tolerance
    expect(res.overlay).toBeGreaterThan(0.15);
    expect(res.overlay).toBeLessThan(0.4);
  });
});

describe("cashOverlay — Test 5: profile multipliers monotonic", () => {
  it("conservative >= moderate >= aggressive on the same signals", () => {
    const ce = correlationExcess(TEST1_RETURNS, {
      window: 60,
      baselineDays: 180,
    });
    const sd = sharpeDecay(bookReturns(TEST1_RETURNS), {
      shortDays: 60,
      longDays: 252,
    });
    const bc = breadthCollapse(TEST1_RETURNS, { window: 20 });
    const sigs = {
      correlationExcess: ce.value,
      sharpeDecay: sd.value,
      breadthCollapse: bc.value,
      drawdownBrake: 0,
    };
    const con = cashOverlay(sigs, { profile: "conservative" }).overlay;
    const mod = cashOverlay(sigs, { profile: "moderate" }).overlay;
    const agg = cashOverlay(sigs, { profile: "aggressive" }).overlay;
    expect(con).toBeGreaterThanOrEqual(mod);
    expect(mod).toBeGreaterThanOrEqual(agg);
    expect(con).toBeLessThanOrEqual(0.85);
  });

  it("respects maxCash cap when signals saturate", () => {
    const sigs = {
      correlationExcess: 1,
      sharpeDecay: 1,
      breadthCollapse: 1,
      drawdownBrake: 1,
    };
    for (const profile of ["conservative", "moderate", "aggressive"] as const) {
      const r = cashOverlay(sigs, { profile, maxCash: 0.5 });
      expect(r.overlay).toBeLessThanOrEqual(0.5);
    }
  });
});

describe("cashOverlay — invariants", () => {
  it("returns overlay=0 when any endogenous signal is 0 AND drawdownBrake=0", () => {
    const r = cashOverlay({
      correlationExcess: 0,
      sharpeDecay: 1,
      breadthCollapse: 1,
      drawdownBrake: 0,
    });
    expect(r.overlay).toBe(0);
    expect(r.trigger).toBe("none");
  });

  it("signals object is open-for-extension — adding exogenousConcentration leaves output identical", () => {
    const baseSigs = {
      correlationExcess: 0.5,
      sharpeDecay: 0.7,
      breadthCollapse: 0.6,
      drawdownBrake: 0.2,
    };
    const a = cashOverlay(baseSigs, { profile: "moderate" });
    const b = cashOverlay(
      { ...baseSigs, exogenousConcentration: 0 },
      { profile: "moderate" },
    );
    expect(b.overlay).toBe(a.overlay);
    expect(b.inefficacy).toBe(a.inefficacy);
    expect(b.trigger).toBe(a.trigger);
  });

  it("profile multipliers match the locked table", () => {
    expect(CASH_OVERLAY_PROFILES.moderate).toEqual({
      endogMul: 0.5,
      ddMul: 0.75,
    });
    expect(CASH_OVERLAY_PROFILES.conservative).toEqual({
      endogMul: 0.65,
      ddMul: 0.85,
    });
    expect(CASH_OVERLAY_PROFILES.aggressive).toEqual({
      endogMul: 0.35,
      ddMul: 0.6,
    });
  });
});

describe("breadthCollapse — missing returns", () => {
  it("a missing return is a gap, not a loss that marks the algo as down", () => {
    const up = [0.01, 0.01, 0.01, 0.01];
    const gappy = [0.01, NaN, 0.01, 0.01];
    expect(breadthCollapse([up, gappy], { window: 4 })).toEqual(
      breadthCollapse([up, up], { window: 4 }),
    );
  });
});
