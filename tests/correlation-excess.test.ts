import { describe, it, expect } from "vitest";
import {
  correlation,
  correlationOrNull,
  correlationExcess,
  correlationExcessSeries,
} from "../src/core/correlation";
import { loadInputs } from "./helpers";
describe("Correlation signals", () => {
  const { returns, benchmark } = loadInputs();
  describe("correlationOrNull", () => {
    it("returns null for zero-variance input (where correlation() fabricates 0)", () => {
      const constant = [0.01, 0.01, 0.01, 0.01];
      expect(correlation(constant, constant)).toBe(0);
      expect(correlationOrNull(constant, constant)).toBeNull();
    });

    it("returns null for n < 2 (where correlation() fabricates 0)", () => {
      expect(correlation([0.05], [0.03])).toBe(0);
      expect(correlationOrNull([0.05], [0.03])).toBeNull();
      expect(correlation([], [])).toBe(0);
      expect(correlationOrNull([], [])).toBeNull();
    });

    it("matches correlation() everywhere else", () => {
      const result = correlationOrNull(returns, benchmark);
      expect(result).not.toBeNull();
      expect(result).toBe(correlation(returns, benchmark));
    });

    it("matches correlation() for perfect correlation", () => {
      const x = [0.01, 0.02, 0.03, 0.04];
      const y = [0.02, 0.04, 0.06, 0.08];
      expect(correlationOrNull(x, y)).toBe(correlation(x, y));
    });
  });

  describe("correlationExcess", () => {
    it("returns value=0 when fewer than baselineDays of pairwise corr history exist", () => {
      const k = 3;
      const days = 100;
      const series: number[][] = Array.from({ length: k }, (_, a) =>
        Array.from({ length: days }, (_, t) => 0.001 + 0.001 * Math.sin(t + a)),
      );
      const res = correlationExcess(series, { window: 60, baselineDays: 252 });
      expect(res.value).toBe(0);
    });

    it("returns value in [0,1]", () => {
      // Rising correlation regime: feed identical series so EWMA rho → 1.
      const days = 400;
      const k = 3;
      const series: number[][] = [];
      for (let a = 0; a < k; a++) {
        series.push(
          Array.from(
            { length: days },
            (_, t) => 0.001 + 0.005 * Math.sin(t / 5),
          ),
        );
      }
      const res = correlationExcess(series, { window: 60, baselineDays: 252 });
      expect(res.value).toBeGreaterThanOrEqual(0);
      expect(res.value).toBeLessThanOrEqual(1);
    });

    it("keeps a pair whose window has a gap, using the days both assets have", () => {
      const days = 120;
      const base = Array.from(
        { length: days },
        (_, t) => 0.01 * Math.sin(t / 3),
      );
      const series = [
        base.map((x, t) => x + 0.002 * Math.cos(t)),
        base.map((x, t) => x + 0.002 * Math.sin(t * 1.7)),
      ];
      const opts = { window: 60, baselineDays: 1 };
      const clean = correlationExcessSeries(series, opts);
      const gappy = series.map((row) => row.slice());
      gappy[0][90] = NaN;
      const withGap = correlationExcessSeries(gappy, opts);
      // Without the fix the pair was dropped and rho fell to 0 for 60 windows.
      for (let t = 91; t < days; t++) {
        expect(withGap[t].rho).toBeGreaterThan(0.9);
        expect(Math.abs(withGap[t].rho - clean[t].rho)).toBeLessThan(0.02);
      }
      // The scalar version agrees with the series version.
      expect(
        correlationExcess(
          gappy.map((r) => r.slice(0, 100)),
          opts,
        ).rho,
      ).toBe(withGap[100].rho);
    });
  });
});
