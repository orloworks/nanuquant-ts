import { describe, it, expect } from "vitest";
import { cashAwareHrp as hrp } from "../../src/portfolio/allocation";
import { sampleCovMatrix } from "../../src/portfolio/covariance";
describe("hrp", () => {
  // Generate synthetic return series
  const n = 100;
  const makeSeries = (seed: number) =>
    Array.from({ length: n }, (_, i) => Math.sin(i * seed) * 0.02);

  const series1 = makeSeries(0.1);
  const series2 = makeSeries(0.2);
  const series3 = makeSeries(0.3);

  const variance = (s: number[]) => {
    const m = s.reduce((a, b) => a + b, 0) / s.length;
    return s.reduce((a, r) => a + (r - m) ** 2, 0) / (s.length - 1);
  };

  it("two strategies → inverse variance weights (one bisection of two singletons)", () => {
    const w = hrp([series1, series2]);
    const v1 = variance(series1);
    const v2 = variance(series2);
    expect(w[0]).toBeCloseTo(v2 / (v1 + v2), 12);
    expect(w[1]).toBeCloseTo(v1 / (v1 + v2), 12);
  });

  it("matches López de Prado on two clusters of correlated pairs", () => {
    // A,B move together and C,D move together, so the tree splits {A,B} | {C,D}.
    const base1 = Array.from(
      { length: 300 },
      (_, i) => Math.sin(i * 0.37) * 0.01,
    );
    const base2 = Array.from(
      { length: 300 },
      (_, i) => Math.cos(i * 1.91) * 0.01,
    );
    const noise = (k: number) =>
      Array.from({ length: 300 }, (_, i) => Math.sin(i * k) * 0.001);
    const a = base1.map((x, i) => x + noise(2.3)[i]);
    const b = base1.map((x, i) => 2 * x + noise(3.1)[i]);
    const c = base2.map((x, i) => x + noise(4.7)[i]);
    const d = base2.map((x, i) => 3 * x + noise(5.3)[i]);
    const series = [a, b, c, d];
    const w = hrp(series);

    const cov = sampleCovMatrix(series);
    // getClusterVar: variance at inverse-variance weights
    const clusterVar = (idx: number[]) => {
      const inv = idx.map((i) => 1 / cov[i][i]);
      const tot = inv.reduce((x, y) => x + y, 0);
      const ww = inv.map((x) => x / tot);
      let v = 0;
      for (let p = 0; p < idx.length; p++)
        for (let q = 0; q < idx.length; q++)
          v += ww[p] * ww[q] * cov[idx[p]][idx[q]];
      return v;
    };
    const vAB = clusterVar([0, 1]);
    const vCD = clusterVar([2, 3]);
    const alpha = 1 - vAB / (vAB + vCD);
    const inPair = (i: number, j: number) =>
      cov[j][j] / (cov[i][i] + cov[j][j]);
    expect(w[0]).toBeCloseTo(alpha * inPair(0, 1), 10);
    expect(w[1]).toBeCloseTo(alpha * inPair(1, 0), 10);
    expect(w[2]).toBeCloseTo((1 - alpha) * inPair(2, 3), 10);
    expect(w[3]).toBeCloseTo((1 - alpha) * inPair(3, 2), 10);
  });

  it("treats a flat or near-flat sleeve as cash, outside the risk budget", () => {
    const flat = new Array(series1.length).fill(0.0001);
    const nearFlat = series1.map((x) => 0.0001 + x * 0.002); // well under 1% a year
    const without = hrp([series1, series2, series3]);
    for (const cash of [flat, nearFlat]) {
      const w = hrp([series1, series2, series3, cash]);
      expect(w[3]).toBe(0);
      for (let i = 0; i < 3; i++) expect(w[i]).toBeCloseTo(without[i], 12);
    }
  });

  it("with the cash test off, inverse variance gives a riskless side the split", () => {
    const flat = new Array(series1.length).fill(0.0001);
    expect(hrp([series1, flat], undefined, 252, 0)).toEqual([0, 1]);
  });

  it("one risky sleeve and one cash sleeve: the risky one takes everything", () => {
    const flat = new Array(series1.length).fill(0.0001);
    expect(hrp([flat, series1])).toEqual([0, 1]);
    expect(hrp([series1, flat])).toEqual([1, 0]);
  });

  it("a sleeve exactly at the threshold carries risk (the cutoff is strictly below)", () => {
    const x = 0.001;
    const alt = Array.from({ length: 100 }, (_, i) => (i % 2 === 0 ? x : -x));
    // The same per-period variance HRP reads, so the boundary is exact.
    const variance = sampleCovMatrix([series1, series2, alt])[2][2];
    const annualVol = Math.sqrt(variance * 252);
    const w = hrp([series1, series2, alt], undefined, 252, annualVol);
    expect(w[2]).toBeGreaterThan(0);
    const below = hrp(
      [series1, series2, alt],
      undefined,
      252,
      annualVol * (1 + 1e-9),
    );
    expect(below[2]).toBe(0);
  });

  it("weights cash-only sleeves equally", () => {
    const a = new Array(series1.length).fill(0.0001);
    const b = new Array(series1.length).fill(0.0002);
    expect(hrp([a, b])).toEqual([0.5, 0.5]);
  });
});

describe("hrp with missing returns", () => {
  it("uses the periods every asset has instead of falling back to an even split", () => {
    const s = (k: number) =>
      Array.from({ length: 80 }, (_, i) => Math.sin(i * k) * 0.01 * k);
    const series = [s(0.3), s(0.7), s(1.1)];
    const gappy = series.map((r) => r.slice());
    gappy[1][10] = NaN;
    const clean = series.map((r) => r.filter((_, i) => i !== 10));
    const w = hrp(gappy);
    expect(w.every(Number.isFinite)).toBe(true);
    const expected = hrp(clean);
    for (let i = 0; i < 3; i++) expect(w[i]).toBeCloseTo(expected[i], 12);
  });
});
