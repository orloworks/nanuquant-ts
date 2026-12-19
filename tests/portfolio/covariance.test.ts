import { isClose, loadExpected, TOLERANCES } from "../helpers";
import { describe, it, expect } from 'vitest';
import { sampleCovMatrix, shrinkCovMatrix, ewmaCovMatrix } from '../../src/portfolio/covariance';

describe('covariance estimation', () => {
  // Two uncorrelated series
  const series1 = [0.01, -0.02, 0.015, -0.01, 0.02, 0.005, -0.015, 0.01, -0.005, 0.012];
  const series2 = [-0.005, 0.01, -0.008, 0.015, -0.01, 0.02, 0.003, -0.012, 0.008, -0.002];

  describe('sampleCovMatrix', () => {
    it('produces symmetric matrix', () => {
      const cov = sampleCovMatrix([series1, series2]);
      expect(cov[0][1]).toBeCloseTo(cov[1][0], 10);
    });

    it('diagonal entries are variances (positive)', () => {
      const cov = sampleCovMatrix([series1, series2]);
      expect(cov[0][0]).toBeGreaterThan(0);
      expect(cov[1][1]).toBeGreaterThan(0);
    });

    it('matches manual variance for 1 asset', () => {
      const data = [0.01, -0.01, 0.02];
      const cov = sampleCovMatrix([data]);
      // Sample variance with ddof=1
      const m = data.reduce((a, b) => a + b, 0) / data.length;
      const expected = data.reduce((a, r) => a + (r - m) ** 2, 0) / (data.length - 1);
      expect(cov[0][0]).toBeCloseTo(expected, 10);
    });
  });

  describe('shrinkCovMatrix', () => {
    it('returns shrinkage intensity in [0, 1]', () => {
      const result = shrinkCovMatrix([series1, series2]);
      expect(result.shrinkageIntensity).toBeGreaterThanOrEqual(0);
      expect(result.shrinkageIntensity).toBeLessThanOrEqual(1);
    });

    it('correlation matrix has 1s on diagonal', () => {
      const result = shrinkCovMatrix([series1, series2]);
      expect(result.correlationMatrix[0][0]).toBeCloseTo(1, 6);
      expect(result.correlationMatrix[1][1]).toBeCloseTo(1, 6);
    });

    it('returns annualized volatilities', () => {
      const result = shrinkCovMatrix([series1, series2]);
      expect(result.volatilities.length).toBe(2);
      expect(result.volatilities[0]).toBeGreaterThan(0);
      expect(result.volatilities[1]).toBeGreaterThan(0);
    });

    it('constant_correlation target works', () => {
      const result = shrinkCovMatrix([series1, series2], 'constant_correlation');
      expect(result.shrinkageIntensity).toBeGreaterThanOrEqual(0);
      expect(result.matrix.length).toBe(2);
    });

    it('shrinkage makes matrix more stable', () => {
      // With very few observations, shrinkage should be higher
      const shortSeries1 = series1.slice(0, 4);
      const shortSeries2 = series2.slice(0, 4);
      const result = shrinkCovMatrix([shortSeries1, shortSeries2]);
      expect(result.shrinkageIntensity).toBeGreaterThan(0);
    });
  });

  describe('ewmaCovMatrix', () => {
    it('produces valid covariance matrix', () => {
      const result = ewmaCovMatrix([series1, series2], 5);
      expect(result.matrix.length).toBe(2);
      expect(result.matrix[0][0]).toBeGreaterThan(0);
      expect(result.matrix[0][1]).toBeCloseTo(result.matrix[1][0], 10);
    });

    it('returns annualized volatilities', () => {
      const result = ewmaCovMatrix([series1, series2], 5);
      expect(result.volatilities.length).toBe(2);
      expect(result.volatilities[0]).toBeGreaterThan(0);
    });
  });
});


interface LedoitWolfCase {
  series: number[][];
  shrinkage: number;
  matrix: number[][];
}
describe("Ledoit-Wolf reference", () => {
    it.each(["long", "short"])(
      "constant_correlation matches Ledoit & Wolf covCor.m (%s sample)",
      (name) => {
        const ref =
          loadExpected<Record<string, LedoitWolfCase>>("ledoit_wolf")[name];
        const result = shrinkCovMatrix(ref.series, "constant_correlation", 252, 0);
        const sample = shrinkCovMatrix(ref.series, "constant_correlation");
        const t = ref.series[0].length;
        expect(
          isClose(result.shrinkageIntensity, ref.shrinkage, TOLERANCES.TIGHT),
          `${result.shrinkageIntensity} vs ${ref.shrinkage}`,
        ).toBe(true);
        for (let i = 0; i < ref.matrix.length; i++) {
          for (let j = 0; j < ref.matrix.length; j++) {
            expect(
              isClose(sample.matrix[i][j], ref.matrix[i][j] * t / (t - 1), TOLERANCES.TIGHT),
            ).toBe(true);
            expect(
              isClose(result.matrix[i][j], ref.matrix[i][j], TOLERANCES.TIGHT),
            ).toBe(true);
          }
        }
      },
    );

});
describe("covariance with missing returns", () => {
  const a = [0.01, -0.02, 0.015, -0.01, 0.02, 0.005, -0.015, 0.01];
  const b = [-0.005, 0.01, -0.008, 0.015, -0.01, 0.02, 0.003, -0.012];
  const gapA = a.slice();
  gapA[3] = NaN;
  const dropped = (x: number[]) => x.filter((_, i) => i !== 3);

  it("rejects series of different lengths instead of truncating them", () => {
    expect(() => sampleCovMatrix([a, b.slice(1)])).toThrow();
    expect(() => shrinkCovMatrix([a, b.slice(1)])).toThrow();
    expect(() => ewmaCovMatrix([a, b.slice(1)])).toThrow();
  });

  it("every estimator drops a period missing in any asset, never zero-fills it", () => {
    expect(sampleCovMatrix([gapA, b])).toEqual(
      sampleCovMatrix([dropped(a), dropped(b)]),
    );
    expect(shrinkCovMatrix([gapA, b]).matrix).toEqual(
      shrinkCovMatrix([dropped(a), dropped(b)]).matrix,
    );
    expect(ewmaCovMatrix([gapA, b], 5).matrix).toEqual(
      ewmaCovMatrix([dropped(a), dropped(b)], 5).matrix,
    );
  });
});
