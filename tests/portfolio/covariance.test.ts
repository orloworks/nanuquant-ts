import { describe, it, expect } from 'vitest';
import { sampleCovMatrix, shrinkCovMatrix, ewmaCovMatrix } from '../../src/portfolio/covariance';
import { matGetDiag } from '../../src/portfolio/matrix';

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
      const mean = 0.01 / 3 * 2; // (0.01 + -0.01 + 0.02) / 3 = 0.02/3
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
