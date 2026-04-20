import { describe, it, expect } from 'vitest';
import { equalWeight, inverseVolatility, riskParity, hrp } from '../../src/portfolio/allocation';
import { sampleCovMatrix } from '../../src/portfolio/covariance';

function sumWeights(w: number[]): number {
  return w.reduce((a, b) => a + b, 0);
}

describe('allocation methods', () => {
  describe('equalWeight', () => {
    it('returns 1/n for all', () => {
      const w = equalWeight(4);
      expect(w).toEqual([0.25, 0.25, 0.25, 0.25]);
      expect(sumWeights(w)).toBeCloseTo(1, 10);
    });
  });

  describe('inverseVolatility', () => {
    it('weights sum to 1', () => {
      const w = inverseVolatility([0.10, 0.20, 0.30]);
      expect(sumWeights(w)).toBeCloseTo(1, 10);
    });

    it('lower vol gets higher weight', () => {
      const w = inverseVolatility([0.10, 0.30]);
      expect(w[0]).toBeGreaterThan(w[1]);
    });

    it('equal vol → equal weight', () => {
      const w = inverseVolatility([0.15, 0.15, 0.15]);
      expect(w[0]).toBeCloseTo(w[1], 10);
      expect(w[1]).toBeCloseTo(w[2], 10);
    });

    it('handles zero vol with fallback', () => {
      const w = inverseVolatility([0, 0]);
      expect(sumWeights(w)).toBeCloseTo(1, 10);
    });
  });

  describe('riskParity', () => {
    it('weights sum to 1', () => {
      const cov = [[0.04, 0.01], [0.01, 0.09]];
      const w = riskParity(cov);
      expect(sumWeights(w)).toBeCloseTo(1, 6);
    });

    it('gives more weight to lower-risk asset', () => {
      const cov = [[0.01, 0.001], [0.001, 0.09]]; // Asset 0 is much less risky
      const w = riskParity(cov);
      expect(w[0]).toBeGreaterThan(w[1]);
    });

    it('equal variance → equal weight', () => {
      const cov = [[0.04, 0.01], [0.01, 0.04]];
      const w = riskParity(cov);
      expect(w[0]).toBeCloseTo(w[1], 4);
    });
  });

  describe('hrp', () => {
    // Generate synthetic return series
    const n = 100;
    const makeSeries = (seed: number) =>
      Array.from({ length: n }, (_, i) => Math.sin(i * seed) * 0.02);

    const series1 = makeSeries(0.1);
    const series2 = makeSeries(0.2);
    const series3 = makeSeries(0.3);

    it('weights sum to 1', () => {
      const w = hrp([series1, series2, series3]);
      expect(sumWeights(w)).toBeCloseTo(1, 6);
    });

    it('all weights are positive', () => {
      const w = hrp([series1, series2, series3]);
      for (const wi of w) {
        expect(wi).toBeGreaterThan(0);
      }
    });

    it('single strategy → weight = 1', () => {
      const w = hrp([series1]);
      expect(w).toEqual([1]);
    });

    it('two strategies → inverse vol weights', () => {
      const w = hrp([series1, series2]);
      expect(sumWeights(w)).toBeCloseTo(1, 6);
      expect(w[0]).toBeGreaterThan(0);
      expect(w[1]).toBeGreaterThan(0);
    });
  });
});
