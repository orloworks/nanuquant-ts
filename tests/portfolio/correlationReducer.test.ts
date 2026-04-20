import { describe, it, expect } from 'vitest';
import { computeCorrelationMultipliers } from '../../src/portfolio/correlationReducer';

describe('correlationReducer', () => {
  const n = 100;

  // Helper: generate return series
  const makeSeries = (seed: number) =>
    Array.from({ length: n }, (_, i) => Math.sin(i * seed + seed) * 0.02);

  describe('computeCorrelationMultipliers', () => {
    it('uncorrelated strategies → multipliers near 1', () => {
      // Very different seed → low correlation
      const s1 = makeSeries(0.1);
      const s2 = makeSeries(1.7);
      const s3 = makeSeries(3.3);
      const result = computeCorrelationMultipliers([s1, s2, s3]);
      for (const m of result.corrMultipliers) {
        expect(m).toBeGreaterThan(0.7);
      }
    });

    it('identical strategies → heavy penalty', () => {
      const s1 = makeSeries(0.1);
      const result = computeCorrelationMultipliers([s1, [...s1], [...s1]]);
      for (const m of result.corrMultipliers) {
        expect(m).toBeLessThan(0.7);
      }
    });

    it('multipliers are always >= 0.10 (floor)', () => {
      const s1 = makeSeries(0.1);
      const result = computeCorrelationMultipliers([s1, [...s1]]);
      for (const m of result.corrMultipliers) {
        expect(m).toBeGreaterThanOrEqual(0.10);
      }
    });

    it('returns correct number of pairs', () => {
      const s1 = makeSeries(0.1);
      const s2 = makeSeries(0.5);
      const s3 = makeSeries(1.0);
      const result = computeCorrelationMultipliers([s1, s2, s3]);
      // 3 choose 2 = 3 pairs
      expect(result.pairs.length).toBe(3);
    });

    it('single strategy → no pairs, multiplier = 1', () => {
      const s1 = makeSeries(0.1);
      const result = computeCorrelationMultipliers([s1]);
      expect(result.pairs.length).toBe(0);
      expect(result.corrMultipliers).toEqual([1]);
    });

    it('strict tier is more aggressive', () => {
      const s1 = makeSeries(0.1);
      const s2 = Array.from({ length: n }, (_, i) => s1[i] + Math.sin(i * 2) * 0.005);
      const defaultResult = computeCorrelationMultipliers([s1, s2], 'default');
      const strictResult = computeCorrelationMultipliers([s1, s2], 'strict');
      // Strict should give lower multipliers for same correlation
      expect(strictResult.corrMultipliers[0]).toBeLessThanOrEqual(defaultResult.corrMultipliers[0] + 0.01);
    });
  });
});
