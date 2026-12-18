/**
 * Normal CDF/PPF against scipy.stats.norm (tests/fixtures/expected/normal.json).
 */

import { describe, it, expect } from 'vitest';
import { normCdf, normPpfAccurate } from '../src/stats/normal';
import { loadExpected } from './helpers';

const expected = loadExpected<{ cdfX: number[]; cdf: number[]; ppfP: number[]; ppf: number[] }>('normal');

describe('normCdf vs scipy.stats.norm.cdf', () => {
  it('is within 1e-14 absolute on a 2001-point grid over [-10, 10]', () => {
    expect(expected.cdfX.length).toBe(2001);
    let maxErr = 0;
    expected.cdfX.forEach((x, i) => {
      maxErr = Math.max(maxErr, Math.abs(normCdf(x) - expected.cdf[i]));
    });
    expect(maxErr).toBeLessThanOrEqual(1e-14);
  });

  it('keeps relative precision in the lower tail', () => {
    expected.cdfX.forEach((x, i) => {
      if (x < -1) expect(Math.abs(normCdf(x) / expected.cdf[i] - 1)).toBeLessThan(1e-13);
    });
  });

  it('saturates beyond the double range', () => {
    expect(normCdf(-40)).toBe(0);
    expect(normCdf(40)).toBe(1);
    expect(normCdf(0)).toBe(0.5);
  });
});

describe('normPpfAccurate vs scipy.stats.norm.ppf', () => {
  it('matches scipy from 1e-300 to 1 - 1e-15', () => {
    expected.ppfP.forEach((p, i) => {
      const z = normPpfAccurate(p);
      expect(Math.abs(z - expected.ppf[i])).toBeLessThanOrEqual(1e-13 * Math.max(1, Math.abs(expected.ppf[i])));
    });
  });

  it('round-trips through normCdf', () => {
    for (const p of expected.ppfP) {
      expect(Math.abs(normCdf(normPpfAccurate(p)) / p - 1)).toBeLessThan(1e-13);
    }
  });
});
