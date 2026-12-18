/**
 * Tests for utility functions (min, max, histogram) with large arrays.
 *
 * Verifies that iterative min/max replacements avoid stack overflow
 * that Math.min(...arr) / Math.max(...arr) would trigger on large arrays.
 */

import { describe, it, expect } from 'vitest';
import { min, max, quantile } from '../src/core/utils';
import { histogram } from '../src/core/timeseries';

describe('min/max with large arrays', () => {
  const LARGE_SIZE = 100_000;

  it('min handles 100K elements without stack overflow', () => {
    const arr = Array.from({ length: LARGE_SIZE }, (_, i) => i);
    // Shuffle a known minimum into the array
    arr[50_000] = -1;
    expect(min(arr)).toBe(-1);
  });

  it('max handles 100K elements without stack overflow', () => {
    const arr = Array.from({ length: LARGE_SIZE }, (_, i) => i);
    arr[25_000] = LARGE_SIZE + 1;
    expect(max(arr)).toBe(LARGE_SIZE + 1);
  });

  it('min returns NaN for empty array', () => {
    expect(min([])).toBeNaN();
  });

  it('max returns NaN for empty array', () => {
    expect(max([])).toBeNaN();
  });

  it('min returns single element', () => {
    expect(min([42])).toBe(42);
  });

  it('max returns single element', () => {
    expect(max([42])).toBe(42);
  });

  it('min/max handle negative values', () => {
    const arr = [-5, -1, -10, -3];
    expect(min(arr)).toBe(-10);
    expect(max(arr)).toBe(-1);
  });

  it('min returns NaN if any element is NaN (matches Math.min behavior)', () => {
    expect(min([1, NaN, 3])).toBeNaN();
    expect(min([NaN, 1, 3])).toBeNaN();
    expect(min([1, 3, NaN])).toBeNaN();
  });

  it('max returns NaN if any element is NaN (matches Math.max behavior)', () => {
    expect(max([1, NaN, 3])).toBeNaN();
    expect(max([NaN, 1, 3])).toBeNaN();
    expect(max([1, 3, NaN])).toBeNaN();
  });
});

describe('histogram with large arrays (no stack overflow)', () => {
  it('computes histogram for 100K-element array', () => {
    const LARGE_SIZE = 100_000;
    // Generate returns centered around 0 with known range
    const arr = Array.from({ length: LARGE_SIZE }, (_, i) =>
      (i / LARGE_SIZE - 0.5) * 0.1
    );

    const result = histogram(arr, { bins: 20 });
    expect(result).toHaveLength(20);

    // Total counts should equal input length
    const totalCount = result.reduce((sum, bin) => sum + bin.count, 0);
    expect(totalCount).toBe(LARGE_SIZE);
  });
});

describe('quantile (quickselect) matches a full sort', () => {
  // Reference: the previous sort-then-interpolate implementation.
  const sortQuantile = (arr: number[], q: number): number => {
    const s = Float64Array.from(arr).sort();
    const pos = (s.length - 1) * q;
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  };
  let seed = 7;
  const rand = (): number => (seed = (seed * 16807) % 2147483647) / 2147483647;

  it('on random arrays with ties, every size 2..60 and several q', () => {
    for (let n = 2; n <= 60; n++) {
      for (let trial = 0; trial < 20; trial++) {
        // Coarse rounding forces many duplicate values.
        const arr = Array.from({ length: n }, () => Math.round((rand() - 0.5) * 10) / 100 + 0); // + 0 turns -0 into 0
        const copy = arr.slice();
        for (const q of [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]) {
          expect(quantile(arr, q)).toBe(sortQuantile(arr, q));
        }
        expect(arr).toEqual(copy); // input untouched
      }
    }
  });

  it('on sorted, reversed and constant input', () => {
    const asc = Array.from({ length: 1001 }, (_, i) => i / 1000 - 0.5);
    for (const arr of [asc, asc.slice().reverse(), Array(500).fill(0.01)]) {
      for (const q of [0.05, 0.5, 0.95]) expect(quantile(arr, q)).toBe(sortQuantile(arr, q));
    }
  });

  it('keeps sort semantics when NaN is present', () => {
    const arr = [0.03, NaN, -0.02, 0.01, 0.05];
    for (const q of [0, 0.5, 0.8, 1]) expect(Object.is(quantile(arr, q), sortQuantile(arr, q))).toBe(true);
  });
});
