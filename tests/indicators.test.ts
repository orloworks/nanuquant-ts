/**
 * Tests for price indicators against Python nanuquant.indicators fixtures.
 */

import { describe, it, expect } from 'vitest';
import * as ind from '../src/indicators';
import { MetricsError } from '../src/exceptions';
import { loadExpected, assertArrayClose, normalizeExpectedArray, TOLERANCES } from './helpers';

interface IndicatorCase {
  fn: keyof typeof ind;
  series: string;
  period: number | null;
  options: Record<string, unknown>;
  expected: (number | null)[];
}

interface IndicatorsExpected {
  series: Record<string, (number | null)[]>;
  cases: IndicatorCase[];
}

const fixture = loadExpected<IndicatorsExpected>('indicators');

function run(c: IndicatorCase, prices: number[]): number[] {
  const fn = ind[c.fn] as (p: number[], ...args: unknown[]) => number[];
  if (c.fn === 'currentPrice') return fn(prices);
  if (c.fn === 'currentDrawdown') return fn(prices, c.period ?? undefined, c.options);
  return fn(prices, c.period, c.options);
}

describe('indicators match Python', () => {
  it.each(fixture.cases.map((c) => [`${c.fn}(${c.series}, ${c.period}, ${JSON.stringify(c.options)})`, c]))(
    '%s',
    (_label, c) => {
      const prices = normalizeExpectedArray(fixture.series[c.series]);
      const expected = normalizeExpectedArray(c.expected);
      const actual = run(c, prices);
      expect(actual.map(Number.isNaN)).toEqual(expected.map(Number.isNaN));
      // helpers' isClose treats NaN/NaN as unequal, so compare the defined positions only.
      const keep = (_: number, i: number) => !Number.isNaN(expected[i]);
      assertArrayClose(actual.filter(keep), expected.filter(keep), TOLERANCES.TIGHT);
    }
  );
});

describe('indicator validation', () => {
  it('rejects non-positive or fractional periods', () => {
    for (const bad of [0, -3, 2.5]) {
      expect(() => ind.sma([1, 2], bad)).toThrow(MetricsError);
    }
    expect(() => ind.stdDevReturn([1, 2], 1, { periodsPerYear: 0 })).toThrow(MetricsError);
  });

  it('rejects an unknown rsi seed', () => {
    expect(() => ind.rsi([1, 2], 2, { seed: 'bogus' as 'zero' })).toThrow(MetricsError);
  });

  it('returns empty for empty input', () => {
    expect(ind.ema([], 5)).toEqual([]);
    expect(ind.windowMaxDrawdown([], 5)).toEqual([]);
  });
});
