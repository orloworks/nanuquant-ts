/**
 * drawdownStats, periodStats, trailingReturns, quarterlyReturns and weeklyReturns:
 * against Python nanuquant (tests/fixtures/expected/parity.json, generate_period_parity
 * in generate-fixtures.py) and on hand-worked edge cases.
 */

import { describe, it, expect } from 'vitest';
import {
  drawdownStats,
  periodStats,
  trailingReturns,
  quarterlyReturns,
  weeklyReturns,
  maxDrawdown,
} from '../src';
import { assertClose, loadExpected, loadInputs, TOLERANCES } from './helpers';

type Values = Record<string, number | null>;
type Rows = [number, number, number][];
const e = loadExpected<Record<string, Values> & Record<'quarterlyReturns' | 'weeklyReturns', Rows>>(
  'parity'
);
const inputs = loadInputs();
const returns = inputs.returns;
const dates = inputs.dates.map((d) => new Date(d));
const short = returns.slice(0, 152); // 2020-01-01 to 2020-05-31
const shortDates = dates.slice(0, 152);
const T = TOLERANCES.TIGHT;
const camel = (key: string): string => key.replace(/_([a-z0-9])/g, (_, c: string) => c.toUpperCase());
const utc = (s: string): Date => new Date(`${s}T00:00:00Z`);

function expectMatches(got: object, want: Values, label: string): void {
  const values = got as Record<string, number>;
  expect(Object.keys(values).sort()).toEqual(Object.keys(want).map(camel).sort());
  for (const [key, w] of Object.entries(want)) {
    const g = values[camel(key)];
    if (w === null) expect(g, `${label}.${key}`).toBeNaN();
    else assertClose(g, w, T, `${label}.${key}`);
  }
}

function expectTable(got: Map<string, number>, want: Rows, key: (y: number, p: number) => string): void {
  expect([...got.keys()]).toEqual(want.map(([y, p]) => key(y, p)));
  want.forEach(([y, p, r]) => assertClose(got.get(key(y, p))!, r, T, key(y, p)));
}

describe('match Python at TIGHT', () => {
  it('drawdownStats', () => {
    // parity.json predates timeUnderwater/avgUnderwater; tearsheet.test.ts checks those.
    const older = (s: object): object =>
      Object.fromEntries(Object.entries(s).filter(([k]) => k !== 'timeUnderwater' && k !== 'avgUnderwater'));
    expectMatches(older(drawdownStats(returns)), e.drawdownStats, 'drawdownStats');
    expectMatches(older(drawdownStats(short)), e.drawdownStatsShort, 'drawdownStatsShort');
  });

  it('periodStats', () => {
    expectMatches(periodStats(returns, dates), e.periodStats, 'periodStats');
    expectMatches(periodStats(short, shortDates), e.periodStatsShort, 'periodStatsShort');
  });

  it('trailingReturns, with a short history and asOf', () => {
    expectMatches(trailingReturns(returns, dates), e.trailingReturns, 'trailingReturns');
    expectMatches(trailingReturns(short, shortDates), e.trailingReturnsShort, 'trailingReturnsShort');
    expectMatches(
      trailingReturns(returns, dates, { asOf: utc('2021-06-15') }),
      e.trailingReturnsAsOf,
      'trailingReturnsAsOf'
    );
  });

  it('quarterlyReturns and weeklyReturns (ISO weeks)', () => {
    expectTable(quarterlyReturns(returns, dates), e.quarterlyReturns, (y, q) => `${y}-Q${q}`);
    expectTable(weeklyReturns(returns, dates), e.weeklyReturns, (y, w) => `${y}-${w}`);
  });
});

describe('drawdownStats', () => {
  it('hand example: two episodes, the last one open', () => {
    // wealth 1.1, 0.935, 0.8415, 0.88358, 1.14865 (new high), 1.09122
    const s = drawdownStats([0.1, -0.15, -0.1, 0.05, 0.3, -0.05]);
    expect(s.maxDd).toBeCloseTo(0.8415 / 1.1 - 1, 12);
    expect(s.maxDdDays).toBe(3);
    expect(s.longestDdDays).toBe(3);
    expect(s.currentDd).toBeCloseTo(-0.05, 12);
    expect(s.currentDdDays).toBe(1);
    expect(s.episodes).toBe(2);
    expect(s.avgDd).toBeCloseTo((0.8415 / 1.1 - 1 - 0.05) / 2, 12);
    expect(s.avgDdDays).toBe(2);
  });

  it('counts flat days at the peak', () => {
    const s = drawdownStats([0.1, 0, 0, -0.1, 0.2]);
    expect(s.maxDdDays).toBe(3);
    expect(s.currentDdDays).toBe(0);
  });

  it('a loss in the first period falls from the starting capital', () => {
    const s = drawdownStats([-0.1, 0.2]);
    expect(s.maxDd).toBeCloseTo(-0.1, 12);
    expect(s.maxDdDays).toBe(1);
    expect(s.episodes).toBe(1);
  });

  it('returning exactly to the peak is not a recovery', () => {
    // wealth 1.0, 0.5, 1.0 (equal to the peak), 1.1
    const s = drawdownStats([0, -0.5, 1, 0.1]);
    expect(s.episodes).toBe(1);
    expect(s.maxDdDays).toBe(3);
  });

  it('ruin stays at -1', () => {
    const s = drawdownStats([-1, 0.5]);
    expect(s.maxDd).toBe(-1);
    expect(s.currentDd).toBe(-1);
    expect(s.currentDdDays).toBe(2);
  });

  it('all-positive returns have no drawdown', () => {
    expect(drawdownStats([0.01, 0.02])).toEqual({
      maxDd: 0, maxDdDays: 0, longestDdDays: 0, avgDd: 0, avgDdDays: 0,
      currentDd: 0, currentDdDays: 0, episodes: 0, timeUnderwater: 0, avgUnderwater: 0,
    });
  });

  it('empty input has no drawdown', () => {
    const s = drawdownStats([]);
    expect(s.episodes).toBe(0);
    expect(s.currentDd).toBe(0);
  });

  it('drops NaN returns', () => {
    expect(drawdownStats([0.1, NaN, -0.1, NaN, 0.2])).toEqual(drawdownStats([0.1, -0.1, 0.2]));
  });

  it('deepest episode is maxDrawdown', () => {
    expect(drawdownStats(returns).maxDd).toBeCloseTo(maxDrawdown(returns), 14);
  });
});

describe('periodStats', () => {
  it('leaves flat months out of the month win rate', () => {
    const s = periodStats([0.02, -0.01, 0], [utc('2024-01-31'), utc('2024-02-29'), utc('2024-03-29')]);
    expect(s.monthWinRate).toBe(0.5);
    expect(s.quarterWinRate).toBe(1); // Q1 = 1.02 * 0.99 - 1 > 0
    expect(s.bestMonth).toBeCloseTo(0.02, 14);
    expect(s.monthKurtosis).toBeNaN(); // fewer than 4 months
  });

  it('gives NaN moments with no dispersion', () => {
    const d = [1, 2, 3, 4, 5].map((m) => new Date(Date.UTC(2024, m - 1, 15)));
    const s = periodStats([0.01, 0.01, 0.01, 0.01, 0.01], d);
    expect(s.monthSkew).toBeNaN();
    expect(s.monthKurtosis).toBeNaN();
    expect(s.avgDownMonth).toBe(0);
  });

  it('empty input gives zeros and NaN moments', () => {
    const s = periodStats([], []);
    expect(s.expectedMonth).toBe(0);
    expect(s.bestYear).toBe(0);
    expect(s.yearWinRate).toBe(0);
    expect(s.monthSkew).toBeNaN();
  });
});

describe('trailingReturns', () => {
  /** Daily returns from start to end (inclusive), one per UTC day. */
  function daily(start: string, end: string): [number[], Date[]] {
    const d: Date[] = [];
    for (let t = utc(start).getTime(); t <= utc(end).getTime(); t += 86400000) d.push(new Date(t));
    return [d.map((_, i) => 0.01 * Math.sin(i / 7) + 0.0002), d];
  }
  const after = (r: number[], d: Date[], base: string): number =>
    r.reduce((g, v, i) => (d[i] > utc(base) ? g * (1 + v) : g), 1) - 1;

  it('clamps window starts to the month end (May 31 in a leap year)', () => {
    const [r, d] = daily('2013-01-01', '2024-05-31');
    const got = trailingReturns(r, d);
    expect(got.mtd).toBeCloseTo(after(r, d, '2024-04-30'), 12);
    expect(got.ytd).toBeCloseTo(after(r, d, '2023-12-31'), 12);
    expect(got.m3).toBeCloseTo(after(r, d, '2024-02-29'), 12);
    expect(got.m6).toBeCloseTo(after(r, d, '2023-11-30'), 12);
    expect(got.y1).toBeCloseTo(after(r, d, '2023-05-31'), 12);
    expect(got.y10).toBeCloseTo((1 + after(r, d, '2014-05-31')) ** (1 / 10) - 1, 12);
  });

  it('Feb 29 minus one year is Feb 28', () => {
    const [r, d] = daily('2022-01-01', '2024-02-29');
    expect(trailingReturns(r, d).y1).toBeCloseTo(after(r, d, '2023-02-28'), 12);
  });

  it('is NaN when the history starts after the base, but starting on it is enough', () => {
    let [r, d] = daily('2023-06-01', '2024-05-31');
    expect(trailingReturns(r, d).y1).toBeNaN();
    expect(trailingReturns(r, d).m6).not.toBeNaN();
    [r, d] = daily('2023-05-31', '2024-05-31');
    expect(trailingReturns(r, d).y1).toBeCloseTo(after(r, d, '2023-05-31'), 12);
  });

  it('mtd and ytd are never NaN', () => {
    const got = trailingReturns([0.01], [utc('2024-03-01')]);
    expect(got.mtd).toBeCloseTo(0.01, 14);
    expect(got.ytd).toBeCloseTo(0.01, 14);
    expect(got.m3).toBeNaN();
  });

  it('asOf truncates the history', () => {
    const [r, d] = daily('2020-01-01', '2024-05-31');
    const n = d.findIndex((x) => x > utc('2023-03-31'));
    expect(trailingReturns(r, d, { asOf: utc('2023-03-31') })).toEqual(
      trailingReturns(r.slice(0, n), d.slice(0, n))
    );
  });

  it('negative wealth has no annualised rate', () => {
    const [r, d] = daily('2020-01-01', '2023-12-31');
    r[r.length - 1] = -1.5;
    const got = trailingReturns(r, d);
    expect(got.y3).toBeNaN();
    expect(got.y1).toBeLessThan(-1);
  });

  it('drops NaN returns with their dates', () => {
    const got = trailingReturns([0.01, NaN, 0.02], [utc('2024-01-02'), utc('2024-01-03'), utc('2024-01-04')]);
    expect(got.ytd).toBeCloseTo(1.01 * 1.02 - 1, 14);
  });

  it('empty input is all NaN', () => {
    expect(Object.values(trailingReturns([], [])).every(Number.isNaN)).toBe(true);
    expect(Object.values(trailingReturns([0.01], [utc('2024-01-02')], { asOf: utc('2023-12-31') })).every(Number.isNaN)).toBe(true);
  });

  it('throws on mismatched lengths', () => {
    expect(() => trailingReturns([0.01, 0.02], [utc('2024-01-02')])).toThrow();
  });
});

describe('calendar tables', () => {
  it('quarterlyReturns compounds within each quarter', () => {
    const q = quarterlyReturns([0.01, 0.02, -0.01], [utc('2024-03-29'), utc('2024-04-01'), utc('2024-04-02')]);
    expect([...q.keys()]).toEqual(['2024-Q1', '2024-Q2']);
    expect(q.get('2024-Q2')).toBeCloseTo(1.02 * 0.99 - 1, 14);
  });

  it('weeklyReturns puts late-December days in week 1 of the next ISO year', () => {
    const w = weeklyReturns([0.01, 0.02, -0.01], [utc('2024-12-27'), utc('2024-12-30'), utc('2024-12-31')]);
    expect([...w.keys()]).toEqual(['2024-52', '2025-1']);
  });

  it('buckets by the UTC calendar day', () => {
    // 23:30 UTC on Mar 31 is in Q1 whatever the local time zone.
    const q = quarterlyReturns([0.01, 0.02], [new Date('2024-03-31T23:30:00Z'), utc('2024-04-01')]);
    expect([...q.keys()]).toEqual(['2024-Q1', '2024-Q2']);
  });
});
