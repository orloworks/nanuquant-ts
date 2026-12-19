/**
 * summaryStats and drawdownDistribution: against Python nanuquant (fixtures from
 * tests/fixtures/generate-ddstats.py), hand-worked cases and oracles built from the
 * library's own drawdownDetails, skewness and kurtosis.
 */

import { describe, it, expect } from 'vitest';
import {
  summaryStats,
  drawdownDistribution,
  drawdownDetails,
  distribution,
  histogram,
  skewness,
  kurtosis,
  MetricsError,
} from '../src';
import type { SummaryStats, DrawdownDistribution } from '../src';
import { splitmix64, Xoshiro128 } from '../src/stats/rng';
import { loadExpected, assertClose, assertArrayClose, normalizeExpectedArray, TOLERANCES } from './helpers';

const T = TOLERANCES.TIGHT;
const TOL = 1e-12;
const abs = { rtol: 0, atol: TOL };
const NUM_KEYS = ['mean', 'std', 'min', 'max', 'median', 'p5', 'p95', 'pctPositive', 'skew', 'kurtosis'] as const;
const DD_KEYS = ['depth', 'timeToValley', 'recoveryTime', 'duration'] as const;

type Num = number | null;
interface HistFixture {
  binStart: number[];
  binEnd: number[];
  count: number[];
  frequency: number[];
}
type StatsFixture = Omit<SummaryStats, 'histogram'> & { histogram?: HistFixture };
interface Fixture {
  summaryStats: { label: string; values: Num[]; bins: number | null; expected: StatsFixture }[];
  drawdownDistribution: {
    label: string;
    returns: Num[];
    minDepth: number;
    bins: number | null;
    expected: Pick<DrawdownDistribution, 'episodes' | 'unrecovered'> & Record<(typeof DD_KEYS)[number], StatsFixture>;
  }[];
}

const fx = loadExpected<Fixture>('ddstats');
const EMPTY: SummaryStats = {
  mean: 0, std: 0, min: 0, max: 0, count: 0, median: 0, p5: 0, p95: 0, pctPositive: 0, skew: 0, kurtosis: 0,
};

function rng(seed: number): Xoshiro128 {
  return new Xoshiro128(splitmix64(BigInt(seed), 0));
}

function checkStats(got: SummaryStats, want: StatsFixture, label: string): void {
  expect(got.count, `${label} count`).toBe(want.count);
  for (const key of NUM_KEYS) assertClose(got[key], want[key], T, `${label} ${key}`);
  if (want.histogram === undefined) {
    expect(got, label).not.toHaveProperty('histogram');
  } else {
    const h = got.histogram!;
    expect(h.map((b) => b.count), `${label} histogram counts`).toEqual(want.histogram.count);
    assertArrayClose(h.map((b) => b.binStart), want.histogram.binStart, T, `${label} binStart`);
    assertArrayClose(h.map((b) => b.binEnd), want.histogram.binEnd, T, `${label} binEnd`);
    assertArrayClose(h.map((b) => b.frequency), want.histogram.frequency, T, `${label} frequency`);
  }
}

/** Every number of two summaries agrees to `tol`, histogram excluded. */
function sameStats(got: SummaryStats, want: SummaryStats, label: string): void {
  expect(got.count, `${label} count`).toBe(want.count);
  for (const key of NUM_KEYS) assertClose(got[key], want[key], { rtol: 1e-12, atol: 1e-15 }, `${label} ${key}`);
}

// ============================================================================
// Python parity
// ============================================================================

describe('match Python at TIGHT', () => {
  it.each(fx.summaryStats.map((c) => [c.label, c] as const))('summaryStats: %s', (_, c) => {
    const options = c.bins === null ? {} : { bins: c.bins };
    checkStats(summaryStats(normalizeExpectedArray(c.values), options), c.expected, c.label);
  });

  it.each(fx.drawdownDistribution.map((c) => [c.label, c] as const))('drawdownDistribution: %s', (_, c) => {
    const options = c.bins === null ? { minDepth: c.minDepth } : { minDepth: c.minDepth, bins: c.bins };
    const got = drawdownDistribution(normalizeExpectedArray(c.returns), options);
    expect(got.episodes).toBe(c.expected.episodes);
    expect(got.unrecovered).toBe(c.expected.unrecovered);
    for (const key of DD_KEYS) checkStats(got[key], c.expected[key], key);
    expect(Object.keys(got).sort()).toEqual(Object.keys(c.expected).sort());
  });
});

// ============================================================================
// summaryStats
// ============================================================================

/** numpy's default (linear) quantile, by sorting. */
function npQuantile(values: number[], q: number): number {
  const s = [...values].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

describe('summaryStats', () => {
  it('odd count', () => {
    const s = summaryStats([0.03, 0.01, 0.02]);
    expect(s.count).toBe(3);
    assertClose(s.mean, 0.02, abs);
    assertClose(s.std, 0.01, abs);
    expect([s.min, s.max]).toEqual([0.01, 0.03]);
    expect(s.median).toBe(0.02);
    // linear interpolation: positions 0.1 and 1.9 of the sorted values
    assertClose(s.p5, 0.011, abs);
    assertClose(s.p95, 0.029, abs);
    expect(s.pctPositive).toBe(1);
    assertClose(s.skew, 0, { rtol: 0, atol: 1e-9 }); // symmetric
    expect(s.kurtosis).toBe(0); // below 4 values
  });

  it('even count, a zero is not positive', () => {
    const s = summaryStats([0.04, -0.02, 0, 0.02]);
    expect(s.count).toBe(4);
    assertClose(s.mean, 0.01, abs);
    assertClose(s.std, Math.sqrt(0.002 / 3), abs);
    assertClose(s.median, 0.01, abs);
    assertClose(s.p5, -0.017, abs);
    assertClose(s.p95, 0.037, abs);
    expect(s.pctPositive).toBe(0.5);
    assertClose(s.skew, 0, { rtol: 0, atol: 1e-9 });
    expect(s.kurtosis).toBe(kurtosis([-0.02, 0, 0.02, 0.04]));
  });

  it('one value', () => {
    expect(summaryStats([0.05])).toEqual({
      mean: 0.05, std: 0, min: 0.05, max: 0.05, count: 1, median: 0.05, p5: 0.05, p95: 0.05,
      pctPositive: 1, skew: 0, kurtosis: 0,
    });
  });

  it('all equal has no moments', () => {
    const s = summaryStats(new Array(10).fill(0.01));
    expect(s.count).toBe(10);
    expect([s.min, s.max]).toEqual([0.01, 0.01]);
    expect([s.skew, s.kurtosis]).toEqual([0, 0]);
  });

  it.each([[[]], [[NaN, NaN]]])('empty %j', (values) => {
    expect(summaryStats(values)).toEqual(EMPTY);
  });

  it('empty with bins has an empty histogram', () => {
    expect(summaryStats([], { bins: 5 })).toEqual({ ...EMPTY, histogram: [] });
  });

  it('missing values are dropped', () => {
    const withGaps = summaryStats([0.01, NaN, NaN, -0.03, 0.02], { bins: 3 });
    expect(withGaps).toEqual(summaryStats([0.01, -0.03, 0.02], { bins: 3 }));
  });

  it('bins adds the histogram', () => {
    const values = [0.01, -0.02, 0.03, 0, 0.05];
    expect(summaryStats(values, { bins: 4 }).histogram).toEqual(histogram(values, { bins: 4 }));
    expect(summaryStats(values)).not.toHaveProperty('histogram');
  });

  it.each([0, -3, 2.5, NaN])('bins %s throws MetricsError', (bins) => {
    expect(() => summaryStats([0.01, 0.02], { bins })).toThrow(MetricsError);
    expect(() => summaryStats([0.01, 0.02], { bins })).toThrow(/bins must be a positive integer/);
  });

  it.each(Array.from({ length: 20 }, (_, i) => i))('matches sorted quantiles and the library moments (seed %i)', (seed) => {
    const g = rng(seed);
    const n = 2 + g.nextInt(298);
    const x = Array.from({ length: n }, () => (g.nextDouble() - 0.5) * 0.04);
    const s = summaryStats(x);
    const m = x.reduce((a, v) => a + v, 0) / n;
    assertClose(s.mean, m, abs);
    assertClose(s.std, Math.sqrt(x.reduce((a, v) => a + (v - m) ** 2, 0) / (n - 1)), abs);
    expect([s.min, s.max]).toEqual([Math.min(...x), Math.max(...x)]);
    expect(s.count).toBe(n);
    for (const [key, q] of [['median', 0.5], ['p5', 0.05], ['p95', 0.95]] as const) {
      assertClose(s[key], npQuantile(x, q), abs, key);
    }
    expect(s.pctPositive).toBe(x.filter((v) => v > 0).length / n);
    expect(s.skew).toBe(n >= 3 ? skewness(x) : 0);
    expect(s.kurtosis).toBe(n >= 4 ? kurtosis(x) : 0);
  });

  it('distribution fields are summaryStats', () => {
    const g = rng(7);
    const returns = Array.from({ length: 400 }, () => (g.nextDouble() - 0.5) * 0.03);
    const dates = Array.from({ length: 400 }, (_, i) => new Date(Date.UTC(2021, 0, 4 + i)));
    const dist = distribution(returns, dates, { bins: 6 });
    for (const period of Object.values(dist)) {
      expect(period).toEqual({ values: period!.values, outliers: period!.outliers, ...summaryStats(period!.values, { bins: 6 }) });
    }
  });
});

// ============================================================================
// drawdownDistribution
// ============================================================================

// wealth 1.1 (peak), 0.99, 0.9405, 1.1286 (recovered), 1.1286 (flat), 1.106028,
// 1.1613294 (recovered), 0.81293058, 0.82105989 (open)
const THREE = [0.1, -0.1, -0.05, 0.2, 0, -0.02, 0.05, -0.3, 0.01];
const DEPTHS = [0.9405 / 1.1 - 1, -0.02, -0.3];

const counts = (s: SummaryStats): [number, number, number, number] => [s.count, s.mean, s.min, s.max];

describe('drawdownDistribution', () => {
  it('two recovered, one open', () => {
    const d = drawdownDistribution(THREE);
    expect([d.episodes, d.unrecovered]).toEqual([3, 1]);
    expect(d.depth.count).toBe(3);
    assertClose(d.depth.min, -0.3, abs);
    assertClose(d.depth.mean, (DEPTHS[0] + DEPTHS[1] + DEPTHS[2]) / 3, abs);
    // time to valley 2, 1, 1; recovery 1, 1; duration 3, 2
    expect(d.timeToValley.count).toBe(3);
    assertClose(d.timeToValley.mean, 4 / 3, abs);
    expect([d.timeToValley.min, d.timeToValley.max]).toEqual([1, 2]);
    expect(counts(d.recoveryTime)).toEqual([2, 1, 1, 1]);
    expect(counts(d.duration)).toEqual([2, 2.5, 2, 3]);
  });

  it('minDepth filters', () => {
    let d = drawdownDistribution(THREE, { minDepth: 0.1 });
    expect([d.episodes, d.unrecovered]).toEqual([2, 1]);
    expect(counts(d.timeToValley)).toEqual([2, 1.5, 1, 2]);
    expect(counts(d.recoveryTime)).toEqual([1, 1, 1, 1]);
    expect(counts(d.duration)).toEqual([1, 3, 3, 3]);

    d = drawdownDistribution(THREE, { minDepth: 0.2 });
    expect([d.episodes, d.unrecovered]).toEqual([1, 1]);
    expect(d.recoveryTime).toEqual(EMPTY);
    expect(d.duration).toEqual(EMPTY);

    d = drawdownDistribution(THREE, { minDepth: 0.5 });
    expect([d.episodes, d.unrecovered]).toEqual([0, 0]);
    for (const key of DD_KEYS) expect(d[key]).toEqual(EMPTY);
  });

  it('minDepth is inclusive', () => {
    // one episode of exactly -50%: 1.0 -> 0.5 -> 1.0
    const d = drawdownDistribution([-0.5, 1], { minDepth: 0.5 });
    expect([d.episodes, d.unrecovered]).toEqual([1, 0]);
    expect(counts(d.duration)).toEqual([1, 2, 2, 2]); // from the starting capital
  });

  it('minDepth survives float rounding', () => {
    // 1.0 -> 0.9 computes as a depth of -0.09999999999999998
    expect(drawdownDistribution([-0.1, 0.2], { minDepth: 0.1 }).episodes).toBe(1);
  });

  it('ruin never recovers', () => {
    const d = drawdownDistribution([0.1, -1, 0.5, 0.5], { minDepth: 1 });
    expect([d.episodes, d.unrecovered]).toEqual([1, 1]);
    expect(d.depth.min).toBe(-1);
    expect(counts(d.timeToValley)).toEqual([1, 1, 1, 1]);
    expect(d.recoveryTime).toEqual(EMPTY);
  });

  it('gaps count observed periods only', () => {
    const clean = drawdownDistribution([0.1, -0.15, -0.1, 0.1, 0.2]);
    expect(drawdownDistribution([0.1, -0.15, NaN, -0.1, NaN, 0.1, 0.2])).toEqual(clean);
    expect(counts(clean.duration)).toEqual([1, 4, 4, 4]);
  });

  it.each([[[0.01, 0, 0.02]], [[]], [[NaN]]])('no drawdown %j', (values) => {
    const d = drawdownDistribution(values, { bins: 3 });
    expect([d.episodes, d.unrecovered]).toEqual([0, 0]);
    for (const key of DD_KEYS) expect(d[key]).toEqual({ ...EMPTY, histogram: [] });
  });

  it('bins reach every summary', () => {
    const d = drawdownDistribution(THREE, { bins: 2 });
    expect(d.duration.histogram).toEqual(histogram([3, 2], { bins: 2 }));
    for (const key of DD_KEYS) expect(d[key]).toHaveProperty('histogram');
    expect(drawdownDistribution(THREE).depth).not.toHaveProperty('histogram');
  });

  it.each([-0.1, NaN, 1.5])('minDepth %s throws MetricsError', (minDepth) => {
    expect(() => drawdownDistribution(THREE, { minDepth })).toThrow(MetricsError);
    expect(() => drawdownDistribution(THREE, { minDepth })).toThrow(/minDepth must be between 0 and 1/);
  });

  it.each([0, 2.5])('bins %s throws MetricsError', (bins) => {
    expect(() => drawdownDistribution(THREE, { bins })).toThrow(/bins must be a positive integer/);
  });

  describe.each([0, 0.02, 0.1])('matches summaryStats of drawdownDetails (minDepth %s)', (minDepth) => {
    it.each(Array.from({ length: 15 }, (_, i) => i))('seed %i', (seed) => {
      const g = rng(100 + seed);
      const r = Array.from({ length: 600 }, () => 0.0005 + (g.nextDouble() - 0.5) * 0.05);
      for (let i = 0; i < 20; i++) r[g.nextInt(600)] = NaN;
      const rows = drawdownDetails(r).filter((e) => e.depth <= -minDepth);
      const done = rows.filter((e) => e.recoveryIndex !== -1);
      const d = drawdownDistribution(r, { minDepth });
      expect(d.episodes).toBe(rows.length);
      expect(d.unrecovered).toBe(rows.length - done.length);
      sameStats(d.depth, summaryStats(rows.map((e) => e.depth)), 'depth');
      sameStats(d.timeToValley, summaryStats(rows.map((e) => e.drawdownDuration)), 'timeToValley');
      sameStats(d.recoveryTime, summaryStats(done.map((e) => e.recoveryDuration)), 'recoveryTime');
      sameStats(d.duration, summaryStats(done.map((e) => e.drawdownDuration + e.recoveryDuration)), 'duration');
    });
  });
});
