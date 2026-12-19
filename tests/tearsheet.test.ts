/**
 * drawdownStats' underwater fields, distribution's per-period stats and histograms,
 * and worstPeriods: against Python nanuquant (fixtures from
 * tests/fixtures/generate-tearsheet.py), hand-worked cases and plain-loop oracles.
 */

import { describe, it, expect } from 'vitest';
import {
  drawdownStats,
  toDrawdownSeries,
  distribution,
  histogram,
  skewness,
  kurtosis,
  worstPeriods,
  rollingCagr,
  MetricsError,
} from '../src';
import type { DrawdownStats, PeriodStats } from '../src';
import { splitmix64, Xoshiro128 } from '../src/stats/rng';
import { loadExpected, assertClose, assertArrayClose, normalizeExpectedArray, TOLERANCES } from './helpers';

const T = TOLERANCES.TIGHT;
const TOL = 1e-12;
const PERIODS = ['Daily', 'Weekly', 'Monthly', 'Quarterly', 'Yearly'] as const;

type Num = number | null;
interface HistFixture {
  binStart: number[];
  binEnd: number[];
  count: number[];
  frequency: number[];
}
type PeriodFixture = Omit<PeriodStats, 'outliers' | 'histogram'> & { histogram?: HistFixture };
interface Fixture {
  drawdownStats: { label: string; returns: Num[]; expected: DrawdownStats }[];
  distribution: {
    label: string;
    returns: Num[];
    dates: string[];
    bins: number | null;
    compounded: boolean;
    expected: Record<(typeof PERIODS)[number], PeriodFixture>;
  }[];
  worstPeriods: {
    label: string;
    returns: Num[];
    window: number;
    k: number;
    expected: { start: number; end: number; return: number }[];
  }[];
}

const fx = loadExpected<Fixture>('tearsheet');
const utc = (s: string): Date => new Date(`${s}T00:00:00Z`);
const daily = (n: number): Date[] =>
  Array.from({ length: n }, (_, i) => new Date(Date.UTC(2021, 0, 4 + i)));

function rng(seed: number): Xoshiro128 {
  return new Xoshiro128(splitmix64(BigInt(seed), 0));
}

// ============================================================================
// Python parity
// ============================================================================

describe('match Python at TIGHT', () => {
  it.each(fx.drawdownStats.map((c) => [c.label, c] as const))('drawdownStats: %s', (_, c) => {
    const got = drawdownStats(normalizeExpectedArray(c.returns));
    for (const [key, want] of Object.entries(c.expected)) {
      assertClose(got[key as keyof DrawdownStats], want as number, T, key);
    }
    expect(Object.keys(got).sort()).toEqual(Object.keys(c.expected).sort());
  });

  it.each(fx.distribution.map((c) => [c.label, c] as const))('distribution: %s', (_, c) => {
    const options = c.bins === null ? { compounded: c.compounded } : { compounded: c.compounded, bins: c.bins };
    const got = distribution(normalizeExpectedArray(c.returns), c.dates.map(utc), options);
    for (const name of PERIODS) {
      const g = got[name]!;
      const w = c.expected[name];
      assertArrayClose(g.values, w.values, T, `${name} values`);
      expect(g.count, `${name} count`).toBe(w.count);
      for (const key of ['mean', 'std', 'min', 'max', 'median', 'p5', 'p95', 'pctPositive', 'skew', 'kurtosis'] as const) {
        assertClose(g[key], w[key], T, `${name} ${key}`);
      }
      if (w.histogram === undefined) {
        expect(g).not.toHaveProperty('histogram');
      } else {
        const h = g.histogram!;
        expect(h.map((b) => b.count), `${name} histogram counts`).toEqual(w.histogram.count);
        assertArrayClose(h.map((b) => b.binStart), w.histogram.binStart, T, `${name} binStart`);
        assertArrayClose(h.map((b) => b.binEnd), w.histogram.binEnd, T, `${name} binEnd`);
        assertArrayClose(h.map((b) => b.frequency), w.histogram.frequency, T, `${name} frequency`);
      }
    }
  });

  it.each(fx.worstPeriods.map((c) => [c.label, c] as const))('worstPeriods: %s', (_, c) => {
    const got = worstPeriods(normalizeExpectedArray(c.returns), c.window, { k: c.k });
    expect(got.map(({ start, end }) => [start, end])).toEqual(c.expected.map(({ start, end }) => [start, end]));
    assertArrayClose(got.map((p) => p.return), c.expected.map((p) => p.return), T, 'return');
  });
});

// ============================================================================
// drawdownStats: timeUnderwater, avgUnderwater
// ============================================================================

/** Both fields from a direct loop over toDrawdownSeries of the observed returns. */
function underwaterLoop(values: number[]): [number, number] {
  const observed = values.filter((v) => !Number.isNaN(v));
  if (observed.length === 0) return [0, 0];
  const dd = toDrawdownSeries(observed);
  return [dd.filter((d) => d < 0).length / dd.length, dd.reduce((a, d) => a + d, 0) / dd.length];
}

describe('drawdownStats underwater fields', () => {
  it('hand example', () => {
    // drawdowns 0, -0.15, -0.235, 0.883575/1.1 - 1, 0 (new high), -0.05
    const s = drawdownStats([0.1, -0.15, -0.1, 0.05, 0.3, -0.05]);
    assertClose(s.timeUnderwater, 4 / 6, { rtol: 0, atol: TOL });
    const want = (0.935 / 1.1 - 1 + 0.8415 / 1.1 - 1 + 0.883575 / 1.1 - 1 - 0.05) / 6;
    assertClose(s.avgUnderwater, want, { rtol: 0, atol: TOL });
  });

  it('flat periods at the peak are not under water', () => {
    // one 3-period episode (flat, flat, down) but only one period under water
    const s = drawdownStats([0.1, 0, 0, -0.1, 0.2]);
    expect(s.maxDdDays).toBe(3);
    expect(s.timeUnderwater).toBe(1 / 5);
    assertClose(s.avgUnderwater, -0.1 / 5, { rtol: 0, atol: TOL });
  });

  it('an exact return to the peak is not under water', () => {
    // wealth 1.0, 0.5, 1.0 (equal to the peak), 1.1
    const s = drawdownStats([0, -0.5, 1, 0.1]);
    expect(s.timeUnderwater).toBe(1 / 4);
    expect(s.avgUnderwater).toBe(-0.5 / 4);
  });

  it('ruin stays at -1', () => {
    const s = drawdownStats([-1, 0.5]);
    expect(s.timeUnderwater).toBe(1);
    expect(s.avgUnderwater).toBe(-1);
  });

  it('no drawdown', () => {
    const s = drawdownStats([0.01, 0.02]);
    expect(s.timeUnderwater).toBe(0);
    expect(s.avgUnderwater).toBe(0);
  });

  it.each([[[]], [[NaN, NaN]]])('empty %j', (values) => {
    const s = drawdownStats(values);
    expect(s.timeUnderwater).toBe(0);
    expect(s.avgUnderwater).toBe(0);
  });

  it('missing values are dropped', () => {
    const gappy = drawdownStats([0.1, NaN, -0.1, NaN, 0.2]);
    expect(gappy).toEqual(drawdownStats([0.1, -0.1, 0.2]));
    expect(gappy.timeUnderwater).toBe(1 / 3);
  });

  it.each(Array.from({ length: 20 }, (_, i) => i))('matches a loop over the drawdown series (seed %i)', (seed) => {
    const g = rng(seed);
    const n = 1 + g.nextInt(299);
    const values = Array.from({ length: n }, () => Math.round((g.nextDouble() - 0.5) * 60) / 1000);
    for (let i = 0; i < n / 10; i++) values[g.nextInt(n)] = NaN;
    const s = drawdownStats(values);
    const [time, avg] = underwaterLoop(values);
    assertClose(s.timeUnderwater, time, { rtol: 0, atol: TOL });
    assertClose(s.avgUnderwater, avg, { rtol: 0, atol: TOL });
  });
});

// ============================================================================
// distribution: median, p5, p95, pctPositive, skew, kurtosis, histogram
// ============================================================================

/** numpy's default (linear) quantile, by sorting. */
function npQuantile(values: number[], q: number): number {
  const s = [...values].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

describe('distribution per-period stats', () => {
  const abs = { rtol: 0, atol: TOL };

  it('hand example, even count', () => {
    const d = distribution([0.02, 0, -0.01, 0.01], daily(4)).Daily!;
    // sorted -0.01, 0, 0.01, 0.02; p5 sits at position 0.15, p95 at 2.85
    assertClose(d.median, 0.005, abs);
    assertClose(d.p5, -0.01 + 0.15 * 0.01, abs);
    assertClose(d.p95, 0.01 + 0.85 * 0.01, abs);
    expect(d.pctPositive).toBe(0.5); // the zero counts in the denominator
  });

  it('hand example, odd count', () => {
    const returns = [0.03, -0.02, 0.01];
    const d = distribution(returns, daily(3)).Daily!;
    // sorted -0.02, 0.01, 0.03; p5 at position 0.1, p95 at 1.9
    expect(d.median).toBe(0.01);
    assertClose(d.p5, -0.02 + 0.1 * 0.03, abs);
    assertClose(d.p95, 0.01 + 0.9 * 0.02, abs);
    assertClose(d.pctPositive, 2 / 3, abs);
    expect(d.skew).toBe(skewness(returns));
    expect(d.kurtosis).toBe(0); // fewer than 4 values
  });

  it('matches sorted quantiles and the library moments on every period', () => {
    const g = rng(3);
    const returns = Array.from({ length: 800 }, () => 0.0004 + (g.nextDouble() - 0.5) * 0.04);
    const dist = distribution(returns, daily(800));
    for (const name of PERIODS) {
      const p = dist[name]!;
      const v = p.values;
      assertClose(p.median, npQuantile(v, 0.5), abs, `${name} median`);
      assertClose(p.p5, npQuantile(v, 0.05), abs, `${name} p5`);
      assertClose(p.p95, npQuantile(v, 0.95), abs, `${name} p95`);
      assertClose(p.pctPositive, v.filter((x) => x > 0).length / v.length, abs, `${name} pctPositive`);
      expect(p.skew, name).toBe(skewness(v));
      expect(p.kurtosis, name).toBe(kurtosis(v));
    }
  });

  it.each([0.5, 0.01])('a constant period has zero skew and kurtosis (level %s)', (level) => {
    const d = distribution(new Array(6).fill(level), daily(6)).Daily!;
    expect(d.skew).toBe(0);
    expect(d.kurtosis).toBe(0);
    expect([d.median, d.p5, d.p95]).toEqual([level, level, level]);
    expect(d.pctPositive).toBe(1);
  });

  it('single-value periods', () => {
    const y = distribution([0.01, -0.02], daily(2)).Yearly!;
    expect(y.count).toBe(1);
    expect([y.median, y.p5, y.p95]).toEqual([y.values[0], y.values[0], y.values[0]]);
    expect([y.skew, y.kurtosis]).toEqual([0, 0]);
  });

  it('no histogram without bins', () => {
    const dist = distribution([0.01, -0.02, 0.03], daily(3));
    for (const name of PERIODS) {
      expect(dist[name]).not.toHaveProperty('histogram');
      for (const key of ['median', 'p5', 'p95', 'pctPositive', 'skew', 'kurtosis']) {
        expect(dist[name]).toHaveProperty(key);
      }
    }
  });

  it('histogram per period is histogram(values, { bins })', () => {
    const g = rng(5);
    const returns = Array.from({ length: 400 }, () => (g.nextDouble() - 0.5) * 0.03);
    const dist = distribution(returns, daily(400), { bins: 7 });
    for (const name of PERIODS) {
      expect(dist[name]!.histogram).toEqual(histogram(dist[name]!.values, { bins: 7 }));
    }
  });

  it.each([0, -3, 2.5, NaN])('bins %s throws MetricsError', (bins) => {
    expect(() => distribution([0.01, -0.02], daily(2), { bins })).toThrow(MetricsError);
    expect(() => distribution([0.01, -0.02], daily(2), { bins })).toThrow(/bins/);
    expect(() => distribution([], [], { bins })).toThrow(MetricsError); // checked before the empty return
  });
});

// ============================================================================
// worstPeriods
// ============================================================================

/** The greedy rule written out plainly. */
function worstLoop(values: number[], window: number, k: number): [number, number, number][] {
  const candidates: [number, number][] = [];
  for (let end = window - 1; end < values.length; end++) {
    const chunk = values.slice(end - window + 1, end + 1);
    if (chunk.some(Number.isNaN)) continue;
    const ret = chunk.some((v) => v <= -1) ? -1 : chunk.reduce((g, v) => g * (1 + v), 1) - 1;
    candidates.push([ret, end]);
  }
  candidates.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const taken: [number, number][] = [];
  for (const [ret, end] of candidates) {
    if (taken.length < k && taken.every(([, e]) => Math.abs(end - e) >= window)) taken.push([ret, end]);
  }
  return taken.map(([ret, end]) => [end - window + 1, end, ret]);
}

const rows = (r: ReturnType<typeof worstPeriods>): [number, number, number][] =>
  r.map((p) => [p.start, p.end, p.return]);

describe('worstPeriods', () => {
  it('rejects windows overlapping one already taken', () => {
    // windows of 2: [-0.1, -0.2] is worst; [-0.2, 0.05] overlaps it and is skipped
    const got = rows(worstPeriods([0, -0.1, -0.2, 0.05, 0.1, -0.05, 0], 2, { k: 3 }));
    expect(got.map(([s, e]) => [s, e])).toEqual([[1, 2], [5, 6], [3, 4]]);
    assertClose(got[0][2], 0.9 * 0.8 - 1, { rtol: 0, atol: TOL });
    assertClose(got[1][2], -0.05, { rtol: 0, atol: TOL });
    assertClose(got[2][2], 1.05 * 1.1 - 1, { rtol: 0, atol: TOL });
  });

  it('ties take the earlier end', () => {
    // every window of 2 returns -0.1: take end 1, skip 2, take 3, skip 4
    expect(worstPeriods([0, -0.1, 0, -0.1, 0], 2, { k: 4 }).map((p) => p.end)).toEqual([1, 3]);
  });

  it('missing values skip windows and keep positions', () => {
    const got = rows(worstPeriods([-0.1, NaN, -0.2, -0.3, NaN, -0.05], 2));
    expect(got.length).toBe(1);
    expect(got[0].slice(0, 2)).toEqual([2, 3]);
    assertClose(got[0][2], 0.8 * 0.7 - 1, { rtol: 0, atol: TOL });
  });

  it('a ruined window is -1', () => {
    // ends 1 and 2 are ruined (-1); the earlier is taken, the other overlaps it
    const got = rows(worstPeriods([0.1, -1, 0.5, 0.2], 2));
    expect(got[0]).toEqual([0, 1, -1]);
    expect(got[1].slice(0, 2)).toEqual([2, 3]);
    assertClose(got[1][2], 0.8, { rtol: 0, atol: TOL });
    // -150% twice multiplies back to a positive wealth (0.25) without the ruin rule
    expect(rows(worstPeriods([-1.5, -1.5], 2))).toEqual([[0, 1, -1]]);
  });

  it('window 1 gives the single worst returns', () => {
    expect(rows(worstPeriods([0.02, -0.03, 0.01, -0.01], 1, { k: 2 }))).toEqual([
      [1, 1, 0.97 - 1],
      [3, 3, 0.99 - 1],
    ]);
  });

  it.each([[[0.01, 0.02]], [[]], [[NaN, NaN, NaN]], [[0.01, NaN, 0.02, NaN]]])(
    'no complete window gives [] (%j)',
    (values) => {
      expect(worstPeriods(values, 3)).toEqual([]);
    }
  );

  it('k larger than the windows available', () => {
    expect(worstPeriods([0.01, -0.02, 0.03, -0.04, 0.05], 2, { k: 10 })).toHaveLength(2);
    // a huge k stays linear: the overlap test uses a position mask, not the taken list
    const long = Array.from({ length: 5000 }, (_, i) => Math.sin(i) / 100);
    expect(worstPeriods(long, 1, { k: 1e9 })).toHaveLength(5000);
  });

  it.each(['window', 'k'] as const)('a %s that is not a positive integer throws MetricsError', (arg) => {
    for (const bad of [0, -1, 2.5, NaN, Infinity]) {
      const call = (): unknown =>
        arg === 'window' ? worstPeriods([0.01, -0.02, 0.03], bad, { k: 2 }) : worstPeriods([0.01, -0.02, 0.03], 2, { k: bad });
      expect(call).toThrow(MetricsError);
      expect(call).toThrow(new RegExp(`^${arg} must be a positive integer`));
    }
  });

  it.each(Array.from({ length: 200 }, (_, i) => i))('matches the greedy rule in a loop (seed %i)', (seed) => {
    const g = rng(seed);
    const n = g.nextInt(31);
    const window = 2 + g.nextInt(4);
    const k = 1 + g.nextInt(4);
    // a coarse grid makes tied window returns likely
    const grid = [-0.1, -0.05, 0, 0.05, 0.1];
    const values = Array.from({ length: n }, () => {
      const u = g.nextDouble();
      if (u < 0.08) return NaN;
      if (u < 0.1) return -1;
      return grid[g.nextInt(5)];
    });
    expect(rows(worstPeriods(values, window, { k }))).toEqual(worstLoop(values, window, k));
  });

  it('rollingCagr with periodsPerYear = window gives every window return', () => {
    const g = rng(11);
    const r = Array.from({ length: 60 }, () => (g.nextDouble() - 0.5) * 0.07);
    const every = rollingCagr(r, { rollingPeriod: 5, periodsPerYear: 5 }).slice(4);
    const [worst] = worstPeriods(r, 5, { k: 1 });
    const min = Math.min(...every);
    assertClose(worst.return, min, { rtol: 0, atol: TOL });
    expect(worst.end).toBe(4 + every.indexOf(min));
  });
});
