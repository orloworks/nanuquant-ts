/**
 * Newey-West, Benjamini-Hochberg, concentration, rolling CAGR / win rate / correlation,
 * regression, trend clarity and the opt-in options, against Python nanuquant 0.9.1
 * (tests/fixtures/expected/parity.json; see generate_q1_parity in generate-fixtures.py),
 * plus the edge cases of Python's tests/test_parity_q1.py.
 */

import { describe, it, expect } from 'vitest';
import {
  neweyWestTTest,
  benjaminiHochberg,
  hhi,
  effectiveHoldings,
  turnover,
  rollingCagr,
  rollingWinRate,
  rollingCorrelation,
  linearRegression,
  trendClarity,
  sortino,
  cvar,
  varMetric,
  consecutiveWins,
  consecutiveLosses,
  informationRatio,
  greeks,
  cagr,
  mean,
  std,
  MetricsError,
  BenchmarkMismatchError,
  type NeweyWestResult,
  type LinearFit,
} from '../src';
import { assertClose, assertArrayClose, loadExpected, loadInputs, normalizeExpectedArray, TOLERANCES } from './helpers';

type Nullable = (number | null)[];
interface Q1 {
  neweyWest: NeweyWestResult;
  neweyWestLags10: NeweyWestResult;
  neweyWestActive: NeweyWestResult;
  neweyWestGappy: NeweyWestResult;
  bhInput: Nullable;
  benjaminiHochberg: Nullable;
  concentration: { weights: number[]; hhi: number; effectiveHoldings: number }[];
  turnover: { new: number[]; old: number[]; turnover: number }[];
  linearRegressionReturns: LinearFit;
  linearRegressionPrice: LinearFit;
  linearRegressionGappy: LinearFit;
  greeksCagr: { alpha: number; beta: number };
  [series: string]: unknown;
}
const e = loadExpected<Q1>('parity');
const { returns, benchmark } = loadInputs();
const T = TOLERANCES.TIGHT;
const nanAt = (xs: number[], idx: number[]): number[] => xs.map((v, i) => (idx.includes(i) ? NaN : v));
const gappy = nanAt(returns, [100, 500, 501, 502, 750]);
const gappyB = nanAt(benchmark, [300]);
const zeros = returns.map((v) => Math.round(v * 100) / 100);
const active = returns.map((v, i) => v - benchmark[i]);
const price: number[] = [];
returns.reduce((p, r) => (price.push(p * (1 + r)), p * (1 + r)), 100);
const gappyPrice = nanAt(price, [100, 500]);
const series = (key: string): number[] => normalizeExpectedArray(e[key] as Nullable);
const num = (key: string): number => e[key] as number;

/** Same NaN positions, and the finite values close (helpers' isClose rejects NaN vs NaN). */
function seriesClose(got: number[], want: number[], label: string, tol = T): void {
  expect(got.map(Number.isNaN), `${label} NaN mask`).toEqual(want.map(Number.isNaN));
  got.forEach((v, i) => Number.isNaN(v) || assertClose(v, want[i], tol, `${label}[${i}]`));
}
function nwClose(got: NeweyWestResult, want: NeweyWestResult, label: string): void {
  assertClose(got.tStat, want.tStat, T, `${label}.tStat`);
  assertClose(got.pValue, want.pValue, T, `${label}.pValue`);
  expect(got.lags, `${label}.lags`).toBe(want.lags);
}
function fitClose(got: LinearFit, want: LinearFit, label: string): void {
  assertClose(got.slope, want.slope, T, `${label}.slope`);
  assertClose(got.intercept, want.intercept, T, `${label}.intercept`);
  assertClose(got.rSquared, want.rSquared, T, `${label}.rSquared`);
}

describe('Q1 parity with Python at TIGHT', () => {
  it('neweyWestTTest', () => {
    nwClose(neweyWestTTest(returns), e.neweyWest, 'default');
    nwClose(neweyWestTTest(returns, { lags: 10 }), e.neweyWestLags10, 'lags10');
    nwClose(neweyWestTTest(active), e.neweyWestActive, 'active');
    nwClose(neweyWestTTest(gappy), e.neweyWestGappy, 'gappy');
  });

  it('benjaminiHochberg', () => {
    const want = normalizeExpectedArray(e.benjaminiHochberg);
    const got = benjaminiHochberg(normalizeExpectedArray(e.bhInput));
    seriesClose(got, want, 'bh');
  });

  it('hhi, effectiveHoldings, turnover', () => {
    for (const c of e.concentration) {
      assertClose(hhi(c.weights), c.hhi, T, `hhi ${c.weights}`);
      assertClose(effectiveHoldings(c.weights), c.effectiveHoldings, T, `effectiveHoldings ${c.weights}`);
    }
    for (const t of e.turnover) assertClose(turnover(t.new, t.old), t.turnover, T, `turnover ${t.new}`);
  });

  it.each([
    ['rollingCagr63', () => rollingCagr(returns, { rollingPeriod: 63 })],
    ['rollingCagr20x52', () => rollingCagr(returns, { rollingPeriod: 20, periodsPerYear: 52 })],
    ['rollingCagrGappy', () => rollingCagr(gappy, { rollingPeriod: 21 })],
    ['rollingWinRate63', () => rollingWinRate(returns, { rollingPeriod: 63 })],
    ['rollingWinRateZeros', () => rollingWinRate(zeros, { rollingPeriod: 10 })],
    ['rollingWinRateGappy', () => rollingWinRate(gappy, { rollingPeriod: 21 })],
    ['rollingCorrelation63', () => rollingCorrelation(returns, benchmark, 63)],
    ['rollingCorrelationDefault', () => rollingCorrelation(returns, benchmark)],
    ['rollingCorrelationGappy', () => rollingCorrelation(gappy, gappyB, 21)],
    ['trendClarity21', () => trendClarity(price, 21)],
    ['trendClarity3', () => trendClarity(price, 3)],
    ['trendClarityGappy', () => trendClarity(gappyPrice, 10)],
  ] as const)('%s', (key, fn) => {
    const got = fn();
    const want = series(key);
    seriesClose(got, want, key);
  });

  it('linearRegression', () => {
    fitClose(linearRegression(returns), e.linearRegressionReturns, 'returns');
    fitClose(linearRegression(price), e.linearRegressionPrice, 'price');
    fitClose(linearRegression(gappyPrice), e.linearRegressionGappy, 'gappy price');
  });

  it('opt-in options', () => {
    assertClose(sortino(returns, { ddof: 1 }), num('sortinoDdof1'), T, 'sortino ddof1');
    assertClose(sortino(returns, { riskFreeRate: 0.02, ddof: 1 }), num('sortinoDdof1Rf'), T, 'sortino ddof1 rf');
    assertClose(cvar(returns, { strict: true }), num('cvarStrict'), T, 'cvar strict');
    assertClose(cvar(returns, { confidence: 0.99, strict: true }), num('cvarStrict99'), T, 'cvar strict 99');
    expect(consecutiveWins(zeros)).toBe(num('consecutiveWinsZerosBreak'));
    expect(consecutiveWins(zeros, { zeros: 'skip' })).toBe(num('consecutiveWinsZerosSkip'));
    expect(consecutiveLosses(zeros)).toBe(num('consecutiveLossesZerosBreak'));
    expect(consecutiveLosses(zeros, { zeros: 'skip' })).toBe(num('consecutiveLossesZerosSkip'));
    assertClose(informationRatio(returns, benchmark, { annualize: true }), num('informationRatioAnnualized'), T, 'IR');
    assertClose(
      informationRatio(returns, benchmark, { annualize: true, periodsPerYear: 52 }),
      num('informationRatioAnnualized52'),
      T,
      'IR 52'
    );
    const g = greeks(returns, benchmark, { alphaMethod: 'cagr' });
    assertClose(g.alpha, e.greeksCagr.alpha, T, 'alpha cagr');
    assertClose(g.beta, e.greeksCagr.beta, T, 'beta');
    assertClose(
      greeks(returns, benchmark, { alphaMethod: 'cagr', periodsPerYear: 52 }).alpha,
      num('greeksCagr52Alpha'),
      T,
      'alpha cagr 52'
    );
  });
});

const isNaNs = (xs: number[]): boolean[] => xs.map(Number.isNaN);

describe('neweyWestTTest edge cases', () => {
  it.each([[[]], [[0.01]], [[NaN, 0.02]], [[NaN, NaN]]])('too short %j is NaN with 0 lags', (values) => {
    const res = neweyWestTTest(values);
    expect(Number.isNaN(res.tStat) && Number.isNaN(res.pValue)).toBe(true);
    expect(res.lags).toBe(0);
  });

  it('flat series is t=0, p=1', () => {
    const res = neweyWestTTest(new Array(50).fill(0.002));
    expect([res.tStat, res.pValue]).toEqual([0, 1]);
  });

  it('drops missing values', () => {
    const clean = [0.01, -0.02, 0.03, 0.005, 0.012, -0.004];
    expect(neweyWestTTest([NaN, ...clean.slice(0, 3), NaN, ...clean.slice(3)])).toEqual(neweyWestTTest(clean));
  });

  it('zero lags is the plain t-stat with ddof 0', () => {
    const x = returns.slice(0, 200);
    const res = neweyWestTTest(x, { lags: 0 });
    expect(res.lags).toBe(0);
    assertClose(res.tStat, mean(x) / (std(x, 0) / Math.sqrt(x.length)), { rtol: 1e-12, atol: 0 });
  });

  it('default lag and clamping', () => {
    const x = returns.slice(0, 500);
    expect(neweyWestTTest(x).lags).toBe(Math.floor(4 * 5 ** (2 / 9)));
    expect(neweyWestTTest([0.01, -0.02, 0.03], { lags: 10 }).lags).toBe(2);
    expect(neweyWestTTest(x, { lags: -3 }).lags).toBe(0);
    expect(() => neweyWestTTest(x, { lags: 1.5 })).toThrow(MetricsError);
  });

  it('p-value is one-tailed', () => {
    const res = neweyWestTTest(returns.map((v) => v + 0.002));
    expect(res.tStat).toBeGreaterThan(0);
    expect(res.pValue).toBeLessThan(0.5);
  });
});

describe('benjaminiHochberg edge cases', () => {
  it('textbook values', () => {
    assertArrayClose(benjaminiHochberg([0.01, 0.04, 0.03, 0.005]), [0.02, 0.04, 0.04, 0.02], T);
  });
  it('missing values leave the family', () => {
    const got = benjaminiHochberg([0.01, NaN, 0.04, NaN]);
    expect(isNaNs(got)).toEqual([false, true, false, true]);
    assertClose(got[0], 0.02, T);
    assertClose(got[2], 0.04, T);
  });
  it('empty or all missing', () => {
    expect(benjaminiHochberg([])).toEqual([]);
    expect(isNaNs(benjaminiHochberg([NaN, NaN]))).toEqual([true, true]);
  });
  it('caps at one and keeps a single value', () => {
    expect(benjaminiHochberg([0.9, 0.95])).toEqual([0.95, 0.95]);
    expect(benjaminiHochberg([0.3])).toEqual([0.3]);
  });
  it.each([[[-0.1]], [[1.2]], [[0.5, Infinity]]])('rejects %j', (bad) => {
    expect(() => benjaminiHochberg(bad)).toThrow(/\[0, 1\]/);
  });
});

describe('concentration and turnover edge cases', () => {
  it('does not normalise', () => {
    assertClose(hhi([0.6, 0.3]), 0.45, T);
    assertClose(effectiveHoldings([0.6, 0.3]), 1 / 0.45, T);
  });
  it('zero weights', () => {
    expect(hhi([0, 0])).toBe(0);
    expect(effectiveHoldings([0, 0])).toBeNaN();
    expect(effectiveHoldings([])).toBeNaN();
  });
  it('propagates missing', () => {
    expect(hhi([0.5, NaN])).toBeNaN();
  });
  it('turnover', () => {
    assertClose(turnover([0.6, 0.4, 0], [0.5, 0.3, 0.2]), 0.2, T);
    expect(turnover([1, 0], [0, 1])).toBe(1);
    expect(() => turnover([1], [0.5, 0.5])).toThrow(/length/);
  });
});

describe('rolling CAGR, win rate, correlation edge cases', () => {
  it('rollingCagr matches CAGR on each window', () => {
    const r = [0.01, -0.02, 0.015, 0.005, -0.01, 0.02];
    const got = rollingCagr(r, { rollingPeriod: 4, periodsPerYear: 252 });
    expect(isNaNs(got.slice(0, 3))).toEqual([true, true, true]);
    for (let end = 3; end < 6; end++) {
      const growth = r.slice(end - 3, end + 1).reduce((p, v) => p * (1 + v), 1);
      assertClose(got[end], growth ** (252 / 4) - 1, { rtol: 1e-12, atol: 0 });
    }
  });
  it('ruin and missing', () => {
    const got = rollingCagr([0.01, -1, 0.02, NaN, 0.01, 0.01], { rollingPeriod: 2 });
    expect(got.slice(0, 3)).toEqual([NaN, -1, -1]);
    expect(isNaNs(got.slice(3))).toEqual([true, true, false]);
  });
  it('short series are all NaN', () => {
    expect(isNaNs(rollingCagr([0.01, 0.02], { rollingPeriod: 3 }))).toEqual([true, true]);
    expect(isNaNs(rollingWinRate([0.01, 0.02], { rollingPeriod: 3 }))).toEqual([true, true]);
    expect(isNaNs(rollingCorrelation([0.01, 0.02], [0.01, 0.02], 3))).toEqual([true, true]);
    expect(rollingCagr([], { rollingPeriod: 3 })).toEqual([]);
  });
  it('rollingWinRate counts zeros as non-wins and skips missing windows', () => {
    expect(rollingWinRate([0.01, 0, -0.01, NaN, 0.02, 0.03], { rollingPeriod: 2 })).toEqual([
      NaN, 0.5, 0, NaN, NaN, 1,
    ]);
  });
  it('rollingCorrelation: flat window and missing are NaN', () => {
    const r = [0.01, 0.01, 0.01, 0.02, -0.01, 0.03, NaN, 0.01];
    const b = [0.02, 0.01, 0.03, 0.04, -0.02, 0.06, 0.01, 0.02];
    const got = rollingCorrelation(r, b, 3);
    expect(isNaNs(got)).toEqual([true, true, true, false, false, false, true, true]);
    assertClose(got[5], 1, { rtol: 1e-9, atol: 0 });
  });
  it('rollingCorrelation is stable on level data', () => {
    const a = Array.from({ length: 60 }, (_, i) => 1e8 + Math.sin(i * 1.7));
    const b = a.map((v, i) => 2 * v + Math.cos(i * 2.3));
    const got = rollingCorrelation(a, b, 10).slice(9);
    for (const v of got) expect(Math.abs(v)).toBeLessThanOrEqual(1);
  });
});

describe('linearRegression and trendClarity edge cases', () => {
  it('degenerate input', () => {
    for (const values of [[], [1], [NaN, 2, NaN]]) {
      expect(linearRegression(values)).toEqual({ slope: NaN, intercept: NaN, rSquared: 0 });
    }
    expect(linearRegression([2, 2, 2])).toEqual({ slope: 0, intercept: 2, rSquared: 0 });
  });
  it('skips missing but keeps the index', () => {
    expect(linearRegression([1, NaN, 5, NaN, 9])).toEqual({ slope: 2, intercept: 1, rSquared: 1 });
  });
  it('trendClarity', () => {
    const p = [1, 2, 3, 4, 4, 4, 5, NaN, 7, 8, 9];
    const got = trendClarity(p, 3);
    const want = [NaN, NaN, 1, 1, 0.75, NaN, 0.75, NaN, NaN, NaN, 1];
    seriesClose(got, want, 'trendClarity');
    expect(() => trendClarity(p, 2)).toThrow(/at least 3/);
    assertClose(trendClarity([1, 3, 2, 4], 4)[3], 0.64, T);
  });
  it.each([0.1, 0.7, 3.3, 100.1])('flat price %d is NaN', (level) => {
    for (const period of [3, 7]) expect(trendClarity(new Array(20).fill(level), period).every(Number.isNaN)).toBe(true);
  });
});

describe('opt-in option edge cases', () => {
  const r = [0.01, -0.02, 0.015, -0.005, 0.02];
  const b = [0.005, -0.01, 0.01, 0, 0.01];
  it('sortino ddof', () => {
    assertClose(sortino(r, { ddof: 1 }), sortino(r) * Math.sqrt(4 / 5), { rtol: 1e-12, atol: 0 });
    expect(sortino([0.01], { ddof: 1 })).toBe(0);
  });
  it('cvar strict falls back to VaR and excludes the cutoff', () => {
    const flat = new Array(20).fill(0.01);
    expect(cvar(flat, { strict: true })).toBe(varMetric(flat));
    // std exactly 0: VaR is the mean, not NaN (Python 0.9.1)
    for (const level of [0.5, 0, -0.25]) {
      const zeroStd = new Array(20).fill(level);
      expect(varMetric(zeroStd)).toBe(level);
      expect(cvar(zeroStd, { strict: true })).toBe(level);
    }
    const x = Array.from({ length: 50 }, (_, i) => [-0.05, -0.01, 0, 0.01, 0.02][i % 5]);
    const threshold = varMetric(x);
    expect(cvar(x, { strict: true })).toBe(mean(x.filter((v) => v < threshold)));
  });
  it('streak zeros', () => {
    const s = [0.01, 0, 0.02, -0.01, 0, -0.02, -0.01];
    expect(consecutiveWins(s)).toBe(1);
    expect(consecutiveWins(s, { zeros: 'skip' })).toBe(2);
    expect(consecutiveLosses(s)).toBe(2);
    expect(consecutiveLosses(s, { zeros: 'skip' })).toBe(3);
    expect(() => consecutiveWins(s, { zeros: 'keep' as 'skip' })).toThrow(/zeros/);
  });
  it('informationRatio annualize', () => {
    assertClose(informationRatio(r, b, { annualize: true }), informationRatio(r, b) * Math.sqrt(252), {
      rtol: 1e-12,
      atol: 0,
    });
  });
  it('greeks cagr alpha', () => {
    const r10 = Array.from({ length: 50 }, (_, i) => r[i % 5]);
    const b10 = Array.from({ length: 50 }, (_, i) => b[i % 5]);
    const g = greeks(r10, b10, { alphaMethod: 'cagr' });
    expect(g.beta).toBe(greeks(r10, b10).beta);
    assertClose(g.alpha, cagr(r10) - g.beta * cagr(b10), { rtol: 1e-12, atol: 0 });
    expect(() => greeks(r10, b10, { alphaMethod: 'median' as 'mean' })).toThrow(/alphaMethod/);
  });
});

describe('review follow-ups', () => {
  it('rolling windows must be positive integers', () => {
    for (const w of [0, -1, 2.5]) {
      expect(() => rollingCagr([0.1, 0.2, 0.3], { rollingPeriod: w })).toThrow(MetricsError);
      expect(() => rollingWinRate([0.1, 0.2, 0.3], { rollingPeriod: w })).toThrow(MetricsError);
      expect(() => rollingCorrelation([0.1, 0.2, 0.3], [0.3, 0.1, 0.2], w)).toThrow(MetricsError);
    }
  });
  it('rollingCorrelation rejects a length mismatch', () => {
    expect(() => rollingCorrelation([0.1, 0.2], [0.1], 2)).toThrow(BenchmarkMismatchError);
  });
  it("greeks alphaMethod 'cagr' uses -1 for a wiped-out series, as Python does", () => {
    const { alpha, beta } = greeks([0.01, -1, 0.03], [0, 0.01, 0.02], { alphaMethod: 'cagr' });
    expect(alpha).toBe(-1 - beta * cagr([0, 0.01, 0.02]));
    expect(Number.isFinite(alpha)).toBe(true);
  });
});
