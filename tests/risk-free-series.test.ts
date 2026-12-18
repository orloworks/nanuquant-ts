/**
 * Risk-free as a per-period series (e.g. daily BIL returns), alongside the annual rate.
 */

import { describe, it, expect } from 'vitest';
import {
  excessReturns,
  sharpe,
  sortino,
  omega,
  rollingSharpe,
  rollingSortino,
  mean,
  std,
  MetricsError,
} from '../src';
import { loadInputs } from './helpers';

const { returns } = loadInputs();
// A varying cash yield: 4-5% a year, daily.
const rf = returns.map((_, i) => (0.04 + 0.01 * Math.sin(i / 50)) / 252);

describe('excessReturns', () => {
  it('de-annualizes a scalar rate', () => {
    const out = excessReturns([0.01, 0.02], 0.0252, { periodsPerYear: 252 });
    expect(out[0]).toBeCloseTo(0.0099, 15);
    expect(out[1]).toBeCloseTo(0.0199, 15);
  });

  it('carries the prior rf value over a gap, back-fills leading gaps, keeps NaN returns', () => {
    const out = excessReturns([0.01, NaN, 0.03, 0.04], [NaN, 0.002, NaN, 0.001]);
    expect(out[0]).toBeCloseTo(0.008, 15);
    expect(out[1]).toBeNaN();
    expect(out[2]).toBeCloseTo(0.028, 15);
    expect(out[3]).toBeCloseTo(0.039, 15);
  });

  it('rejects a risk-free series with no values', () => {
    expect(() => excessReturns([0.01, 0.02], [NaN, NaN])).toThrow(MetricsError);
    expect(excessReturns([], [])).toEqual([]);
  });

  it('rejects a series of the wrong length and non-numbers', () => {
    expect(() => excessReturns([0.01, 0.02], [0.001])).toThrow(MetricsError);
    expect(() => excessReturns([0.01, 'x' as unknown as number], 0)).toThrow(TypeError);
    expect(() => excessReturns([0.01], ['x' as unknown as number])).toThrow(TypeError);
  });

  it('returns a copy for rate 0', () => {
    const r = [0.01, -0.02];
    const out = excessReturns(r);
    expect(out).toEqual(r);
    expect(out).not.toBe(r);
  });
});

describe('metrics with a risk-free series', () => {
  const excess = excessReturns(returns, rf);

  it('sharpe uses mean and sample std of the excess series', () => {
    const expected = (mean(excess) / std(excess, 1)) * Math.sqrt(252);
    expect(sharpe(returns, { riskFreeRate: rf })).toBeCloseTo(expected, 12);
    expect(sharpe(returns, { riskFreeRate: rf })).toBe(sharpe(excess, { riskFreeRate: 0 }));
  });

  it('a constant series matches the equivalent annual rate', () => {
    const flat = returns.map(() => 0.05 / 252);
    expect(sharpe(returns, { riskFreeRate: flat })).toBeCloseTo(sharpe(returns, { riskFreeRate: 0.05 }), 12);
    expect(sortino(returns, { riskFreeRate: flat })).toBeCloseTo(sortino(returns, { riskFreeRate: 0.05 }), 12);
    expect(omega(returns, { riskFreeRate: flat })).toBeCloseTo(omega(returns, { riskFreeRate: 0.05 }), 12);
  });

  it('sortino and omega equal the same call on pre-subtracted returns', () => {
    expect(sortino(returns, { riskFreeRate: rf })).toBe(sortino(excess, { riskFreeRate: 0 }));
    expect(omega(returns, { riskFreeRate: rf })).toBe(omega(excess, { riskFreeRate: 0 }));
  });

  it('a missing rf day uses the prior day', () => {
    const gap = rf.slice();
    gap[10] = NaN;
    const filled = rf.slice();
    filled[10] = rf[9];
    expect(sharpe(returns, { riskFreeRate: gap })).toBe(sharpe(returns, { riskFreeRate: filled }));
  });

  it('rolling Sharpe and Sortino stay positional; a missing rf day uses the prior day', () => {
    const w = 20;
    expect(rollingSharpe(returns, { riskFreeRate: rf, rollingPeriod: w })).toEqual(
      rollingSharpe(excess, { rollingPeriod: w })
    );
    expect(rollingSortino(returns, { riskFreeRate: rf, rollingPeriod: w })).toEqual(
      rollingSortino(excess, { rollingPeriod: w })
    );

    const gap = rf.slice();
    gap[30] = NaN;
    const filled = rf.slice();
    filled[30] = rf[29];
    expect(rollingSharpe(returns, { riskFreeRate: gap, rollingPeriod: w })).toEqual(
      rollingSharpe(returns, { riskFreeRate: filled, rollingPeriod: w })
    );
  });

  it('throws on a length mismatch', () => {
    expect(() => sharpe(returns, { riskFreeRate: rf.slice(1) })).toThrow(MetricsError);
  });
});
