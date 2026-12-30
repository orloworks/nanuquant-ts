import { describe, expect, it } from 'vitest';
import * as nq from '../src/index';
import { weightedTail } from '../src/core/horizon';
import corpus from './fixtures/risk_diagnostics_v1.json';

describe('horizonRisk', () => {
  for (const c of corpus.horizon_cases) {
    it(c.name, () => {
      const data = c.returns.map(x => x ?? NaN);
      const original = data.slice();
      const options = { horizons: c.horizons, confidence: c.confidence };
      const rows = nq.horizonRisk(data, options);
      expect(nq.horizonRisk(data, options)).toEqual(rows);
      expect(data).toEqual(original);
      expect(rows).toHaveLength(c.rows.length);
      for (const [i, expected] of c.rows.entries()) {
        for (const [field, value] of Object.entries(expected)) {
          const key = field.replace(/_(.)/g, (_, ch) => ch.toUpperCase()) as keyof nq.HorizonRisk;
          if (Number.isInteger(value)) expect(rows[i][key]).toBe(value);
          else expect(Math.abs(rows[i][key] - value)).toBeLessThanOrEqual(1e-25 + 1e-12 * Math.abs(value));
        }
      }
    });
  }

  it('adds horizon rows only on request and leaves the daily comparison intact', () => {
    const { returns, order } = corpus.replays[0];
    const original = nq.pathSensitivity(returns, order);
    expect(original.before.horizons).toEqual([]);
    const result = nq.pathSensitivity(returns, order, { horizons: [10, 1] });
    expect(result.changedMetrics).toEqual([]);
    for (const [i, summary] of [result.before, result.after].entries()) {
      expect(summary.horizons[0].expectedShortfall)
        .toBeCloseTo(corpus.horizon_cases[i].rows[0].expected_shortfall, 13);
      expect(summary.horizons[1].horizon).toBe(1);
    }
    const options = { horizons: [5], confidence: 0.8 };
    const custom = nq.pathSensitivity(returns, order, options);
    expect(custom.before.horizons).toEqual(nq.horizonRisk(returns, options));
    expect(custom.before.metrics).toEqual(original.before.metrics);
  });

  it('allocates partial ties in proportion to weights, independent of order', () => {
    const exact = weightedTail([10, 6], [0.05, 0.95], 0.95);
    expect(exact.cutoffLoss).toBe(10);
    expect(Array.from(exact.shares)).toEqual([1, 0]);
    const large = weightedTail([20, 10, 6], [0, 1e308, 1e308], 0.25);
    expect(large.expectedShortfall).toBeCloseTo(26 / 3, 13);
    expect(Array.from(large.shares)).toEqual([0, 2/3, 1/3]);
    for (const invalid of [[-1, 1], [0, 0], [1], [Infinity, 1]]) {
      expect(() => weightedTail([10, 6], invalid, 0.95)).toThrow(nq.MetricsError);
    }
    const c = corpus.weighted_tail;
    for (const order of [[0, 1, 2, 3], [2, 3, 0, 1]]) {
      const result = weightedTail(order.map(i => c.losses[i]), order.map(i => c.weights[i]), c.confidence);
      expect(result.expectedShortfall).toBeCloseTo(22 / 3, 14);
      expect(result.cutoffLoss).toBe(6);
      order.forEach((index, i) => expect(result.shares[i]).toBeCloseTo([1/3, 1/6, 1/2, 0][index], 14));
    }
  });

  it('rejects bad options, invalid returns and unrepresentable products', () => {
    for (const horizons of [[], [1, 1], [0], [-2], [1.5], [true], null]) {
      expect(() => nq.horizonRisk([0.1], { horizons: horizons as number[] })).toThrow(nq.MetricsError);
    }
    for (const confidence of [0, 1, Infinity, NaN, -1, true, '0.5', null]) {
      expect(() => nq.horizonRisk([0.1], { horizons: [1], confidence: confidence as number }))
        .toThrow(nq.MetricsError);
    }
    expect(() => nq.horizonRisk([], { horizons: [1] })).toThrow(nq.EmptySeriesError);
    for (const x of [[0.1], [0.1, NaN, 0.2], [NaN, NaN]]) {
      expect(() => nq.horizonRisk(x, { horizons: [2] })).toThrow(nq.InsufficientDataError);
    }
    for (const x of [[Infinity], [-Infinity], [-1.1], [1e308, 1e308], Array(60).fill(-0.999999)]) {
      expect(() => nq.horizonRisk(x, { horizons: [x.length] })).toThrow(nq.MetricsError);
    }
  });

  it('skips gaps before compounding and never caches mutable data', () => {
    for (const end of [NaN, -1]) {
      const data = [1e308, 1e308, end, 0.1, 0.2, -0.5];
      expect(nq.horizonRisk(data, { horizons: [3] })[0].validWindows).toBe(Number.isNaN(end) ? 1 : 4);
    }
    const data = [0.25, -0.125];
    expect(nq.horizonRisk(data, { horizons: [1] })[0].worstStart).toBe(1);
    data[0] = -0.25;
    expect(nq.horizonRisk(data, { horizons: [1] })[0].worstStart).toBe(0);
  });
});
