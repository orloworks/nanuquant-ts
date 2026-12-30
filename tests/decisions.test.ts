import { describe, expect, it } from 'vitest';
import * as nq from '../src/index';
import corpus from './fixtures/risk_diagnostics_v1.json';

describe('sharpeDecision', () => {
  for (const c of [...corpus.sharpe, ...corpus.decision_edges]) {
    it(c.name, () => {
      let seed = 29;
      const shuffled = [...c.returns];
      for (let i = shuffled.length - 1; i > 0; i--) {
        seed = (seed * 16807) % 2147483647;
        const j = seed % (i + 1);
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
      }
      for (const data of [c.returns, shuffled]) {
        const original = data.slice();
        for (const e of c.decisions) {
          const threshold = Buffer.from(e.threshold_bits, 'hex').readDoubleBE();
          for (const comparison of ['gt', 'gte'] as const) {
            const options = { threshold, comparison };
            const row = nq.sharpeDecision(data, options);
            expect(row).toEqual(nq.sharpeDecision(data, options));
            expect(row).toEqual({
              ...options, observations: data.length, relation: e.relation, passed: e[comparison],
              reason: e.relation === null ? 'zero_variance' : null,
              method: e.relation === null ? 'constant' : threshold ? 'exact_moments' : 'exact_sum',
              riskFreeRate: 0, periodsPerYear: 252, ddof: 1,
            });
          }
        }
        expect(data).toEqual(original);
      }
    });
  }

  it('counts exact decisions over all windows independently of global settings', () => {
    const current = nq.getConfig();
    try {
      nq.setConfig(new nq.MetricsConfig({ riskFreeRate: 0.1, periodsPerYear: 12, ddof: 0 }));
      const windows = [...corpus.sharpe.map(c => c.returns), [0, 0]];
      const result = nq.oosSharpeDecisions(windows);
      expect(result).toMatchObject({ total: 4, passedCount: 1, undefinedCount: 1, consistency: 0.25 });
      expect(result.decisions.map(r => r.passed)).toEqual([false, true, false, null]);
      for (const r of result.decisions) {
        expect(r).toMatchObject({ periodsPerYear: 252, riskFreeRate: 0, ddof: 1 });
      }
      expect(nq.oosSharpeDecisions(windows, { comparison: 'gte' }).passedCount).toBe(2);
      expect(nq.oosSharpeDecisions(windows, { threshold: 1 }).passedCount).toBe(0);
      expect(nq.oosSharpeDecisions(windows, { threshold: 1, comparison: 'gte' }).passedCount).toBe(1);
      expect(nq.oosAggregate([0, 1, -1, NaN]).consistency).toBe(0.25);
    } finally {
      nq.setConfig(current);
    }
  });

  it('rejects invalid observations, thresholds and rules and rereads mutable inputs', () => {
    const x = [1, -1];
    expect(nq.sharpeDecision(x).relation).toBe(0);
    x[0]++;
    expect(nq.sharpeDecision(x).relation).toBe(1);
    for (const value of [Infinity, -Infinity, NaN]) {
      expect(() => nq.oosSharpeDecisions([x, [0, value]])).toThrow(nq.MetricsError);
      expect(() => nq.sharpeDecision(x, { threshold: value })).toThrow(nq.MetricsError);
    }
    expect(() => nq.sharpeDecision(x, { comparison: 'lt' } as unknown as nq.SharpeDecisionOptions))
      .toThrow(nq.MetricsError);
    expect(() => nq.sharpeDecision([0, null as unknown as number])).toThrow(TypeError);
    expect(() => nq.sharpeDecision([])).toThrow(nq.EmptySeriesError);
    expect(() => nq.sharpeDecision([0])).toThrow(nq.InsufficientDataError);
    expect(() => nq.oosSharpeDecisions([])).toThrow(nq.EmptySeriesError);
  });
});
