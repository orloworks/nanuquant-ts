import { describe, expect, it } from 'vitest';
import * as nq from '../src/index';
import corpus from './fixtures/risk_diagnostics_v1.json';

describe('counterexampleSearch', () => {
  for (const c of corpus.search_cases) {
    it(c.name, () => {
      const original = corpus.replays[c.replay].returns;
      const x = original.slice();
      const horizons = x.length >= 10 ? [10, 1] : [2, 1];
      const options = { moveIndex: c.move_index ?? undefined, maxCandidates: c.budget, horizons };
      const r = nq.counterexampleSearch(x, options);
      expect(nq.counterexampleSearch(x, options)).toEqual(r);
      expect(x).toEqual(original);
      expect(r).toMatchObject({
        status: c.status, moveIndex: c.source, eligible: c.eligible, accepted: c.accepted,
        maxCandidates: c.budget, attempts: Math.min(c.budget, c.eligible), complete: c.eligible <= c.budget,
      });
      if (c.destination === null) {
        expect([r.move, r.order, r.comparison]).toEqual([null, null, null]);
        return;
      }
      expect(r.move).toEqual([c.source, c.destination]);
      const order = x.map((_, i) => i);
      order.splice(c.destination, 0, ...order.splice(c.source, 1));
      expect(r.order).toEqual(order);
      const replay = nq.pathSensitivity(x, order, { horizons });
      expect(r.comparison).toEqual(replay);
      expect(replay.changedMetrics).toEqual([]);
      expect(replay.after.longestUnderwater).toBe(c.longest);
      expect(replay.after.longestUnderwater).toBeGreaterThan(replay.before.longestUnderwater);
      if (c.name === 'delayed') {
        expect(replay.before.deepest?.recoveryPeriods).toBe(1);
        expect(replay.after.deepest?.recoveryPeriods).toBe(201);
        expect(replay.after.horizons[0].expectedShortfall).toBeCloseTo(0.02340942, 8);
      }
    });
  }

  it('rejects a move that passes drawdown tolerance but changes Calmar', () => {
    const x = [0.001, -0.0001, 0.0015, -5e-13, 0.001, -0.00005];
    expect(nq.pathSensitivity(x, [0, 1, 3, 2, 4, 5], { horizons: [2] }).changedMetrics).toEqual(['calmar']);
    const result = nq.counterexampleSearch(x, { maxCandidates: 1, horizons: [2] });
    expect(result.accepted).toBe(0);
    expect(result.status).toBe('budget_exhausted');
  });

  it('matches full replay for every permutation and source on a small sample', () => {
    function permutations(xs: number[]): number[][] {
      if (xs.length === 1) return [xs];
      return xs.flatMap((x, i) => permutations(xs.filter((_, j) => i !== j)).map(tail => [x, ...tail]));
    }
    for (const x of permutations([-0.25, 0, 0.125, 0.5])) {
      for (let i = 0; i < x.length; i++) {
        const opts = { horizons: [2], confidence: 0.75 };
        const result = nq.counterexampleSearch(x, { ...opts, maxCandidates: 8, moveIndex: i });
        let accepted = 0;
        let best: nq.PathSensitivity | null = null;
        for (let j = i + 1; j < x.length; j++) {
          const order = x.map((_, k) => k);
          order.splice(j, 0, ...order.splice(i, 1));
          const r = nq.pathSensitivity(x, order, opts);
          if (!r.changedMetrics.length) {
            accepted++;
            if (r.after.longestUnderwater > (best?.after.longestUnderwater ?? r.before.longestUnderwater)) {
              best = r;
            }
          }
        }
        expect(result.complete).toBe(true);
        expect(result.accepted).toBe(accepted);
        expect(result.comparison).toEqual(best);
      }
    }
  });

  it('validates inputs before searching and rereads mutable arrays', () => {
    const opts = { horizons: [2], maxCandidates: 1 };
    const x = [0.5, -0.125, 0.25, -0.125, 0.5];
    expect(nq.counterexampleSearch(x, opts).moveIndex).toBe(0);
    x[0] = -0.25;
    expect(nq.counterexampleSearch(x, opts).moveIndex).toBe(4);
    for (const bad of [
      { moveIndex: -1 }, { moveIndex: 5 }, { moveIndex: 1.5 }, { moveIndex: null },
      { maxCandidates: 0 }, { maxCandidates: -1 }, { maxCandidates: true }, { maxCandidates: 1.5 },
      { maxCandidates: Infinity }, { horizons: [] }, { horizons: [1, 1] }, { horizons: [0] },
      { horizons: [6] }, { horizons: undefined }, { confidence: 0 }, { confidence: 1 }, { confidence: NaN },
    ]) {
      expect(() => nq.counterexampleSearch(x, { ...opts, ...bad } as nq.CounterexampleOptions))
        .toThrow(nq.MetricsError);
    }
    for (const bad of [NaN, -1, -2, Infinity]) {
      expect(() => nq.counterexampleSearch([0.1, -0.2, 0.25, bad], opts)).toThrow(nq.MetricsError);
    }
    for (const bad of [Array(4).fill(-0.1), Array(4).fill(0.1), [-0.1, 0.1, 1e308, 1e308]]) {
      expect(() => nq.counterexampleSearch(bad, opts)).toThrow(nq.MetricsError);
    }
    expect(() => nq.counterexampleSearch([], opts)).toThrow(nq.EmptySeriesError);
    expect(() => nq.counterexampleSearch(x.slice(0, 3), opts)).toThrow(nq.InsufficientDataError);
    const current = nq.getConfig();
    try {
      nq.setConfig(new nq.MetricsConfig({ periodsPerYear: 12 }));
      expect(() => nq.counterexampleSearch(x, opts)).toThrow(nq.MetricsError);
    } finally {
      nq.setConfig(current);
    }
  });
});
