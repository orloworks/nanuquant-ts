import { describe, expect, it } from 'vitest';
import * as nq from '../src/index';
import { stressInterval } from '../src/core/exact';
import corpus from './fixtures/risk_diagnostics_v1.json';

function checkInterval(actual: number[] | null, expected: number[] | null) {
  if (expected === null) expect(actual).toBeNull();
  else {
    expect(actual?.[0]).toBeCloseTo(expected[0], 13);
    expect(actual?.[1]).toBeCloseTo(expected[1], 13);
  }
}

describe('reverseStressTest', () => {
  for (const c of corpus.stress_cases) {
    it(c.name, () => {
      const a = c.baseline.map(x => x ?? NaN), b = c.stress.map(x => x ?? NaN);
      const original = [a.slice(), b.slice()];
      const options = { horizon: c.horizon, lossBudget: c.loss_budget, confidence: c.confidence };
      const r = nq.reverseStressTest(a, b, options);
      expect(nq.reverseStressTest(a, b, options)).toEqual(r);
      expect([a, b]).toEqual(original);
      checkInterval(r.interval, c.interval);
      expect(r.firstWeight).toBe(r.interval?.[0] ?? null);
      expect(r.offsets).toEqual([]);
      expect(r.offsetRange).toBeNull();
      const swapped = nq.reverseStressTest(b, a, options);
      checkInterval(swapped.interval, r.interval && [1 - r.interval[1], 1 - r.interval[0]]);
      const [base, stress] = [a, b].map(data =>
        nq.horizonRisk(data, { horizons: [c.horizon], confidence: c.confidence })[0]);
      expect([r.baselineEs, r.stressEs]).toEqual([base.expectedShortfall, stress.expectedShortfall]);
      expect([r.baselineWindows, r.stressWindows]).toEqual([base.validWindows, stress.validWindows]);
      expect([r.baselineSkipped, r.stressSkipped]).toEqual([base.skippedWindows, stress.skippedWindows]);
    });
  }

  it('preserves the horizon calculation order when sorting changes the last bit of ES', () => {
    const a = [-0.01, -0.04, -0.01, 0];
    const b = [0, -0.01, -0.01, -0.04];
    const expected = [a, b].map(x =>
      nq.horizonRisk(x, { horizons: [1], confidence: 0.25 })[0].expectedShortfall);
    const row = nq.reverseStressTest(a, b, { horizon: 1, lossBudget: 0.01, confidence: 0.25 });
    expect([row.baselineEs, row.stressEs]).toEqual(expected);
  });

  it('keeps original positions and reports missing offset samples', () => {
    const a = [NaN, 0, 0, NaN], b = [-0.5, 0, NaN, -0.5, 0];
    const options = { horizon: 2, lossBudget: 0.25, confidence: 0.5, offsets: true };
    const row = nq.reverseStressTest(a, b, options);
    expect(row.offsets[0]).toMatchObject({ offset: 0, baselineWindows: 0, baselineSkipped: 2,
      baselineEs: null, stressEs: null, firstWeight: null, interval: null, reason: 'no_complete_windows' });
    expect(row.offsets[1]).toMatchObject({ offset: 1, baselineWindows: 1, stressWindows: 1,
      interval: [0.25, 1], reason: null });
    expect(row.offsetRange).toEqual([0.25, 0.25]);
    const x = [0, 0];
    const empty = nq.reverseStressTest(x, x, options);
    expect(empty.offsetRange).toBeNull();
    expect(empty.offsets.map(o => o.reason)).toEqual([null, 'no_complete_windows']);
    x[0] = -1;
    expect(nq.reverseStressTest(x, x, options).interval).toEqual([0, 1]);
    const full = nq.reverseStressTest([0, 0, 0], [-0.5, 0, 0], options);
    expect(full.offsetRange).toEqual([0.25, 0.25]);
  });

  it('agrees with direct probability consumption even with poor candidate cutoffs', () => {
    let seed = 79;
    const next = () => (seed = seed * 16807 % 2147483647);
    for (let i = 0; i < 60; i++) {
      const draw = (n: number) => Float64Array.from({ length: n }, () => (next() % 11 - 2) / 8).sort();
      const a = draw(4), b = draw(8);
      const confidence = (1 + next() % 7) / 8, budget = (next() % 9) / 8;
      const interval = stressInterval(a, b, budget, confidence);
      expect(stressInterval(a, b, budget, confidence, [a[0], b[7]])).toEqual(interval);
      for (let j = 0; j <= 16; j++) {
        const w = j / 16;
        const pool = [...Array.from(a, v => [v, (1-w)/4]), ...Array.from(b, v => [v, w/8])];
        let left = 1 - confidence, total = 0;
        for (const [v, mass] of pool.sort((x, y) => y[0] - x[0])) {
          const take = Math.min(left, mass);
          total += v * take;
          left -= take;
        }
        expect(interval !== null && interval[0] <= w && w <= interval[1]).toBe(total >= budget * (1-confidence));
      }
    }
  });

  it('rejects malformed inputs and windows without complete observations', () => {
    const a = [0.1, 0.2], opts = { horizon: 1, lossBudget: 0.1 };
    for (const bad of [{ lossBudget: -1 }, { lossBudget: Infinity }, { lossBudget: NaN },
      { horizon: 0 }, { horizon: 3 }, { confidence: 1 }, { offsets: 'yes' }]) {
      expect(() => nq.reverseStressTest(a, a, { ...opts, ...bad } as nq.ReverseStressOptions))
        .toThrow(nq.MetricsError);
    }
    for (const b of [[Infinity], [-1.1], [1e308, 1e308], Array(60).fill(-0.999999)]) {
      expect(() => nq.reverseStressTest(b, b, { ...opts, horizon: b.length })).toThrow(nq.MetricsError);
    }
    expect(() => nq.reverseStressTest(a, [], opts)).toThrow(nq.EmptySeriesError);
    expect(() => nq.reverseStressTest(a, [NaN], opts)).toThrow(nq.InsufficientDataError);
    expect(() => nq.reverseStressTest([NaN], a, opts)).toThrow(nq.InsufficientDataError);
  });
});
