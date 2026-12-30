import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import * as nq from '../src/index';
import fixture from './fixtures/risk_diagnostics_v1.json';

const camel = (key: string) => key === 'var' ? 'varMetric' :
  key.replace(/_(.)/g, (_, c) => c.toUpperCase());
const metrics = fixture.profile.metrics.map(camel) as (keyof nq.PathMetrics)[];

describe('pathSensitivity', () => {
  it('uses the canonical portable corpus and binary64 inputs', () => {
    const bytes = readFileSync(new URL('./fixtures/risk_diagnostics_v1.json', import.meta.url));
    expect(createHash('sha256').update(bytes).digest('hex'))
      .toBe('5ded7dea9830cbba0d9597564a000742deac2b9c0117b18a2426e6d2b6d04052');
    for (const c of fixture.replays) {
      const values = Buffer.alloc(8 * c.returns.length);
      c.returns.forEach((r, i) => values.writeDoubleLE(r, i * 8));
      expect(createHash('sha256').update(values).digest('hex')).toBe(c.returns_sha256);
    }
  });

  for (const c of fixture.replays) {
    it(c.name, () => {
      const data = [...c.returns];
      const order = [...c.order];
      const result = nq.pathSensitivity(data, order);
      expect(nq.pathSensitivity(data, order)).toEqual(result);
      expect(data).toEqual(c.returns);
      expect(order).toEqual(c.order);
      expect(result.changedMetrics).toEqual(c.changed_metrics.map(camel));
      expect(Object.keys(result.deltas)).toEqual(metrics);
      for (const side of ['before', 'after'] as const) {
        const summary = result[side];
        const episode = c[side].deepest;
        expect(summary.longestUnderwater).toBe(c[side].longest_underwater);
        expect(summary.deepest).toEqual({
          peakIndex: episode.peak_index, troughIndex: episode.trough_index,
          recoveryIndex: episode.recovery_index, recoveryPeriods: episode.recovery_periods,
          open: episode.open, depth: expect.closeTo(episode.depth, 12),
        });
        const values = side === 'before' ? data : order.map(i => data[i]);
        expect(Object.keys(summary.metrics)).toEqual(metrics);
        for (const key of metrics) {
          expect(summary.metrics[key]).toBe(nq[key](values));
          expect(result.deltas[key]).toBe(result.after.metrics[key] - result.before.metrics[key]);
        }
      }
    });
  }

  it('replays all 114 pair-boundary rebound placements', () => {
    const data = fixture.replays[0].returns;
    const move = fixture.placements;
    for (let k = 0; k < move.count; k++) {
      const order = data.map((_, i) => i);
      order.splice(move.first + k * move.step, 0, ...order.splice(move.source, 1));
      const result = nq.pathSensitivity(data, order);
      expect(result.changedMetrics).toEqual([]);
      expect(result.after.deepest?.depth).toBeCloseTo(-0.03, 12);
      expect(result.after.deepest?.recoveryPeriods).toBe(1 + 2 * k);
      expect(result.after.longestUnderwater).toBe(1 + 2 * k);
    }
  });

  it('checks every legal peak-trough pair on all 243 short paths', () => {
    for (let code = 0; code < 3 ** 5; code++) {
      const data = Array.from({ length: 5 }, (_, i) => (Math.floor(code / 3 ** i) % 3 - 1) / 8);
      const wealth = [1];
      for (const r of data) wealth.push(wealth[wealth.length - 1] * (1 + r));
      let expected = 0;
      for (let j = 1; j < wealth.length; j++) {
        for (let i = 0; i <= j; i++) expected = Math.min(expected, wealth[j] / wealth[i] - 1);
      }
      expect(nq.maxDrawdown(data)).toBe(expected);
      if (data.includes(0.125) && data.includes(-0.125)) {
        const path = nq.pathSensitivity(data, [0, 1, 2, 3, 4]).before;
        expect(path.deepest?.depth).toBe(expected);
      }
    }
  });

  it('observes changes between calls without retaining either input', () => {
    const data = [-0.5, 1, -0.5, 1];
    const order = [0, 1, 2, 3];
    const first = nq.pathSensitivity(data, order);
    data[0] = -0.25;
    order.splice(0, 2, 1, 0);
    const second = nq.pathSensitivity(data, order);
    expect(first.before.metrics.comp).toBe(0);
    expect(second.before.metrics.comp).toBe(0.5);
    expect(second.after.deepest?.peakIndex).toBe(0);
  });

  it('rejects missing, malformed and nonfinite inputs', () => {
    const data = [-0.5, 1, -0.5, 1];
    const identity = [0, 1, 2, 3];
    for (const order of fixture.invalid_orders) {
      expect(() => nq.pathSensitivity(data, order as number[])).toThrow(nq.MetricsError);
    }
    for (const r of [NaN, Infinity, -Infinity, -1, -1.1]) {
      expect(() => nq.pathSensitivity([r, 1, -0.5, 1], identity)).toThrow(nq.MetricsError);
    }
    for (const x of [[0.01, 0.02, 0.03, 0.04], [1e308, 1e308, -0.1, 0.1], Array(4).fill(-0.99999)]) {
      expect(() => nq.pathSensitivity(x, identity)).toThrow(nq.MetricsError);
    }
    expect(() => nq.pathSensitivity([], [])).toThrow(nq.EmptySeriesError);
    expect(() => nq.pathSensitivity([1, -0.5, 1], [0, 1, 2])).toThrow(nq.InsufficientDataError);
    expect(() => nq.pathSensitivity([null, 1, -0.5, 1] as unknown as number[], identity)).toThrow(TypeError);
    expect(() => nq.pathSensitivity(data, null as unknown as number[])).toThrow(TypeError);
  });

  it('preserves incompatible settings and refuses to compare', () => {
    const original = nq.getConfig();
    try {
      for (const options of [{ ddof: 0 }, { riskFreeRate: 0.01 }, { periodsPerYear: 12 }]) {
        const config = new nq.MetricsConfig(options);
        nq.setConfig(config);
        expect(() => nq.pathSensitivity([-0.5, 1, -0.5, 1], [0, 1, 2, 3])).toThrow(/settings/);
        expect(nq.getConfig()).toBe(config);
      }
    } finally {
      nq.setConfig(original);
    }
  });
});
