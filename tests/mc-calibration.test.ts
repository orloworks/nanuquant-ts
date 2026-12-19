/**
 * monteCarloCalibration: an oracle that re-derives every window from monteCarlo, statistical
 * checks on calibrated and miscalibrated series, edges, and parity with Python nanuquant.
 * Fixtures: tests/fixtures/generate-mccal.py.
 */

import { describe, expect, it } from 'vitest';
import { monteCarlo, monteCarloCalibration, walkForwardWindows } from '../src';
import { InsufficientDataError, MetricsError } from '../src/exceptions';
import { splitmix64, toSeed, Xoshiro128 } from '../src/stats/rng';
import { assertArrayClose, assertClose, loadExpected, loadInputs, TOLERANCES } from './helpers';

/** Normal draws by Box-Muller from a seeded xoshiro stream. */
function normals(n: number, mu: number, sigma: number, seed: number): number[] {
  const rng = new Xoshiro128(splitmix64(toSeed(seed), 0));
  const out: number[] = [];
  while (out.length < n) {
    const u = 1 - rng.nextDouble();
    const v = rng.nextDouble();
    out.push(mu + sigma * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v));
  }
  return out;
}

/** Linear (numpy default) quantile of an unsorted array. */
function q(values: number[], p: number): number {
  const s = [...values].sort((a, b) => a - b);
  const v = (s.length - 1) * p;
  const lo = Math.floor(v);
  const hi = Math.min(lo + 1, s.length - 1);
  return s[lo] + (s[hi] - s[lo]) * (v - lo);
}

describe('monteCarloCalibration', () => {
  const series = normals(300, 0.0004, 0.01, 7);

  it('matches every window re-derived from monteCarlo', () => {
    const opts = { train: 120, test: 40, step: 20, nSims: 200, seed: 5 };
    const c = monteCarloCalibration(series, opts);
    const windows = walkForwardWindows(series.length, opts);
    expect(c.windows).toEqual(windows);
    let in50 = 0;
    let in90 = 0;
    windows.forEach(([a, b, s, e], w) => {
      const sim = monteCarlo(series.slice(a, b), {
        nSims: 200,
        horizon: e - s,
        seed: splitmix64(toSeed(5), w),
      });
      const realized = series.slice(s, e).reduce((acc, r) => acc * Math.max(1 + r, 0), 1) - 1;
      const f = sim.finalReturns;
      const below = f.filter((x) => x < realized).length;
      const equal = f.filter((x) => x === realized).length;
      expect(c.realized[w]).toBe(realized);
      expect(c.pit[w]).toBe((below + 0.5 * equal) / 200);
      expect(c.blockLengths[w]).toBe(sim.blockLength);
      assertClose(c.simulatedMedian[w], q(f, 0.5), TOLERANCES.EXACT);
      if (q(f, 0.25) <= realized && realized <= q(f, 0.75)) in50++;
      if (q(f, 0.05) <= realized && realized <= q(f, 0.95)) in90++;
    });
    const m = windows.length;
    expect(c.coverage50).toBe(in50 / m);
    expect(c.coverage90).toBe(in90 / m);
    assertClose(c.meanPit, c.pit.reduce((s, p) => s + p, 0) / m, TOLERANCES.EXACT);
    // KS distance recomputed from the empirical CDF on a fine grid plus the jump points.
    const u = [...c.pit].sort((a, b) => a - b);
    let ks = 0;
    for (const x of [...u, ...Array.from({ length: 1001 }, (_, i) => i / 1000)]) {
      const atOrBelow = u.filter((p) => p <= x).length / m;
      const below = u.filter((p) => p < x).length / m;
      ks = Math.max(ks, Math.abs(atOrBelow - x), Math.abs(below - x));
    }
    assertClose(c.ksStatistic, ks, TOLERANCES.EXACT);
  });

  it('is close to nominal on iid data with iid resampling', () => {
    const iid = normals(60 * 50 + 250, 0.0003, 0.01, 11);
    const c = monteCarloCalibration(iid, { train: 250, test: 50, method: 'iid', nSims: 500 });
    expect(c.windows.length).toBe(60);
    // A bootstrap of a finite train sample runs a little narrow, so coverage sits just under 0.9.
    expect(c.coverage90).toBeGreaterThanOrEqual(0.75);
    expect(c.coverage50).toBeGreaterThan(0.3);
    expect(c.coverage50).toBeLessThan(0.7);
    expect(c.meanPit).toBeGreaterThan(0.4);
    expect(c.meanPit).toBeLessThan(0.6);
    expect(c.ksStatistic).toBeLessThan(0.25);
  });

  it('flags a regime that reverses after every train slice', () => {
    // Train slices rally, test slices fall: the simulation is far too optimistic.
    const regime: number[] = [];
    for (let k = 0; k < 20; k++) {
      regime.push(...normals(100, 0.004, 0.008, 100 + k), ...normals(25, -0.004, 0.008, 200 + k));
    }
    const c = monteCarloCalibration(regime.slice(0, 100 + 25), { train: 100, test: 25, nSims: 300 });
    const all = monteCarloCalibration(regime, { train: 100, test: 25, step: 125, nSims: 300 });
    expect(c.windows.length).toBe(1);
    expect(all.windows.length).toBe(20);
    expect(all.meanPit).toBeLessThan(0.2);
    expect(all.coverage90).toBeLessThan(0.5);
    expect(all.ksStatistic).toBeGreaterThan(0.5);
  });

  it('floors the realised return at ruin', () => {
    const x = [...normals(60, 0, 0.01, 3), 0.05, -1.4, 0.1];
    const c = monteCarloCalibration(x, { train: 60, test: 3, nSims: 50 });
    expect(c.realized).toEqual([-1]);
    expect(c.pit[0]).toBe(0);
  });

  it('counts ties at mid-rank and band edges as inside', () => {
    // A flat series: every simulated path equals the realised return exactly.
    const c = monteCarloCalibration(Array(60).fill(0.01), { train: 20, test: 10, nSims: 20 });
    expect(c.pit).toEqual(c.windows.map(() => 0.5));
    expect(c.coverage50).toBe(1);
    expect(c.coverage90).toBe(1);
  });

  it('drops NaN and counts windows over the remaining series', () => {
    const withNan = [...series.slice(0, 50), NaN, ...series.slice(50)];
    const opts = { train: 120, test: 40, nSims: 100 };
    expect(monteCarloCalibration(withNan, opts)).toEqual(monteCarloCalibration(series, opts));
  });

  it('anchors train at 0 in expanding mode', () => {
    const c = monteCarloCalibration(series, { train: 100, test: 50, mode: 'expanding', nSims: 100 });
    expect(c.windows.every(([a]) => a === 0)).toBe(true);
    expect(c.windows.map(([, b]) => b)).toEqual([100, 150, 200, 250]);
  });

  it('is deterministic in the seed', () => {
    const opts = { train: 120, test: 40, nSims: 100 };
    const a = monteCarloCalibration(series, { ...opts, seed: 1 });
    expect(monteCarloCalibration(series, { ...opts, seed: 1n })).toEqual(a);
    expect(monteCarloCalibration(series, { ...opts, seed: 2 }).pit).not.toEqual(a.pit);
  });

  it('throws when no window fits', () => {
    expect(() => monteCarloCalibration(series, { train: 280, test: 30 })).toThrow(
      /no walk-forward window fits/
    );
    expect(() => monteCarloCalibration(series, { train: 250, test: 30, embargo: 30 })).toThrow(
      InsufficientDataError
    );
  });

  it('passes window, simulation and data errors through', () => {
    expect(() => monteCarloCalibration(series, { train: 0, test: 10 })).toThrow(MetricsError);
    expect(() => monteCarloCalibration(series, { train: 10, test: 10 })).toThrow(
      InsufficientDataError
    );
    expect(() => monteCarloCalibration(series, { train: 100, test: 10, nSims: 0 })).toThrow(
      MetricsError
    );
    expect(() =>
      monteCarloCalibration(series, { train: 100, test: 10, method: 'nope' as never })
    ).toThrow(MetricsError);
    expect(() => monteCarloCalibration([...series, Infinity], { train: 100, test: 10 })).toThrow(
      MetricsError
    );
  });
});

interface CalFixture {
  name: string;
  returns: 'returns' | 'benchmark';
  options: Record<string, number | string>;
  windows: [number, number, number, number][];
  realized: number[];
  simulatedMedian: number[];
  pit: number[];
  blockLengths: number[];
  coverage50: number;
  coverage90: number;
  meanPit: number;
  ksStatistic: number;
}

describe('monteCarloCalibration parity with Python', () => {
  const fx = loadExpected<{ cases: CalFixture[] }>('mccal');
  const inputs = loadInputs();
  for (const k of fx.cases) {
    it(k.name, () => {
      const c = monteCarloCalibration(inputs[k.returns], k.options as never);
      expect(c.windows).toEqual(k.windows);
      assertArrayClose(c.realized, k.realized, TOLERANCES.EXACT);
      expect(c.pit).toEqual(k.pit);
      expect(c.coverage50).toBe(k.coverage50);
      expect(c.coverage90).toBe(k.coverage90);
      assertClose(c.meanPit, k.meanPit, TOLERANCES.EXACT);
      assertClose(c.ksStatistic, k.ksStatistic, TOLERANCES.EXACT);
      assertArrayClose(c.simulatedMedian, k.simulatedMedian, TOLERANCES.TIGHT);
      assertArrayClose(c.blockLengths, k.blockLengths, TOLERANCES.TIGHT);
    });
  }
});
