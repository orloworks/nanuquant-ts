/**
 * Resampling: the RNG and index draws must match Python nanuquant bit for bit; statistics
 * to float tolerance; p-values and counts exactly (they count the same draws).
 * Fixtures: tests/fixtures/generate-resampling.py.
 */

import { afterEach, describe, expect, it } from 'vitest';
import {
  bootstrapMeanDifference,
  monteCarlo,
  optimalBlockLength,
  pathPermutationDrawdown,
  realityCheck,
  romanoWolf,
  sliceGrowthBootstrap,
  spaTest,
} from '../src';
import {
  BenchmarkMismatchError,
  EmptySeriesError,
  InsufficientDataError,
  MetricsError,
} from '../src/exceptions';
import { RESAMPLING_INTERNALS, resampleIndices } from '../src/core/resampling';
import type { ResampleMethod } from '../src/core/resampling';
import { splitmix64, toSeed, Xoshiro128 } from '../src/stats/rng';
import { assertArrayClose, assertClose, loadExpected, TOLERANCES } from './helpers';

type Num = number | null;
interface Fixture {
  inputs: Record<string, Num[] | Num[][]>;
  rng: {
    seed: string;
    splitmix64: string[];
    state: number[];
    next: number[];
    doubles: number[];
    nextInt: Record<string, number[]>;
    shuffle: number[];
  }[];
  indices: {
    nStreams: number;
    length: number;
    pool: number;
    method: ResampleMethod;
    block: number;
    seed: string;
    first: number;
    indices: number[];
  }[];
  functions: {
    optimalBlockLength: Record<string, { stationary: number; circular: number }>;
    bootstrapMeanDifference: { options: Record<string, never>; result: Record<string, number> }[];
    sliceGrowthBootstrap: { options: Record<string, never>; result: Record<string, number> }[];
    pathPermutationDrawdown: { options: Record<string, never>; result: Record<string, number> }[];
    multiple: {
      input: string;
      options: { nResamples?: number; blockLength?: number; seed?: string };
      realityCheck: Record<string, number>;
      spaTest: Record<string, number>;
      romanoWolf: { p_values: number[]; statistics: number[]; n_resamples: number; block_length: number };
    }[];
    monteCarlo: {
      input: string;
      options: Record<string, never>;
      result: {
        final_returns: number[];
        max_drawdowns: number[];
        max_drawdown_durations: number[];
        return_to_vol: number[];
        bands: Record<string, number[]>;
        paths: number[][] | null;
        block_length: number;
      };
    }[];
  };
}

const fx = loadExpected<Fixture>('resampling');
const nanOf = (v: Num): number => (v === null ? NaN : v);
const series = (name: string): number[] => (fx.inputs[name] as Num[]).map(nanOf);
const matrix = (name: string): number[][] => (fx.inputs[name] as Num[][]).map((r) => r.map(nanOf));
const R = series('R');
const B = series('B');
const CANDIDATES = matrix('CANDIDATES');
const MULTI = matrix('MULTI');
const seedOf = (s: string): bigint => BigInt.asUintN(64, BigInt(s));

/** Deterministic N(mu, sigma) draws (Box-Muller on xoshiro128**). */
function normals(seed: number, count: number, mu = 0, sigma = 1): number[] {
  const g = new Xoshiro128(toSeed(seed));
  const out: number[] = [];
  while (out.length < count) {
    const u = 1 - g.nextDouble();
    const v = g.nextDouble();
    const r = Math.sqrt(-2 * Math.log(u));
    out.push(mu + sigma * r * Math.cos(2 * Math.PI * v), mu + sigma * r * Math.sin(2 * Math.PI * v));
  }
  return out.slice(0, count);
}

const normalMatrix = (seed: number, k: number, n: number): number[][] =>
  Array.from({ length: k }, (_, j) => normals(seed * 1000 + j, n));

afterEach(() => {
  RESAMPLING_INTERNALS.chunkElements = 1 << 22;
});

// --- RNG --------------------------------------------------------------------------------------

describe('xoshiro128** and splitmix64', () => {
  it('core matches the C reference from state [1, 2, 3, 4]', () => {
    // Python's test vector, from the reference C code.
    const g = new Xoshiro128(0n);
    Object.assign(g, { s0: 1, s1: 2, s2: 3, s3: 4 });
    const got = Array.from({ length: 8 }, () => g.next());
    expect(got).toEqual([11520, 0, 5927040, 70819200, 2031721883, 1637235492, 1287239034, 3734860849]);
  });

  it('seeding chain matches the documented vectors', () => {
    const signed = [0, 1, 2].map((i) => BigInt.asIntN(64, splitmix64(42n, i)));
    expect(signed).toEqual([-4767286540954276203n, 2949826092126892291n, 5139283748462763858n]);
    const g = new Xoshiro128(splitmix64(42n, 0));
    expect(g.state).toEqual([1695576580, 1474427578, 4273094741, 4104900931]);
    expect([g.next(), g.next()]).toEqual([1552505907, 4113083374]);
  });

  it('draws match the documented vectors', () => {
    const fresh = (): Xoshiro128 => new Xoshiro128(splitmix64(42n, 0));
    const g = fresh();
    expect(Array.from({ length: 5 }, () => g.nextDouble())).toEqual([
      0.36147095231452464, 0.9293785172014063, 0.5228126922545738, 0.5430975321621496,
      0.19724951029473814,
    ]);
    const ints = (bound: number): number[] => {
      const h = fresh();
      return Array.from({ length: 5 }, () => h.nextInt(bound));
    };
    expect(ints(10)).toEqual([7, 4, 7, 1, 2]);
    expect(ints(16)).toEqual([3, 14, 5, 1, 0]);
    expect(ints(1000000007)).toEqual([552505900, 113083346, 991650336, 245463378, 109436487]);
    expect(ints(1073741825)).toEqual([478764082, 891857899, 770424882, 97979742, 961952858]);
    expect(ints(2 ** 31 + 1)).toEqual([1965599725, 1844166708, 97979743, 961952859, 185102481]);
    const items = Array.from({ length: 10 }, (_, i) => i);
    fresh().shuffle(items);
    expect(items).toEqual([8, 0, 1, 6, 3, 4, 2, 5, 9, 7]);
  });

  it.each(fx.rng.map((c) => [c.seed, c]))('seed %s matches Python exactly', (_, c) => {
    const seed = seedOf(c.seed);
    expect([0, 1, 2, 3].map((i) => splitmix64(seed, i).toString())).toEqual(c.splitmix64);
    let g = new Xoshiro128(seed);
    expect(g.state).toEqual(c.state);
    expect(Array.from({ length: 50 }, () => g.next())).toEqual(c.next);
    g = new Xoshiro128(seed);
    expect(Array.from({ length: 50 }, () => g.nextDouble())).toEqual(c.doubles);
    for (const [bound, want] of Object.entries(c.nextInt)) {
      g = new Xoshiro128(seed);
      expect(Array.from({ length: 20 }, () => g.nextInt(Number(bound)))).toEqual(want);
    }
    const items = Array.from({ length: 20 }, (_, i) => i);
    new Xoshiro128(seed).shuffle(items);
    expect(items).toEqual(c.shuffle);
  });

  it('seeds: safe integers or bigints, reduced mod 2^64', () => {
    expect(toSeed(-1)).toBe(2n ** 64n - 1n);
    expect(toSeed(2n ** 64n + 5n)).toBe(5n);
    expect(toSeed(Number.MAX_SAFE_INTEGER)).toBe(2n ** 53n - 1n);
    for (const bad of [1.5, 2 ** 53, NaN, true, '3', null, undefined]) {
      expect(() => toSeed(bad)).toThrow(TypeError);
    }
  });

  it('nextInt rejects bounds outside [1, 2^32)', () => {
    const g = new Xoshiro128(1n);
    for (const bad of [0, -1, 2 ** 32, 1.5, NaN]) expect(() => g.nextInt(bad)).toThrow(MetricsError);
    expect(g.nextInt(1)).toBe(0);
    expect(g.nextInt(2 ** 32 - 1)).toBeLessThan(2 ** 32 - 1);
  });
});

// --- index draws ------------------------------------------------------------------------------

describe('resample indices', () => {
  it.each(fx.indices.map((c) => [`${c.method} L=${c.block} seed=${c.seed} first=${c.first}`, c]))(
    '%s matches Python exactly',
    (_, c) => {
      const got = resampleIndices(c.nStreams, c.length, c.pool, c.method, c.block, seedOf(c.seed), c.first);
      expect(Array.from(got)).toEqual(c.indices);
    }
  );

  it('stationary blocks have mean length L', () => {
    for (const size of [3, 10]) {
      const idx = resampleIndices(200, 1000, 100_000, 'stationary', size, 1n);
      let starts = 0;
      for (let i = 0; i < idx.length; i++) {
        if (i % 1000 === 0 || idx[i] !== (idx[i - 1] + 1) % 100_000) starts++;
      }
      expect(idx.length / starts).toBeGreaterThan(size * 0.97);
      expect(idx.length / starts).toBeLessThan(size * 1.03);
    }
  });

  it.each([['circular'], ['stationary']] as [ResampleMethod][])('%s blocks wrap around', (method) => {
    const counts = new Array<number>(50).fill(0);
    for (const i of resampleIndices(4000, 50, 50, method, 7, 3n)) counts[i]++;
    for (const c of counts) expect(Math.abs(c / 4000 - 1)).toBeLessThan(0.1);
  });
});

// --- statistics against Python ------------------------------------------------------------------

describe('statistics match Python', () => {
  it('optimalBlockLength', () => {
    for (const [name, want] of Object.entries(fx.functions.optimalBlockLength)) {
      const got = optimalBlockLength(series(name));
      assertClose(got.stationary, want.stationary, TOLERANCES.TIGHT, name);
      assertClose(got.circular, want.circular, TOLERANCES.TIGHT, name);
    }
  });

  it('bootstrapMeanDifference', () => {
    for (const { options, result } of fx.functions.bootstrapMeanDifference) {
      const got = bootstrapMeanDifference(R, B, options);
      expect(got.pValue).toBe(result.p_value);
      expect(got.n).toBe(result.n);
      assertClose(got.meanDifference, result.mean_difference);
      assertClose(got.annualizedDifference, result.annualised_difference);
      assertClose(got.ciLower, result.ci_lower);
      assertClose(got.ciUpper, result.ci_upper);
      assertClose(got.blockLength, result.block_length);
    }
  });

  it('sliceGrowthBootstrap and pathPermutationDrawdown', () => {
    const growths = series('GROWTHS');
    const lengths = series('LENGTHS');
    for (const { options, result } of fx.functions.sliceGrowthBootstrap) {
      const got = sliceGrowthBootstrap(growths, lengths, options);
      expect(got.pValue).toBe(result.p_value);
      expect(got.nResamples).toBe(result.n_resamples);
      assertClose(got.growth, result.growth);
      assertClose(got.ciLower, result.ci_lower);
      assertClose(got.ciUpper, result.ci_upper);
    }
    for (const { options, result } of fx.functions.pathPermutationDrawdown) {
      const got = pathPermutationDrawdown(growths, lengths, options);
      expect(got.pValue).toBe(result.p_value);
      expect(got.nPermutations).toBe(result.n_permutations);
      assertClose(got.maxDrawdown, result.max_drawdown);
    }
  });

  it.each(fx.functions.multiple.map((c, i) => [`${c.input} #${i}`, c]))(
    'realityCheck, spaTest, romanoWolf on %s',
    (_, c) => {
      const x = matrix(c.input);
      const options = { ...c.options, seed: c.options.seed === undefined ? undefined : BigInt(c.options.seed) };
      const rc = realityCheck(x, options);
      expect(rc.pValue).toBe(c.realityCheck.p_value);
      assertClose(rc.statistic, c.realityCheck.statistic);
      assertClose(rc.blockLength, c.realityCheck.block_length);
      const spa = spaTest(x, options);
      expect([spa.pLower, spa.pValue, spa.pUpper]).toEqual([
        c.spaTest.p_lower,
        c.spaTest.p_value,
        c.spaTest.p_upper,
      ]);
      assertClose(spa.statistic, c.spaTest.statistic);
      const rw = romanoWolf(x, options);
      expect(rw.pValues).toEqual(c.romanoWolf.p_values);
      assertArrayClose(rw.statistics, c.romanoWolf.statistics);
      expect(rw.nResamples).toBe(c.romanoWolf.n_resamples);
    }
  );

  it.each(fx.functions.monteCarlo.map((c, i) => [`${c.input} #${i}`, c]))('monteCarlo on %s', (_, c) => {
    const got = monteCarlo(series(c.input), c.options);
    const want = c.result;
    assertArrayClose(got.finalReturns, want.final_returns);
    assertArrayClose(got.maxDrawdowns, want.max_drawdowns);
    expect(got.maxDrawdownDurations).toEqual(want.max_drawdown_durations);
    assertArrayClose(got.returnToVol, want.return_to_vol);
    assertClose(got.blockLength, want.block_length);
    expect(Object.keys(got.bands)).toEqual(Object.keys(want.bands));
    for (const [name, band] of Object.entries(want.bands)) assertArrayClose(got.bands[name], band);
    if (want.paths === null) expect(got.paths).toBeNull();
    else want.paths.forEach((row, s) => assertArrayClose(got.paths![s], row));
  });
});

// --- the papers, written out --------------------------------------------------------------------

/** White's RC, Hansen's SPA and the Romano-Wolf StepM by loops, on the library's draws. */
function naiveMultiple(x: number[][], nResamples: number, block: number, seed: number) {
  const k = x.length;
  const n = x[0].length;
  const idx = resampleIndices(nResamples, n, n, 'stationary', block, toSeed(seed));
  const mean = x.map((row) => row.reduce((a, b) => a + b, 0) / n);
  const q = 1 / block;
  const omega = x.map((row, j) => {
    const e = row.map((v) => v - mean[j]);
    let total = 0;
    for (let i = 0; i < n; i++) {
      let g = 0;
      for (let t = 0; t < n - i; t++) g += e[t] * e[t + i];
      const kappa = ((n - i) / n) * (1 - q) ** i + (i / n) * (1 - q) ** (n - i);
      total += (i === 0 ? 1 : 2 * kappa) * (g / n);
    }
    return Math.sqrt(total);
  });
  const star = Array.from({ length: nResamples }, (_, b) =>
    x.map((row) => {
      let s = 0;
      for (let t = 0; t < n; t++) s += row[idx[b * n + t]];
      return s / n;
    })
  );
  const rootN = Math.sqrt(n);
  const p = (count: number): number => (1 + count) / (nResamples + 1);
  const v = Math.max(...mean.map((m) => rootN * m));
  const rc = p(star.filter((s) => Math.max(...s.map((m, j) => rootN * (m - mean[j]))) >= v).length);
  const tObs = Math.max(Math.max(...mean.map((m, j) => (rootN * m) / omega[j])), 0);
  const threshold = omega.map((w) => -Math.sqrt(((w * w) / n) * 2 * Math.log(Math.log(n))));
  const centres = [
    mean.map((m) => Math.max(m, 0)),
    mean.map((m, j) => (m >= threshold[j] ? m : 0)),
    mean,
  ];
  const spa = centres.map((g) =>
    p(
      star.filter(
        (s) => Math.max(Math.max(...s.map((m, j) => (rootN * (m - g[j])) / omega[j])), 0) >= tObs
      ).length
    )
  );
  const stats = mean.map((m, j) => (rootN * m) / omega[j]);
  const theta = star.map((s) => s.map((m, j) => (rootN * (m - mean[j])) / omega[j]));
  const order = stats.map((_, j) => j).sort((a, b) => stats[b] - stats[a]);
  const adjusted = new Array<number>(k);
  let running = 0;
  order.forEach((j, step) => {
    const remaining = order.slice(step);
    const count = theta.filter((t) => Math.max(...remaining.map((i) => t[i])) >= stats[j]).length;
    running = Math.max(running, p(count));
    adjusted[j] = running;
  });
  return { rc, v, spa, tObs, adjusted, stats };
}

describe('multiple testing matches the papers', () => {
  const mixed = normalMatrix(4, 5, 120).map((row, j) => row.map((v) => v + [0.3, 0, -0.2, 0.1, -1][j]));
  it.each([
    ['shifted', MULTI, 5, 42],
    ['auto block', CANDIDATES, undefined, 7],
    ['mixed', mixed, 2.5, 3],
  ] as [string, number[][], number | undefined, number][])('%s', (_, x, block, seed) => {
    const options = { nResamples: 300, blockLength: block, seed };
    const rc = realityCheck(x, options);
    const spa = spaTest(x, options);
    const rw = romanoWolf(x, options);
    if (block === undefined) {
      const want = x.reduce((a, row) => a + optimalBlockLength(row).stationary, 0) / x.length;
      assertClose(rc.blockLength, want, TOLERANCES.EXACT);
    }
    expect(spa.blockLength).toBe(rc.blockLength);
    expect(rw.blockLength).toBe(rc.blockLength);
    const want = naiveMultiple(x, 300, rc.blockLength, seed);
    assertClose(rc.statistic, want.v, TOLERANCES.EXACT);
    expect(rc.pValue).toBe(want.rc);
    // The FFT long-run variance against the O(n^2) sum.
    assertClose(spa.statistic, want.tObs, { rtol: 1e-10, atol: 1e-15 });
    expect([spa.pLower, spa.pValue, spa.pUpper]).toEqual(want.spa);
    assertArrayClose(rw.statistics, want.stats, TOLERANCES.EXACT);
    expect(rw.pValues).toEqual(want.adjusted);
    expect(spa.pLower).toBeLessThanOrEqual(spa.pValue);
    expect(spa.pValue).toBeLessThanOrEqual(spa.pUpper);
    if (Math.max(...want.stats) > 0) expect(Math.min(...rw.pValues)).toBe(spa.pUpper);
  });
});

// --- size, power, robustness ------------------------------------------------------------------

describe('size under the null', () => {
  // i.i.d. N(0, 1): every mean sits on the boundary of the null. Over 200 replications the 5%
  // rejections are Binomial(200, 0.05), within [2, 21] with 99.9% probability, and p <= 0.5
  // is Binomial(200, 0.5), within [76, 124].
  it.each([
    ['realityCheck', (x: number[][], seed: number) => realityCheck(x, { nResamples: 199, blockLength: 1, seed }).pValue],
    ['spaTest', (x: number[][], seed: number) => spaTest(x, { nResamples: 199, blockLength: 1, seed }).pValue],
    [
      'romanoWolf FWER',
      (x: number[][], seed: number) => Math.min(...romanoWolf(x, { nResamples: 199, blockLength: 1, seed }).pValues),
    ],
    [
      'bootstrapMeanDifference',
      (x: number[][], seed: number) =>
        bootstrapMeanDifference(x[0], x[1], { nResamples: 199, blockLength: 1, seed }).pValue,
    ],
  ] as [string, (x: number[][], seed: number) => number][])('%s', (_, test) => {
    let at5 = 0;
    let belowHalf = 0;
    for (let rep = 0; rep < 200; rep++) {
      const p = test(normalMatrix(1000 + rep, 4, 120), rep);
      if (p <= 0.05) at5++;
      if (p <= 0.5) belowHalf++;
    }
    expect(at5).toBeGreaterThanOrEqual(2);
    expect(at5).toBeLessThanOrEqual(21);
    expect(belowHalf).toBeGreaterThanOrEqual(76);
    expect(belowHalf).toBeLessThanOrEqual(124);
  });
});

describe('power and robustness', () => {
  it('finds one clear edge among five', () => {
    const x = normalMatrix(8, 5, 1000);
    x[2] = x[2].map((v) => v + 0.2);
    expect(realityCheck(x).pValue).toBeLessThan(0.05);
    expect(spaTest(x).pValue).toBeLessThan(0.05);
    const rw = romanoWolf(x).pValues;
    expect(rw[2]).toBeLessThan(0.05);
    expect(Math.min(...rw.filter((_, i) => i !== 2))).toBeGreaterThan(0.05);
  });

  it('SPA is not dragged down by poor candidates; the Reality Check is', () => {
    const x = normalMatrix(21, 30, 300).map((row, j) => row.map((v) => v + (j === 0 ? 0.17 : -0.5)));
    const options = { nResamples: 499, blockLength: 2 };
    const alone = spaTest([x[0]], options);
    const crowded = spaTest(x, options);
    // Same draws for the good candidate alone and with 29 bad ones: the consistent p-value
    // holds, while the upper (RC-style) one and the Reality Check go from 0.044 to near 0.5.
    expect(alone.pValue).toBeLessThan(0.05);
    expect(Math.abs(crowded.pValue - alone.pValue)).toBeLessThanOrEqual(0.01);
    expect(crowded.pUpper - alone.pUpper).toBeGreaterThan(0.3);
    expect(realityCheck([x[0]], options).pValue).toBeLessThan(0.05);
    expect(realityCheck(x, options).pValue).toBeGreaterThan(0.4);
    // Every mean below zero: the floored statistic is 0 and nothing is significant.
    expect(spaTest(x.slice(1), { nResamples: 99 }).pValue).toBe(1);
  });

  it('bootstrapMeanDifference detects an edge', () => {
    const base = normals(3, 250, 0, 0.01);
    const edge = normals(4, 250, 0.004, 0.01);
    const better = base.map((v, i) => v + edge[i]);
    const res = bootstrapMeanDifference(better, base, { nResamples: 999 });
    expect(res.pValue).toBeLessThan(0.05);
    expect(res.ciLower).toBeGreaterThan(0);
  });

  it('pathPermutationDrawdown flags a suspiciously smooth order', () => {
    const lengths = new Array<number>(16).fill(63);
    expect(pathPermutationDrawdown(Array.from({ length: 16 }, (_, i) => (i % 2 ? -0.25 : 0.3)), lengths).pValue).toBeLessThan(0.05);
    const bunched = [...new Array<number>(8).fill(-0.25), ...new Array<number>(8).fill(0.3)];
    expect(pathPermutationDrawdown(bunched, lengths).pValue).toBe(1);
    const flat = pathPermutationDrawdown([0.2, 0.1, 0.3], [63, 63, 63]);
    expect([flat.pValue, flat.maxDrawdown]).toEqual([1, 0]);
  });

  it('sliceGrowthBootstrap separates good and bad chains', () => {
    expect(sliceGrowthBootstrap([0.15, 0.12, 0.18, 0.1, 0.2, 0.14, 0.15, 0.12, 0.18, 0.1, 0.2, 0.14], new Array(12).fill(63)).pValue).toBeLessThan(0.01);
    expect(sliceGrowthBootstrap([-0.1, 0.05, -0.08, 0.02], [63, 63, 63, 63]).pValue).toBeGreaterThan(0.5);
    expect(sliceGrowthBootstrap([0.2, -0.1], [200, 10], { nResamples: 9 }).growth).toBeGreaterThan(0.15);
    const constant = sliceGrowthBootstrap([0.5, 0.5, 0.5, 0.5], [63, 63, 63, 63], { nResamples: 99 });
    assertClose(constant.pValue, 0.01, TOLERANCES.EXACT);
    assertClose(constant.ciLower, 0.5, TOLERANCES.EXACT);
    assertClose(constant.ciUpper, 0.5, TOLERANCES.EXACT);
  });
});

// --- Monte Carlo ------------------------------------------------------------------------------

describe('monteCarlo', () => {
  it('bands are monotone across percentiles and start at zero', () => {
    const x = normals(5, 500, 0.0005, 0.01);
    const res = monteCarlo(x, { nSims: 4000, horizon: 252, method: 'iid' });
    const names = ['p5', 'p25', 'p50', 'p75', 'p95'];
    expect(Object.keys(res.bands)).toEqual(['day', ...names]);
    for (let d = 0; d <= 252; d++) {
      for (let i = 1; i < names.length; i++) {
        expect(res.bands[names[i]][d]).toBeGreaterThanOrEqual(res.bands[names[i - 1]][d]);
      }
    }
    for (const name of names) expect(res.bands[name][0]).toBe(0);
    const sorted = [...res.finalReturns].sort((a, b) => a - b);
    assertClose(res.bands.p50[252], (sorted[1999] + sorted[2000]) / 2, TOLERANCES.EXACT);
  });

  it('ruin is absorbing at -1', () => {
    const x = [0.05, 0.02, -1.5, 0.03, 0.04, -0.01];
    const res = monteCarlo(x, { nSims: 200, horizon: 12, method: 'iid', returnPaths: true });
    const idx = resampleIndices(200, 12, 6, 'iid', 1, 42n);
    let ruined = 0;
    for (let s = 0; s < 200; s++) {
      let hit = false;
      for (let t = 0; t < 12; t++) {
        hit ||= idx[s * 12 + t] === 2;
        if (hit) expect(res.paths![s][t + 1]).toBe(-1);
        else expect(res.paths![s][t + 1]).toBeGreaterThan(-1);
      }
      if (hit) {
        ruined++;
        expect(res.maxDrawdowns[s]).toBe(-1);
        expect(res.finalReturns[s]).toBe(-1);
      }
    }
    expect(ruined).toBeGreaterThan(0);
    expect(ruined).toBeLessThan(200);
  });

  it('paths, drawdowns and durations follow the draws', () => {
    const up = monteCarlo([0.01, 0.02, 0.005, 0.01, 0.02, 0.005], { nSims: 20, method: 'iid' });
    expect(up.maxDrawdowns).toEqual(new Array(20).fill(0));
    expect(up.maxDrawdownDurations).toEqual(new Array(20).fill(0));
    const down = monteCarlo(new Array(10).fill(0).map((_, i) => (i % 2 ? -0.02 : -0.01)), { nSims: 20, method: 'iid' });
    assertArrayClose(down.maxDrawdowns, down.finalReturns, TOLERANCES.EXACT);
    expect(down.maxDrawdownDurations).toEqual(new Array(20).fill(10));
    for (const r of down.returnToVol) expect(r).toBeLessThan(0);
    expect(monteCarlo(R, { nSims: 5, horizon: 1, method: 'iid' }).returnToVol).toEqual([0, 0, 0, 0, 0]);
    for (const value of [0.5, 0]) {
      const flat = monteCarlo(new Array(20).fill(value), { nSims: 5, horizon: 4 });
      expect(flat.blockLength).toBe(1);
      expect(flat.finalReturns).toEqual(new Array(5).fill((1 + value) ** 4 - 1));
      expect(flat.returnToVol).toEqual([0, 0, 0, 0, 0]);
    }
  });

  it('is reproducible, seed-dependent and drops NaN', () => {
    const a = monteCarlo(R, { nSims: 10, seed: 5 }).finalReturns;
    expect(monteCarlo(R, { nSims: 10, seed: 5 }).finalReturns).toEqual(a);
    expect(monteCarlo(R, { nSims: 10, seed: 6 }).finalReturns).not.toEqual(a);
    expect(monteCarlo([NaN, ...R, NaN], { nSims: 10 }).finalReturns).toEqual(monteCarlo(R, { nSims: 10 }).finalReturns);
  });

  it('band names follow Python %g formatting', () => {
    const names = (percentiles: number[]) => Object.keys(monteCarlo(R, { nSims: 4, percentiles }).bands);
    expect(names([0, 100])).toEqual(['day', 'p0', 'p100']);
    expect(names([2.5, 0.00001, 12.3456789, 0.0001])).toEqual(['day', 'p2.5', 'p1e-05', 'p12.3457', 'p0.0001']);
    expect(() => monteCarlo(R, { nSims: 4, percentiles: [5, 5.0, 50] })).toThrow(/distinct/);
    expect(() => monteCarlo(R, { nSims: 4, percentiles: [12.3456789, 12.34568] })).toThrow(/distinct/);
    for (const bad of [[5, 101], [-1], [NaN]]) {
      expect(() => monteCarlo(R, { nSims: 4, percentiles: bad })).toThrow(/within \[0, 100\]/);
    }
  });

  it('validates its inputs', () => {
    expect(() => monteCarlo(R, { method: 'sign' as ResampleMethod })).toThrow(MetricsError);
    expect(() => monteCarlo(R, { nSims: 0 })).toThrow(MetricsError);
    expect(() => monteCarlo(R, { horizon: 0 })).toThrow(MetricsError);
    expect(() => monteCarlo(R, { periodsPerYear: 0 })).toThrow(/periodsPerYear/);
    expect(() => monteCarlo([])).toThrow(EmptySeriesError);
    expect(() => monteCarlo(R.slice(0, 10))).toThrow(InsufficientDataError);
    expect(monteCarlo(R.slice(0, 3), { nSims: 5, method: 'iid' }).blockLength).toBe(1);
    expect(() => monteCarlo([0.01, Infinity, ...R])).toThrow(/must be finite/);
    for (const horizon of [2.5, true, '10']) {
      expect(() => monteCarlo(R, { nSims: 4, horizon: horizon as number })).toThrow(/horizon must be an int/);
    }
    expect(() => monteCarlo(R, { nSims: 4.5 })).toThrow(TypeError);
    expect(() => monteCarlo(R, { nSims: 4, blockLength: true as unknown as number })).toThrow(TypeError);
    expect(() => monteCarlo(R, { nSims: 4, blockLength: 0 })).toThrow(MetricsError);
    expect(monteCarlo(R, { nSims: 3, horizon: 5 }).paths).toBeNull();
  });
});

// --- edges, seeds, chunking -------------------------------------------------------------------

describe('edges', () => {
  it('optimalBlockLength', () => {
    expect(optimalBlockLength(new Array(30).fill(0.5))).toEqual({ stationary: 1, circular: 1 });
    expect(optimalBlockLength(new Array(30).fill(0))).toEqual({ stationary: 1, circular: 1 });
    expect(optimalBlockLength([NaN, ...B, NaN])).toEqual(optimalBlockLength(B));
    expect(() => optimalBlockLength(R.slice(0, 10))).toThrow(InsufficientDataError);
    expect(() => optimalBlockLength([...R.slice(0, 20), Infinity])).toThrow(/must be finite/);
    optimalBlockLength(R.slice(0, 11));
  });

  it('optimalBlockLength grows with persistence', () => {
    const lengths = [0, 0.5, 0.9].map((phi, i) => {
      const e = normals(11 + i, 2000, 0, 0.01);
      const x = [e[0]];
      for (let t = 1; t < e.length; t++) x.push(phi * x[t - 1] + e[t]);
      return optimalBlockLength(x).stationary;
    });
    expect(lengths[0]).toBeLessThan(lengths[1]);
    expect(lengths[1]).toBeLessThan(lengths[2]);
  });

  it('bootstrapMeanDifference', () => {
    expect(bootstrapMeanDifference([NaN, ...R, 0.01], [0, ...B, NaN], { nResamples: 50 })).toEqual(
      bootstrapMeanDifference(R, B, { nResamples: 50 })
    );
    expect(() => bootstrapMeanDifference(R, B.slice(1))).toThrow(BenchmarkMismatchError);
    expect(() => bootstrapMeanDifference(R.slice(0, 10), B.slice(0, 10))).toThrow(InsufficientDataError);
    expect(bootstrapMeanDifference(R.slice(0, 3), B.slice(0, 3), { blockLength: 2, nResamples: 9 }).n).toBe(3);
    expect(() => bootstrapMeanDifference([0.1], [0], { method: 'iid' })).toThrow(InsufficientDataError);
    expect(() => bootstrapMeanDifference(R, B, { method: 'bogus' as ResampleMethod })).toThrow(MetricsError);
    expect(() => bootstrapMeanDifference(R, B, { blockLength: 0 })).toThrow(MetricsError);
    expect(() => bootstrapMeanDifference(R, B, { nResamples: 0 })).toThrow(MetricsError);
    expect(() => bootstrapMeanDifference(R, B, { confidence: 1 })).toThrow(MetricsError);
    expect(() => bootstrapMeanDifference(R, B, { periodsPerYear: 0 })).toThrow(/periodsPerYear/);
    expect(() => bootstrapMeanDifference([Infinity, ...R], [0, ...B])).toThrow(/must be finite/);
    const zero = new Array<number>(40).fill(0);
    const sure = bootstrapMeanDifference(new Array(40).fill(0.5), zero, { nResamples: 99 });
    assertClose(sure.pValue, 0.01, TOLERANCES.EXACT);
    assertClose(sure.ciLower, 0.5, TOLERANCES.EXACT);
    assertClose(sure.ciUpper, 0.5, TOLERANCES.EXACT);
    expect(bootstrapMeanDifference(zero, zero, { nResamples: 99 }).pValue).toBe(1);
  });

  it('slice functions', () => {
    const fns = [
      (g: number[], l: number[], o = {}) => sliceGrowthBootstrap(g, l, o),
      (g: number[], l: number[], o = {}) => pathPermutationDrawdown(g, l, o),
    ];
    for (const fn of fns) {
      expect(() => fn([0.1], [63])).toThrow(InsufficientDataError);
      expect(() => fn([], [])).toThrow(InsufficientDataError);
      expect(() => fn([0.1, 0.2], [63])).toThrow(/must match/);
      expect(() => fn([0.1, 0.2], [63, 0])).toThrow(/at least 1/);
      expect(() => fn([0.1, NaN], [63, 63])).toThrow(/above -1/);
      expect(() => fn([0.1, -1], [63, 63])).toThrow(/above -1/);
      for (const lengths of [[63.9, 63], [63, NaN], [63, Infinity]]) {
        expect(() => fn([0.1, 0.2], lengths)).toThrow(/whole number/);
      }
    }
    expect(() => sliceGrowthBootstrap([0.1, 0.2], [63, 63], { nResamples: 0 })).toThrow(MetricsError);
    expect(() => pathPermutationDrawdown([0.1, 0.2], [63, 63], { nPermutations: 0 })).toThrow(MetricsError);
    expect(() => pathPermutationDrawdown([0.01, -0.02, 0.03], [21, 21, 21], { periodsPerYear: 0 })).toThrow(
      /periodsPerYear/
    );
    const g = [0.1, -0.2, 0.15, -0.05, 0.3];
    const l = [63, 63, 63, 63, 63];
    expect(sliceGrowthBootstrap(g, l, { seed: 1 })).toEqual(sliceGrowthBootstrap(g, l, { seed: 1 }));
    expect(sliceGrowthBootstrap(g, l, { seed: 1 }).pValue).not.toBe(sliceGrowthBootstrap(g, l, { seed: 2 }).pValue);
  });

  it('multiple testing', () => {
    const gappy = CANDIDATES.map((row) => row.slice());
    gappy[1][7] = NaN;
    const kept = CANDIDATES.map((row) => row.filter((_, t) => t !== 7));
    const withInf = CANDIDATES.map((row) => row.map((v) => (v > 0.01 ? Infinity : v)));
    for (const fn of [realityCheck, spaTest, romanoWolf]) {
      expect(fn(gappy, { nResamples: 50 })).toEqual(fn(kept, { nResamples: 50 }));
      expect(() => fn([R, B.slice(1)])).toThrow(/same length/);
      expect(() => fn(R as unknown as number[][])).toThrow(/2-D/);
      expect(() => fn([])).toThrow(/2-D/);
      expect(() => fn(CANDIDATES.map((r) => r.slice(0, 10)))).toThrow(InsufficientDataError);
      expect(() => fn(CANDIDATES.map((r) => r.slice(0, 2)), { blockLength: 1 })).toThrow(InsufficientDataError);
      expect(() => fn(CANDIDATES, { nResamples: 0 })).toThrow(MetricsError);
      expect(() => fn(withInf)).toThrow(/finite/);
      const once = fn(MULTI, { nResamples: 100, seed: 1 });
      expect(fn(MULTI, { nResamples: 100, seed: 1 })).toEqual(once);
      expect(fn(MULTI, { nResamples: 100, seed: 2 })).not.toEqual(once);
    }
    const withConstant = [...CANDIDATES, new Array(150).fill(0.5)];
    for (const fn of [spaTest, romanoWolf]) {
      expect(() => fn(withConstant)).toThrow(/candidates \[3\] have constant excess returns/);
    }
    assertClose(realityCheck(withConstant, { nResamples: 99 }).pValue, 0.01, TOLERANCES.EXACT);
    expect(realityCheck([new Array(50).fill(0), new Array(50).fill(0)], { nResamples: 99 }).pValue).toBe(1);
    const sparse = CANDIDATES.map((r) => r.slice(0, 12));
    sparse[0] = sparse[0].map((v, t) => (t % 2 === 0 ? NaN : v));
    sparse[1] = sparse[1].map((v, t) => (t % 2 === 1 ? NaN : v));
    const empty = CANDIDATES.map((r) => r.slice(0, 12));
    empty[2] = new Array(12).fill(NaN);
    for (const fn of [realityCheck, spaTest, romanoWolf]) {
      expect(() => fn(sparse, { blockLength: 1 })).toThrow(/after dropping 12 periods/);
      expect(() => fn(empty, { blockLength: 1 })).toThrow(/candidates \[2\] have no values/);
    }
  });

  it('seeds must be integers and wrap modulo 2^64', () => {
    const calls: ((seed: number | bigint) => unknown)[] = [
      (seed) => bootstrapMeanDifference(R, B, { nResamples: 20, seed }),
      (seed) => sliceGrowthBootstrap([0.1, -0.2, 0.3], [63, 63, 63], { seed }),
      (seed) => pathPermutationDrawdown([0.1, -0.2, 0.3], [63, 63, 63], { seed }),
      (seed) => realityCheck(CANDIDATES, { nResamples: 20, seed }),
      (seed) => spaTest(CANDIDATES, { nResamples: 20, seed }),
      (seed) => romanoWolf(CANDIDATES, { nResamples: 20, seed }),
      (seed) => monteCarlo(R, { nSims: 5, seed }).finalReturns,
    ];
    for (const fn of calls) {
      for (const bad of [1.5, true, '3']) {
        expect(() => fn(bad as number)).toThrow(/seed must be an int/);
      }
      expect(fn(-1)).toEqual(fn(2n ** 64n - 1n));
      expect(fn(2n ** 64n + 5n)).toEqual(fn(5));
    }
  });

  it('counts must be integers', () => {
    expect(() => realityCheck(CANDIDATES, { nResamples: 10.5 })).toThrow(/nResamples must be an int/);
    expect(() => spaTest(CANDIDATES, { nResamples: true as unknown as number })).toThrow(TypeError);
  });

  it('chunking never changes a result', () => {
    const run = () => ({
      mc: monteCarlo(R, { nSims: 50, horizon: 40, returnPaths: true, seed: 9 }),
      bmd: bootstrapMeanDifference(R, B, { nResamples: 60, seed: 9 }),
      rc: realityCheck(CANDIDATES, { nResamples: 60, blockLength: 4, seed: 9 }),
      spa: spaTest(CANDIDATES, { nResamples: 60, blockLength: 4, seed: 9 }),
      rw: romanoWolf(CANDIDATES, { nResamples: 60, blockLength: 4, seed: 9 }),
      slice: sliceGrowthBootstrap([0.1, -0.05, 0.2, 0.03, 0.07], [63, 63, 126, 63, 63], { nResamples: 60, seed: 9 }),
    });
    const whole = run();
    // 100 elements: one or two paths or resamples per chunk.
    RESAMPLING_INTERNALS.chunkElements = 100;
    expect(run()).toEqual(whole);
    // Below one row per chunk still draws a row at a time.
    RESAMPLING_INTERNALS.chunkElements = 1;
    expect(run()).toEqual(whole);
  });

  it('a flat path has zero volatility, not summation residue', () => {
    // 0.01 is not exact in binary: a running sum leaves a std near 5e-18.
    const mc = monteCarlo(new Array(40).fill(0.01), { nSims: 40, seed: 9 });
    expect(mc.returnToVol.every((v) => v === 0)).toBe(true);
  });

  it('a statistic that is zero in exact arithmetic does not flip the p-value', () => {
    // log1p(0.2) + log1p(-1/6) is 0 exactly, but may round either side of it.
    const g = [0.2, -1 / 6, 0.2, -1 / 6];
    const l = [63, 63, 63, 63];
    const p = sliceGrowthBootstrap(g, l, { nResamples: 300 }).pValue;
    // Every resample whose mean is 0 up to rounding is a tie and counts as an exceedance.
    const shifted = sliceGrowthBootstrap(g.map((v) => (1 + v) * (1 + 1e-14) - 1), l, { nResamples: 300 }).pValue;
    expect(p).toBe(shifted);
    expect(p).toBeGreaterThan(0.5);
  });

  it('blockLength null picks a length automatically', () => {
    expect(bootstrapMeanDifference(R, B, { nResamples: 40, blockLength: null as unknown as number })).toEqual(
      bootstrapMeanDifference(R, B, { nResamples: 40 })
    );
  });
});
