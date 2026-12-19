/**
 * Indicators (SMA-seeded EMA/RSI, Bollinger, MACD/PPO, momentum, Aroon), KDE, histogram
 * range, tail profile, fragility and the out-of-sample tools, against Python nanuquant
 * (fixtures from tests/fixtures/generate-wave-b.py), plus hand cases and edge cases.
 */

import { describe, it, expect } from 'vitest';
import {
  ema,
  rsi,
  bollingerBands,
  macd,
  ppo,
  aroon,
  momentum13612w,
  momentum13612u,
  sma12Momentum,
  kde,
  histogram,
  tailProfile,
  fragility,
  fragilityBand,
  iota,
  detectDistribution,
  persistenceRating,
  iotaConfidenceInterval,
  walkForwardWindows,
  purgedKfold,
  oosAggregate,
  walkForwardDecay,
  MetricsError,
  BenchmarkMismatchError,
  normPdf,
} from '../src';
import { loadExpected, loadInputs, assertArrayClose, assertClose, TOLERANCES } from './helpers';

type Num = number | null;
type Arr = Num[];

interface Fixture {
  inputs: {
    series: Record<string, Arr>;
    dates: Record<string, string[]>;
    aroon: Record<string, { high: Arr; low: Arr }>;
  };
  indicators: {
    fn: string;
    input: string;
    args?: number[];
    options?: Record<string, unknown>;
    expected: Arr | Record<string, Arr>;
  }[];
  aroon: { input: string; args: number[]; expected: Record<string, Arr> }[];
  kde: {
    label: string;
    returns: Arr | null;
    options: { points?: number[]; bandwidth?: number };
    expected: { points: Arr; density: Arr };
  }[];
  histogramRange: {
    bins: number;
    density: boolean;
    range: [number, number];
    expected: Record<string, Arr>;
  }[];
  tailProfile: {
    label: string;
    benchmark: boolean;
    quantile: number;
    n: number;
    expected: Record<string, Num>;
  }[];
  fragility: { winRates: Arr; counts: number[]; expected: Num }[];
  fragilityBand: { score: number; expected: string | null }[];
  iotaInputs: Record<string, number[]>;
  iota: {
    label: string;
    oos: number;
    nOos: number;
    method: 'auto' | 'standard' | 'robust' | 'percentile';
    lowerIsBetter: boolean;
    expected: Num;
  }[];
  detectDistribution: { values: number[]; expected: Record<string, Num | boolean | string> }[];
  persistenceRating: { iota: number; expected: number }[];
  iotaConfidenceInterval: { args: number[]; expected: [Num, Num] }[];
  walkForwardWindows: {
    n: number;
    options: Parameters<typeof walkForwardWindows>[1];
    expected: number[][];
  }[];
  purgedKfold: { n: number; nSplits: number; embargo: number; expected: [number[], number[]][] }[];
  oosAggregate: {
    label: string;
    sharpes: Arr;
    returns: Arr | null;
    maxDd: Arr | null;
    expected: Record<string, Num>;
  }[];
  walkForwardDecay: { label: string; train: Arr; test: Arr; expected: Record<string, Num> }[];
}

const fx = loadExpected<Fixture>('wave-b');
const inputs = loadInputs();
const nan = (v: Arr): number[] => v.map((x) => (x === null ? NaN : x));
const num = (x: Num): number => (x === null ? NaN : x);
const toDates = (d: string[]): Date[] => d.map((s) => new Date(`${s}T00:00:00Z`));

/** Same NaN positions, then TIGHT on the rest (helpers' isClose treats NaN as unequal). */
function close(actual: number[], expected: number[], label = ''): void {
  expect(actual.map(Number.isNaN), label).toEqual(expected.map(Number.isNaN));
  const keep = expected.map((x) => !Number.isNaN(x));
  assertArrayClose(
    actual.filter((_, i) => keep[i]),
    expected.filter((_, i) => keep[i]),
    TOLERANCES.TIGHT,
    label
  );
}

function closeRecord(actual: object, expected: Record<string, Num>, label = ''): void {
  const a = actual as Record<string, number>;
  expect(Object.keys(a).sort()).toEqual(Object.keys(expected).sort());
  for (const k of Object.keys(expected)) close([a[k]], [num(expected[k])], `${label} ${k}`);
}

const prices = (name: string): number[] => nan(fx.inputs.series[name]);
const dates = (name: string): Date[] => toDates(fx.inputs.dates[name]);

describe('indicators match Python', () => {
  const runners: Record<string, (p: number[], c: Fixture['indicators'][number]) => unknown> = {
    ema: (p, c) => ema(p, c.args![0], c.options as { seed: 'sma' }),
    rsi: (p, c) => rsi(p, c.args![0], c.options as { seed: 'sma' }),
    bollingerBands: (p, c) => bollingerBands(p, ...(c.args as [])),
    macd: (p, c) => macd(p, ...(c.args as [])),
    ppo: (p, c) => ppo(p, ...(c.args as [])),
    momentum13612w: (p, c) => momentum13612w(p, dates(c.input), c.options),
    momentum13612u: (p, c) => momentum13612u(p, dates(c.input), c.options),
    sma12Momentum: (p, c) => sma12Momentum(p, dates(c.input), c.options),
  };
  it.each(
    fx.indicators.map((c) => [
      `${c.fn}(${c.input}, ${JSON.stringify(c.args ?? [])}, ${JSON.stringify(c.options ?? {})})`,
      c,
    ])
  )('%s', (label, c) => {
    const got = runners[c.fn](prices(c.input), c);
    if (Array.isArray(c.expected)) {
      close(got as number[], nan(c.expected), label);
    } else {
      const g = got as Record<string, number[]>;
      expect(Object.keys(g).sort()).toEqual(Object.keys(c.expected).sort());
      for (const [k, v] of Object.entries(c.expected)) close(g[k], nan(v), `${label} ${k}`);
    }
  });

  it.each(fx.aroon.map((c) => [`aroon(${c.input}, ${JSON.stringify(c.args)})`, c]))(
    '%s',
    (label, c) => {
      const { high, low } = fx.inputs.aroon[c.input];
      const got = aroon(nan(high), nan(low), ...(c.args as []));
      for (const k of ['up', 'down', 'oscillator'] as const) {
        close(got[k], nan(c.expected[k]), `${label} ${k}`);
      }
    }
  );
});

describe('indicator hand cases', () => {
  it('SMA-seeded EMA and RSI', () => {
    close(ema([1, 2, 3, 4, 5], 2, { seed: 'sma' }), [NaN, 1.5, 2.5, 3.5, 4.5]);
    close(rsi([1, 2, 3, 2, 3], 2, { seed: 'sma' }), [NaN, NaN, 100, 50, 75]);
    expect(ema([1, 2, 3, 4], 5, { seed: 'sma' }).every(Number.isNaN)).toBe(true);
    expect(rsi([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], 3, { seed: 'sma' }).slice(3)).toEqual([100, 100, 100]);
    expect(rsi([1, 2, 3], 3, { seed: 'sma' }).every(Number.isNaN)).toBe(true);
  });

  it('EMA seed validation', () => {
    expect(() => ema([1, 2, 3], 2, { seed: 'sma', adjust: true })).toThrow(MetricsError);
    expect(() => ema([1, 2, 3], 2, { seed: 'bogus' as 'sma' })).toThrow(MetricsError);
  });

  it('Bollinger uses the population std; a flat window has zero width', () => {
    const b = bollingerBands([1, 2, 3, 4, 5], 5);
    assertClose(b.upper[4], 3 + 2 * Math.SQRT2, TOLERANCES.EXACT);
    assertClose(b.lower[4], 3 - 2 * Math.SQRT2, TOLERANCES.EXACT);
    const flat = bollingerBands([0.5, 0.5, 0.5, 0.5, 0.5], 3);
    expect(flat.upper.slice(2)).toEqual([0.5, 0.5, 0.5]);
    expect(flat.lower.slice(2)).toEqual([0.5, 0.5, 0.5]);
    expect(() => bollingerBands([1, 2], 0)).toThrow();
  });

  it('MACD validation, short series and a skipped price', () => {
    expect(() => macd([1, 2, 3], 26, 12)).toThrow(MetricsError);
    const short = macd([1, 2, 3], 2, 5, 2);
    expect(short.line.every(Number.isNaN) && short.signal.every(Number.isNaN)).toBe(true);
    const p = prices('market').slice(0, 80);
    const gapped = [...p];
    gapped[50] = NaN;
    const withGap = macd(gapped, 3, 6, 4);
    const removed = macd([...p.slice(0, 50), ...p.slice(51)], 3, 6, 4);
    expect(withGap.line[50]).toBeNaN();
    close([...withGap.line.slice(0, 50), ...withGap.line.slice(51)], removed.line);
    // PPO is the MACD line as a percent of the slow EMA
    const slow = ema(p, 26, { seed: 'sma' });
    const m = macd(p);
    close(ppo(p).line, m.line.map((v, i) => (v / slow[i]) * 100));
  });

  it('13612W is the Keller score on 1% monthly growth', () => {
    const d = Array.from({ length: 13 }, (_, m) => new Date(Date.UTC(2023 + Math.floor(m / 12), m % 12, 1)));
    const px = Array.from({ length: 13 }, (_, m) => 1.01 ** m);
    const want = 12 * 1.01 + 4 * 1.01 ** 3 + 2 * 1.01 ** 6 + 1.01 ** 12 - 19;
    assertClose(momentum13612w(px, d)[12], want, TOLERANCES.TIGHT);
    assertClose(momentum13612w(px, d, { percent: true })[12], want * 100, TOLERANCES.TIGHT);
  });

  it('month steps clamp to the month end', () => {
    const start = Date.UTC(2023, 0, 1);
    const n = (Date.UTC(2024, 2, 31) - start) / 86400000 + 1;
    const d = Array.from({ length: n }, (_, i) => new Date(start + i * 86400000));
    const px = d.map((_, i) => i + 1);
    const p = (y: number, m: number, day: number) => (Date.UTC(y, m, day) - start) / 86400000 + 1;
    const p0 = p(2024, 2, 31);
    const lookback = [p(2024, 1, 29), p(2023, 11, 31), p(2023, 8, 30), p(2023, 2, 31)];
    const want = lookback.reduce((s, x) => s + p0 / x - 1, 0) / 4;
    assertClose(momentum13612u(px, d)[n - 1], want, TOLERANCES.EXACT);
  });

  it('momentum validates dates; a flat series has zero SMA12 momentum', () => {
    const px = prices('market');
    const d = dates('market');
    expect(() => momentum13612w(px, d.slice(1))).toThrow(MetricsError);
    expect(() => momentum13612w(px, [...d].reverse())).toThrow(MetricsError);
    const withNull = [...d] as (Date | null)[];
    withNull[5] = null;
    expect(() => momentum13612w(px, withNull as Date[])).toThrow(/null/);
    expect(() => momentum13612w(px, d.map((_, i) => i) as unknown as Date[])).toThrow(TypeError);
    const bad = [...d];
    bad[3] = new Date('nope');
    expect(() => momentum13612u(px, bad)).toThrow(MetricsError);
    const flat = sma12Momentum(px.map(() => 0.5), d).filter((x) => !Number.isNaN(x));
    expect(flat.length).toBeGreaterThan(0);
    expect(flat.every((x) => x === 0)).toBe(true);
  });

  it('Aroon ties go to the latest bar; a gap blanks its windows', () => {
    const t = aroon([1, 3, 2, 3], [1, 1, 2, 1], 3);
    close(t.up, [NaN, NaN, NaN, 100]);
    close(t.down, [NaN, NaN, NaN, 100]);
    expect(() => aroon([1, 2], [1], 1)).toThrow(MetricsError);
    expect(() => aroon([1, 2], [1, 2], 0)).toThrow();
    close(aroon([1, NaN, 2, 3], [1, 1, 1, 1], 1).up, [NaN, NaN, NaN, 100]);
  });
});

describe('kde', () => {
  it.each(fx.kde.map((c) => [c.label, c]))('%s matches Python', (label, c) => {
    const data = c.returns === null ? inputs.returns : nan(c.returns);
    const got = kde(data, c.options);
    close(got.points, nan(c.expected.points), `${label} points`);
    close(got.density, nan(c.expected.density), `${label} density`);
  });

  it('edges', () => {
    const flat = kde(new Array(20).fill(0.5));
    expect(flat.points.length).toBe(512);
    expect(flat.points.every((x) => x === 0.5) && flat.density.every(Number.isNaN)).toBe(true);
    expect(kde([0.5, 0.5, 0.5, 0.5, 0.7]).density.every(Number.isFinite)).toBe(true);
    expect(kde([0.01]).density.every(Number.isNaN)).toBe(true);
    const one = kde([0.01, NaN, 0.03], { points: [0.02], bandwidth: 0.01 });
    assertClose(one.density[0], normPdf(1) / 0.01, TOLERANCES.TIGHT);
    expect(() => kde([0.01, 0.02], { bandwidth: 0 })).toThrow(MetricsError);
    expect(() => kde([0.01, 0.02], { bandwidth: 'scott' as 'silverman' })).toThrow(MetricsError);
  });

  it('density integrates to about 1 over the default grid', () => {
    const { points, density } = kde(inputs.returns);
    let area = 0;
    for (let i = 1; i < points.length; i++) {
      area += ((density[i] + density[i - 1]) / 2) * (points[i] - points[i - 1]);
    }
    expect(area).toBeGreaterThan(0.99);
    expect(area).toBeLessThan(1.01);
  });
});

describe('histogram range', () => {
  it.each(fx.histogramRange.map((c) => [`${c.bins} bins ${JSON.stringify(c.range)}`, c]))(
    '%s matches Python',
    (_label, c) => {
      const got = histogram(inputs.returns, { bins: c.bins, density: c.density, range: c.range });
      expect(got.map((b) => b.count)).toEqual(c.expected.count);
      close(got.map((b) => b.binStart), nan(c.expected.binStart));
      close(got.map((b) => b.binEnd), nan(c.expected.binEnd));
      close(got.map((b) => b.binCenter), nan(c.expected.binCenter));
      close(got.map((b) => b.frequency), nan(c.expected.frequency));
      if (c.density) close(got.map((b) => b.density!), nan(c.expected.density));
      else expect(got[0].density).toBeUndefined();
    }
  );

  it('edges', () => {
    expect(histogram([0.5, 0.5, NaN], { bins: 4, range: [0.5, 0.5] }).map((b) => b.count)).toEqual([2, 0, 0, 0]);
    expect(histogram([], { bins: 3, range: [0, 1] }).map((b) => b.count)).toEqual([0, 0, 0]);
    expect(() => histogram([0.1], { range: [1, 0] })).toThrow(MetricsError);
    expect(() => histogram([0.1], { range: [0, Infinity] })).toThrow(MetricsError);
    expect(() => histogram([0.1], { bins: 0, range: [0, 1] })).toThrow(MetricsError);
  });
});

describe('tail profile and fragility', () => {
  it.each(fx.tailProfile.map((c) => [c.label, c]))('tailProfile %s matches Python', (label, c) => {
    const r = inputs.returns.slice(0, c.n);
    const got = tailProfile(r, c.benchmark ? inputs.benchmark : undefined, { quantile: c.quantile });
    closeRecord(got, c.expected, label);
  });

  it('tailProfile hand cases and edges', () => {
    const conc = tailProfile([0.001, 0.001, 0.001, 0.001, 0.001, -0.002, -0.002, -0.002, -0.002, 0.5]);
    assertClose(conc.baseWinRate, 0.6);
    assertClose(conc.strippedWinRate, 5 / 9);
    assertClose(conc.tailConcentration, 0.5 / 0.505);
    expect(Object.values(tailProfile([0.01, -0.01, 0.02, 0.01])).every(Number.isNaN)).toBe(true);
    const flat = tailProfile(new Array(8).fill(0.5));
    expect(flat.excessKurtosis).toBe(0);
    expect(flat.tailConcentration).toBe(1 / 8);
    expect(flat.strippedWinRate).toBe(1);
    expect(flat.baseWinRate).toBe(1);
    expect(tailProfile([0.01, -0.01, -0.02, -0.01, -0.03]).tailConcentration).toBe(0);
    const gap = tailProfile([0.01, NaN, 0.02, -0.01, 0.03, 0.01], [0, 0, 0, 0, 0, NaN]);
    expect(Object.values(gap).every(Number.isNaN)).toBe(true);
    expect(() => tailProfile(new Array(6).fill(0.01), new Array(5).fill(0))).toThrow(BenchmarkMismatchError);
    expect(() => tailProfile(new Array(6).fill(0.01), undefined, { quantile: 1.5 })).toThrow();
    const s = tailProfile(inputs.returns);
    expect(s.tailScore).toBeGreaterThanOrEqual(0);
    expect(s.tailScore).toBeLessThanOrEqual(1);
  });

  it.each(fx.fragility.map((c, i) => [i, c]))('fragility case %i matches Python', (_i, c) => {
    close([fragility(nan(c.winRates), c.counts)], [num(c.expected)]);
  });

  it('fragility edges', () => {
    expect(fragility([0.5, 0.5], [10, 10])).toBe(0);
    expect(fragility([0, 0], [10, 10])).toBeNaN();
    assertClose(fragility([0.1, 0.9], [10, 10]), 0.8);
    expect(fragility([0, 1], [3, 1])).toBe(1);
    expect(fragility([0.5], [0])).toBeNaN();
    expect(fragility([], [])).toBeNaN();
    expect(() => fragility([0.5, 0.6], [10])).toThrow(MetricsError);
  });

  it('fragility bands', () => {
    for (const c of fx.fragilityBand) expect(fragilityBand(c.score)).toBe(c.expected);
    expect(fragilityBand(0.1499)).toBe('robust');
    expect(fragilityBand(NaN)).toBeNull();
  });
});

describe('out-of-sample tools', () => {
  it('iota matches Python', () => {
    for (const c of fx.iota) {
      const got = iota(fx.iotaInputs[c.label], c.oos, c.nOos, {
        method: c.method,
        lowerIsBetter: c.lowerIsBetter,
      });
      close([got], [num(c.expected)], JSON.stringify({ ...c, expected: undefined }));
    }
  });

  it('iota edges', () => {
    const x = fx.iotaInputs.windows;
    expect(iota(x.slice(0, 9), 1, 252)).toBeNaN();
    expect(iota(x.slice(0, 2), 1, 252, { method: 'standard' })).not.toBeNaN();
    expect(iota([1, NaN], 1, 252, { method: 'standard' })).toBeNaN();
    expect(iota(new Array(12).fill(0.5), 1, 252)).toBeNaN();
    expect(iota(x, NaN, 252, { method: 'percentile' })).toBeNaN();
    expect(iota(x, Infinity, 10)).toBe(2);
    expect(iota(x, -Infinity, 10)).toBe(-2);
    expect(iota(x, -Infinity, 10, { lowerIsBetter: true })).toBe(2);
    expect(iota(x, 99, 252, { method: 'percentile' })).toBe(10);
    expect(iota(x, -99, 0, { method: 'percentile' }) === 0).toBe(true);
    expect(() => iota(x, 1, -1)).toThrow(MetricsError);
    expect(() => iota(x, 1, 252, { method: 'mad' as 'robust' })).toThrow(MetricsError);
  });

  it('detectDistribution matches Python', () => {
    for (const c of fx.detectDistribution) {
      const got = detectDistribution(c.values);
      close([got.skew, got.excessKurtosis], [num(c.expected.skew as Num), num(c.expected.excessKurtosis as Num)]);
      expect([got.isSkewed, got.fatTails, got.method]).toEqual([
        c.expected.isSkewed,
        c.expected.fatTails,
        c.expected.method,
      ]);
    }
    const flat = detectDistribution(new Array(12).fill(0.5));
    expect(flat.excessKurtosis).toBeNaN();
    expect(flat.method).toBe('standard');
  });

  it('persistenceRating', () => {
    for (const c of fx.persistenceRating) expect(persistenceRating(c.iota)).toBe(c.expected);
    expect(persistenceRating(-2)).toBe(37);
    expect(persistenceRating(2 * Math.log(5))).toBe(500);
    expect(persistenceRating(-20)).toBe(1);
    expect(persistenceRating(1e9)).toBe(500);
    expect(persistenceRating(NaN)).toBe(100);
    expect(persistenceRating(Infinity)).toBe(100);
  });

  it('iotaConfidenceInterval', () => {
    for (const c of fx.iotaConfidenceInterval) {
      const [a, b, e, z] = c.args;
      close(iotaConfidenceInterval(a, b, e, z), nan(c.expected));
    }
    expect(iotaConfidenceInterval(0.8, 63, 1)).toEqual(iotaConfidenceInterval(0.8, 63, 2));
    expect(iotaConfidenceInterval(0.5, 100, NaN)).toEqual(iotaConfidenceInterval(0.5, 100, 2));
    expect(iotaConfidenceInterval(NaN, 63, 4).every(Number.isNaN)).toBe(true);
    expect(iotaConfidenceInterval(0.5, 0, 4).every(Number.isNaN)).toBe(true);
  });

  it('walkForwardWindows matches Python', () => {
    for (const c of fx.walkForwardWindows) expect(walkForwardWindows(c.n, c.options)).toEqual(c.expected);
    expect(walkForwardWindows(10, { train: 4, test: 2, step: 3, embargo: 1 })).toEqual([
      [0, 4, 5, 7],
      [3, 7, 8, 10],
    ]);
    expect(walkForwardWindows(10, { train: 4, test: 2, mode: 'expanding' })).toEqual([
      [0, 4, 4, 6],
      [0, 6, 6, 8],
      [0, 8, 8, 10],
    ]);
  });

  it.each([
    { train: 0, test: 2 },
    { train: 2, test: 0 },
    { train: 2, test: 2, step: 0 },
    { train: 2, test: 2, embargo: -1 },
    { train: 2.5, test: 2 },
    { train: 2, test: 2, mode: 'anchored' as 'rolling' },
  ])('walkForwardWindows rejects %j', (opts) => {
    expect(() => walkForwardWindows(10, opts)).toThrow(MetricsError);
  });

  it('purgedKfold matches Python and keeps train and test apart', () => {
    for (const c of fx.purgedKfold) {
      const got = purgedKfold(c.n, c.nSplits, { embargo: c.embargo });
      expect(got).toEqual(c.expected);
      for (const [train, test] of got) {
        const lo = test[0];
        const hi = test[test.length - 1];
        expect(train.every((i) => i < lo - c.embargo || i > hi + c.embargo)).toBe(true);
      }
    }
    expect(() => purgedKfold(10, 1)).toThrow(MetricsError);
    expect(() => purgedKfold(-1, 2)).toThrow(MetricsError);
    expect(() => purgedKfold(10, 2, { embargo: -1 })).toThrow(MetricsError);
  });

  it('oosAggregate matches Python', () => {
    for (const c of fx.oosAggregate) {
      const got = oosAggregate(nan(c.sharpes), c.returns ? nan(c.returns) : undefined, c.maxDd ? nan(c.maxDd) : undefined);
      closeRecord(got, c.expected, c.label);
    }
    expect(oosAggregate([1, 2, -1, 3]).sharpeStripped).toBe(1);
    expect(oosAggregate([]).consistency).toBeNaN();
  });

  it('walkForwardDecay matches Python', () => {
    for (const c of fx.walkForwardDecay) closeRecord(walkForwardDecay(nan(c.train), nan(c.test)), c.expected, c.label);
    assertClose(walkForwardDecay([1, 2, 3], [0.5, 1.5, 2]).meanDecay, -2 / 3);
    expect(() => walkForwardDecay([1, 2], [1])).toThrow(MetricsError);
  });
});
