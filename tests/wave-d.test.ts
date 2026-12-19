/**
 * Cash-flow returns (Dietz, annualize, TWR, MWR), levered returns, churn, drawdown
 * correlation, the covariance/allocation estimators and the optimiser's objective
 * score, against Python nanuquant (fixtures from tests/fixtures/generate-wave-d.py),
 * plus property and edge cases.
 */

import { describe, it, expect } from 'vitest';
import {
  modifiedDietz,
  simpleDietz,
  annualize,
  twr,
  mwr,
  leveredReturns,
  churn,
  drawdownCorrelation,
  sampleCovMatrix,
  shrinkCovMatrix,
  ewmaCovMatrix,
  equalWeight,
  inverseVolatility,
  objectiveScore,
  OBJECTIVE_LABELS,
  comp,
  MetricsError,
  BenchmarkMismatchError,
} from '../src';
import type { OptimizationObjective } from '../src';
import { loadExpected, loadInputs, assertArrayClose, assertClose, TOLERANCES } from './helpers';

type Num = number | null;
type Arr = Num[];
interface CovEntry {
  matrix: Arr[];
  correlationMatrix: Arr[];
  volatilities: Arr;
  shrinkageIntensity?: number;
}
interface Fixture {
  dietz: { start: number; end: number; flows: number[]; flowDays: number[]; periodDays: number; modified: Num; simple: Num }[];
  annualize: { total: number; days: number; daysPerYear: number; expected: Num }[];
  twr: { label: string; values: Arr; transfers: Arr | null; expected: Num }[];
  mwr: { label: string; amounts: number[]; dates: string[]; expected: Num }[];
  levered: {
    label: string;
    returns?: Arr;
    leverage: number | Arr;
    financingRate: number | Arr;
    periodsPerYear: number | null;
    expected: Arr;
  }[];
  churn: { label: string; weights: Arr[]; assetReturns: Arr[]; expected: Arr }[];
  drawdownCorrelation: { full: Num; gaps: Num; self: Num };
  covariance: ({ label: string; matrix: Arr[]; sample: Arr[] } & Record<string, unknown>)[];
  inverseVolatility: { vols: (Num | string)[]; expected: number[] }[];
  equalWeight: Record<string, number[]>;
}

const fx = loadExpected<Fixture>('wave-d');
const inputs = loadInputs();
const num = (v: Num | string): number =>
  v === null ? NaN : v === 'inf' ? Infinity : v === '-inf' ? -Infinity : (v as number);
const arr = (a: (Num | string)[]): number[] => a.map(num);
/** Periods x assets (Python layout) to asset-major (TS covariance layout). */
const assetMajor = (m: Arr[]): number[][] => m[0].map((_, j) => m.map((row) => num(row[j])));

describe('Dietz and annualize (fixtures)', () => {
  it.each(fx.dietz.map((c, i) => [i, c] as const))('case %i', (_, c) => {
    assertClose(modifiedDietz(c.start, c.end, c.flows, c.flowDays, c.periodDays), num(c.modified));
    assertClose(simpleDietz(c.start, c.end, c.flows), num(c.simple));
  });

  it('annualize matches', () => {
    for (const c of fx.annualize) assertClose(annualize(c.total, c.days, c.daysPerYear), num(c.expected));
  });
});

describe('Dietz properties', () => {
  it('no flows: end / start - 1', () => {
    expect(modifiedDietz(1000, 1100, [], [], 30)).toBeCloseTo(0.1, 15);
    expect(simpleDietz(1000, 900, [])).toBeCloseTo(-0.1, 15);
  });

  it('modified equals simple when every flow is mid-period', () => {
    const flows = [100, -40, 25];
    expect(modifiedDietz(1000, 1150, flows, [15, 15, 15], 30)).toBeCloseTo(simpleDietz(1000, 1150, flows), 15);
  });

  it('annualize over exactly one year is the identity', () => {
    for (const x of [-0.5, 0, 0.07, 2]) expect(annualize(x, 365.25)).toBeCloseTo(x, 14);
  });

  it('annualize: total loss stays -1', () => {
    expect(annualize(-1, 10)).toBe(-1);
    expect(annualize(-3, 10)).toBe(-1);
  });

  it('zero average capital is NaN', () => {
    expect(modifiedDietz(0, 0, [100, -100], [0, 0], 30)).toBeNaN();
  });

  it('rejects bad input with MetricsError', () => {
    expect(() => modifiedDietz(NaN, 1, [], [], 30)).toThrow(MetricsError);
    expect(() => modifiedDietz(1, Infinity, [], [], 30)).toThrow(MetricsError);
    expect(() => modifiedDietz(1, 1, [NaN], [0], 30)).toThrow(MetricsError);
    expect(() => modifiedDietz(1, 1, [1], [], 30)).toThrow(MetricsError);
    expect(() => modifiedDietz(1, 1, [1], [0], 0)).toThrow(MetricsError);
    expect(() => modifiedDietz(1, 1, [1], [31], 30)).toThrow(MetricsError);
    expect(() => modifiedDietz(1, 1, [1], [-1], 30)).toThrow(MetricsError);
    expect(() => annualize(0.1, 0)).toThrow(MetricsError);
    expect(() => annualize(0.1, 10, -1)).toThrow(MetricsError);
  });
});

describe('TWR (fixtures)', () => {
  it.each(fx.twr.map((c) => [c.label, c] as const))('%s', (_, c) => {
    const values = arr(c.values);
    const entries = values.map((value, i) => ({
      value,
      transferAmount: c.transfers ? num(c.transfers[i]) : undefined,
    }));
    assertClose(twr(entries), num(c.expected));
  });
});

describe('TWR properties', () => {
  it('no transfers: the compounded return', () => {
    const r = inputs.returns.slice(0, 50);
    let v = 100;
    const entries = [{ value: v }, ...r.map((x) => ({ value: (v *= 1 + x) }))];
    assertClose(twr(entries), comp(r), TOLERANCES.TIGHT);
  });

  it('empty, single entry and non-positive start are 0', () => {
    expect(twr([])).toBe(0);
    expect(twr([{ value: 100 }])).toBe(0);
    expect(twr([{ value: 0 }, { value: 100 }])).toBe(0);
    expect(twr([{ value: NaN }, { value: 100 }])).toBe(0);
  });

  it('flows larger than the account give NaN', () => {
    expect(twr([{ value: 100 }, { value: 50, transferAmount: 200 }])).toBeNaN();
    expect(twr([{ value: 100 }, { value: -10 }])).toBeNaN();
  });
});

describe('MWR (fixtures)', () => {
  it.each(fx.mwr.map((c) => [c.label, c] as const))('%s', (_, c) => {
    const flows = c.amounts.map((amount, i) => ({ amount, date: new Date(c.dates[i]) }));
    // Roots come from a safeguarded Newton stopping at 1e-10 relative step; allow 1e-9.
    assertClose(mwr(flows), num(c.expected), { rtol: 1e-9, atol: 1e-9 });
  });
});

describe('MWR properties', () => {
  const day = (iso: string): Date => new Date(iso);

  it('single deposit and withdrawal: the closed form', () => {
    // (end / start)^(1 / years) - 1 with years = days / 365.25
    const got = mwr([
      { date: day('2020-01-01'), amount: -100 },
      { date: day('2023-01-01'), amount: 140 },
    ]);
    const years = 1096 / 365.25;
    expect(got).toBeCloseTo(1.4 ** (1 / years) - 1, 12);
  });

  it('fewer than two flows is 0', () => {
    expect(mwr([])).toBe(0);
    expect(mwr([{ date: day('2020-01-01'), amount: -100 }])).toBe(0);
  });

  it('rejects non-finite amounts and invalid dates', () => {
    expect(() => mwr([
      { date: day('2020-01-01'), amount: -100 },
      { date: day('2021-01-01'), amount: NaN },
    ])).toThrow(MetricsError);
    expect(() => mwr([
      { date: new Date('not a date'), amount: -100 },
      { date: day('2021-01-01'), amount: 110 },
    ])).toThrow(TypeError);
  });
});

describe('leveredReturns (fixtures)', () => {
  it.each(fx.levered.map((c) => [c.label, c] as const))('%s', (_, c) => {
    const r = c.returns ? arr(c.returns) : inputs.returns.slice(0, 250);
    const lev = typeof c.leverage === 'number' ? c.leverage : arr(c.leverage);
    const fin = typeof c.financingRate === 'number' ? c.financingRate : arr(c.financingRate);
    assertArrayClose(leveredReturns(r, lev, fin, c.periodsPerYear ?? undefined), arr(c.expected));
  });
});

describe('leveredReturns properties', () => {
  const r = inputs.returns.slice(0, 100);

  it('L = 1 and no financing returns the input', () => {
    expect(leveredReturns(r, 1)).toEqual(r);
  });

  it('L = 0 earns the financing rate', () => {
    const out = leveredReturns(r, 0, 0.0252);
    for (const v of out) expect(v).toBeCloseTo(0.0001, 15);
  });

  it('ruin: -1 then 0, NaN kept', () => {
    expect(leveredReturns([0.01, -0.5, 0.1, NaN], 3)).toEqual([0.03, -1, 0, NaN]);
  });

  it('empty input gives empty output', () => {
    expect(leveredReturns([], 2)).toEqual([]);
  });

  it('rejects negative, infinite or mismatched leverage', () => {
    expect(() => leveredReturns(r, -1)).toThrow(MetricsError);
    expect(() => leveredReturns(r, Infinity)).toThrow(MetricsError);
    expect(() => leveredReturns(r, NaN)).toThrow(MetricsError);
    expect(() => leveredReturns(r, [1, 2])).toThrow(MetricsError);
    expect(() => leveredReturns([0.1, 0.2], [1, -2])).toThrow(MetricsError);
  });
});

describe('churn (fixtures)', () => {
  it.each(fx.churn.map((c) => [c.label, c] as const))('%s', (_, c) => {
    const w = c.weights.map(arr);
    const r = c.assetReturns.map(arr);
    assertArrayClose(churn(w, r), arr(c.expected));
  });
});

describe('churn properties', () => {
  it('zero when the target is the drifted weights', () => {
    const w0 = [0.5, 0.3];
    const r1 = [0.1, -0.05];
    const value = 1 + w0[0] * r1[0] + w0[1] * r1[1];
    const drifted = w0.map((w, i) => (w * (1 + r1[i])) / value);
    const out = churn([w0, drifted], [[0, 0], r1]);
    expect(out[0]).toBe(0);
    expect(out[1]).toBeCloseTo(0, 15);
  });

  it('full switch between two assets is 1', () => {
    expect(churn([[1, 0], [0, 1]], [[0, 0], [0, 0]])).toEqual([0, 1]);
  });

  it('a gap gives NaN for that period and the next', () => {
    const out = churn([[0.5, 0.5], [NaN, 0.5], [0.5, 0.5]], [[0, 0], [0, 0], [0, 0]]);
    expect(out[0]).toBe(0);
    expect(out[1]).toBeNaN();
    expect(out[2]).toBeNaN();
  });

  it('empty input and shape mismatch', () => {
    expect(churn([], [])).toEqual([]);
    expect(() => churn([[0.5, 0.5]], [])).toThrow(MetricsError);
    expect(() => churn([[0.5, 0.5]], [[0.1]])).toThrow(MetricsError);
  });
});

describe('drawdownCorrelation', () => {
  const a = inputs.returns;
  const b = inputs.benchmark;

  it('matches Python', () => {
    assertClose(drawdownCorrelation(a, b), num(fx.drawdownCorrelation.full));
    const gap = a.slice(0, 400);
    for (const i of [5, 90, 300]) gap[i] = NaN;
    assertClose(drawdownCorrelation(gap, b.slice(0, 400)), num(fx.drawdownCorrelation.gaps));
  });

  it('a series with itself is 1', () => {
    expect(drawdownCorrelation(a, a)).toBeCloseTo(1, 14);
    assertClose(num(fx.drawdownCorrelation.self), 1);
  });

  it('never in drawdown, or too short, is NaN', () => {
    expect(drawdownCorrelation([0.5, 0.5, 0.5], [0.01, -0.02, 0.01])).toBeNaN();
    expect(drawdownCorrelation([0.01], [0.02])).toBeNaN();
  });

  it('length mismatch throws', () => {
    expect(() => drawdownCorrelation([0.1, 0.2], [0.1])).toThrow(BenchmarkMismatchError);
  });
});

describe('covariance estimators (fixtures)', () => {
  for (const c of fx.covariance) {
    describe(c.label, () => {
      const m = assetMajor(c.matrix);
      const check = (got: ReturnType<typeof shrinkCovMatrix>, exp: CovEntry, label: string): void => {
        got.matrix.forEach((row, i) => assertArrayClose(row, arr(exp.matrix[i]), TOLERANCES.TIGHT, `${label} matrix`));
        got.correlationMatrix.forEach((row, i) =>
          assertArrayClose(row, arr(exp.correlationMatrix[i]), TOLERANCES.TIGHT, `${label} corr`)
        );
        assertArrayClose(got.volatilities, arr(exp.volatilities), TOLERANCES.TIGHT, `${label} vols`);
      };

      it('sample', () => {
        sampleCovMatrix(m).forEach((row, i) => assertArrayClose(row, arr(c.sample[i])));
      });

      it('shrink, both targets', () => {
        for (const target of ['diagonal', 'constant_correlation'] as const) {
          const exp = c[target] as CovEntry;
          const got = shrinkCovMatrix(m, target);
          check(got, exp, target);
          assertClose(got.shrinkageIntensity, exp.shrinkageIntensity as number, TOLERANCES.TIGHT, `${target} delta`);
        }
      });

      it('ewma', () => {
        for (const hl of [63, 10]) check(ewmaCovMatrix(m, hl), c[`ewma${hl}`] as CovEntry, `ewma${hl}`);
      });
    });
  }
});

describe('covariance properties', () => {
  const a = inputs.returns.slice(0, 200);
  const b = inputs.benchmark.slice(0, 200);

  it('shrunk diagonal equals the ddof-1 variance', () => {
    const s = sampleCovMatrix([a, b]);
    for (const target of ['diagonal', 'constant_correlation'] as const) {
      const res = shrinkCovMatrix([a, b], target);
      expect(res.matrix[0][0]).toBeCloseTo(s[0][0], 15);
      expect(res.matrix[1][1]).toBeCloseTo(s[1][1], 15);
    }
  });

  it('two assets, constant correlation: target equals sample, delta 1', () => {
    const res = shrinkCovMatrix([a, b], 'constant_correlation');
    expect(res.shrinkageIntensity).toBe(1);
    const s = sampleCovMatrix([a, b]);
    assertArrayClose(res.matrix[0], s[0]);
  });

  it('a flat asset: correlation 0 off-diagonal, 1 on it', () => {
    const res = shrinkCovMatrix([a, a.map(() => 0.5)]);
    expect(res.correlationMatrix[0][1]).toBe(0);
    expect(res.correlationMatrix[1][1]).toBe(1);
    expect(res.volatilities[1]).toBe(0);
  });

  it('drops periods with any NaN', () => {
    const gap = a.slice();
    gap[10] = NaN;
    const kept = (s: number[]): number[] => s.filter((_, t) => t !== 10);
    assertArrayClose(sampleCovMatrix([gap, b])[0], sampleCovMatrix([kept(a), kept(b)])[0]);
  });

  it('fewer than two complete periods throws', () => {
    expect(() => sampleCovMatrix([[0.1], [0.2]])).toThrow(MetricsError);
    expect(() => shrinkCovMatrix([[0.1, NaN], [0.2, 0.1]])).toThrow(MetricsError);
    expect(() => ewmaCovMatrix([])).toThrow(MetricsError);
    expect(() => sampleCovMatrix([[0.1, 0.2], [0.1]])).toThrow(MetricsError);
  });

  it('rejects a bad half-life or target', () => {
    expect(() => ewmaCovMatrix([a, b], 0)).toThrow(MetricsError);
    expect(() => ewmaCovMatrix([a, b], NaN)).toThrow(MetricsError);
    expect(() => shrinkCovMatrix([a, b], 'identity' as 'diagonal')).toThrow(MetricsError);
  });
});

describe('equalWeight and inverseVolatility (fixtures)', () => {
  it('equalWeight', () => {
    for (const [n, exp] of Object.entries(fx.equalWeight)) expect(equalWeight(Number(n))).toEqual(exp);
    expect(() => equalWeight(-1)).toThrow(MetricsError);
  });

  it('inverseVolatility', () => {
    for (const c of fx.inverseVolatility) assertArrayClose(inverseVolatility(arr(c.vols)), c.expected);
  });
});

describe('objectiveScore', () => {
  const objectives = Object.keys(OBJECTIVE_LABELS) as OptimizationObjective[];
  // Same noise; the good series has a positive drift and smaller swings.
  const noise = inputs.returns.slice(0, 300);
  const good = noise.map((x) => 0.5 * x + 0.001);
  const bad = noise.map((x) => 1.5 * x - 0.001);

  it.each(objectives)('%s ranks the better series first', (obj) => {
    expect(objectiveScore(obj, good)).toBeLessThan(objectiveScore(obj, bad));
  });

  it.each(objectives)('%s never returns NaN', (obj) => {
    for (const r of [[0.5, 0.5, 0.5], [0.01], [-1, 0.2, 0.1], [0, 0, 0], good, [1e300, -0.5]]) {
      const s = objectiveScore(obj, r);
      expect(Number.isNaN(s)).toBe(false);
      expect(Math.abs(s)).toBeLessThanOrEqual(1e12);
    }
  });

  it('an infinite serenity index scores the best possible', () => {
    expect(objectiveScore('max_serenity', [0.01, 0.02, 0.01])).toBe(-1e12);
  });

  it('unknown objective throws', () => {
    expect(() => objectiveScore('max_luck' as OptimizationObjective, good)).toThrow(MetricsError);
  });
});
