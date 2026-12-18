/**
 * Trading and Sharpe-robustness metrics against Python nanuquant 0.6.1 and scipy
 * (tests/fixtures/expected/parity.json; see generate_parity in generate-fixtures.py).
 */

import { describe, it, expect } from 'vitest';
import {
  autocorrPenalty,
  smartSharpe,
  smartSortino,
  adjustedSortino,
  riskOfRuin,
  cpcIndex,
  serenityIndex,
  exposure,
  probabilisticSharpeRatio,
  deflatedSharpeRatio,
  minimumTrackRecordLength,
  expectedMaxSharpe,
  deflatedSharpeHaircut,
  sharpe,
  sortino,
  excessReturns,
  InsufficientDataError,
  MetricsError,
} from '../src';
import { assertClose, loadExpected, loadInputs, TOLERANCES } from './helpers';

type Trial = { nTrials: number; sharpeStd: number; expected: number };
const e = loadExpected<Record<string, number> & Record<'expectedMaxSharpe' | 'deflatedSharpe' | 'deflatedSharpeHaircut', Trial[]>>('parity');
const { returns } = loadInputs();
const drift = returns.map((v) => v + 0.001);
const short = returns.slice(0, 20);
const T = TOLERANCES.TIGHT;
const REL = { rtol: 1e-8, atol: 0 }; // for values far below TIGHT's atol

describe('smart ratios (Python advanced/trades.py)', () => {
  it('match Python at TIGHT', () => {
    assertClose(autocorrPenalty(returns), e.autocorrPenalty, T, 'autocorrPenalty');
    assertClose(autocorrPenalty(short), e.autocorrPenaltyShort, T, 'autocorrPenaltyShort');
    assertClose(smartSharpe(returns), e.smartSharpe, T, 'smartSharpe');
    assertClose(smartSharpe(returns, { riskFreeRate: 0.02 }), e.smartSharpeRf, T, 'smartSharpeRf');
    assertClose(smartSharpe(returns, { periodsPerYear: 52 }), e.smartSharpe52, T, 'smartSharpe52');
    assertClose(smartSortino(returns), e.smartSortino, T, 'smartSortino');
    assertClose(smartSortino(returns, { riskFreeRate: 0.02 }), e.smartSortinoRf, T, 'smartSortinoRf');
    assertClose(adjustedSortino(returns), e.adjustedSortino, T, 'adjustedSortino');
  });

  it('penalty uses |rho1| with (n - k)/n weights', () => {
    // rho = 1, n = 4: sqrt(1 + 2 * (3/4 + 2/4 + 1/4)) = 2
    expect(autocorrPenalty([0.01, 0.02, 0.03, 0.04])).toBeCloseTo(2, 14);
    // Alternating series: rho = -1, so |rho| gives the same penalty.
    expect(autocorrPenalty([0.01, -0.01, 0.01, -0.01])).toBeCloseTo(2, 14);
    expect(autocorrPenalty([0.01, 0.02])).toBe(1);
    expect(autocorrPenalty([0.01, 0.01, 0.01])).toBe(1);
  });

  it('are the base ratio over the penalty', () => {
    const p = autocorrPenalty(returns);
    expect(smartSharpe(returns)).toBe(sharpe(returns) / p);
    expect(smartSortino(returns)).toBe(sortino(returns) / p);
    expect(adjustedSortino(returns)).toBe(sortino(returns) / Math.SQRT2);
  });

  it('reject a risk-free series and accept excess returns instead', () => {
    const rf = returns.map(() => 0.0001);
    const series = rf as unknown as number;
    for (const fn of [smartSharpe, smartSortino, adjustedSortino]) {
      expect(() => fn(returns, { riskFreeRate: series })).toThrow(TypeError);
      expect(() => fn(returns, { riskFreeRate: series })).toThrow(/excessReturns\(returns, rf\) with rate 0/);
    }
    expect(Number.isFinite(smartSharpe(excessReturns(returns, rf)))).toBe(true);
  });

  it('return 0 for short or empty input', () => {
    expect(smartSharpe([0.01, 0.02])).toBe(0);
    expect(smartSortino([0.01, NaN, 0.02])).toBe(0);
    expect(adjustedSortino([])).toBe(0);
  });
});

describe('riskOfRuin, cpcIndex, exposure (Python advanced/trades.py)', () => {
  it('match Python at TIGHT', () => {
    assertClose(riskOfRuin(returns), e.riskOfRuin, T, 'riskOfRuin');
    assertClose(riskOfRuin(short), e.riskOfRuinShort, REL, 'riskOfRuinShort');
    assertClose(cpcIndex(returns), e.cpcIndex, T, 'cpcIndex');
    assertClose(cpcIndex(short), e.cpcIndexShort, T, 'cpcIndexShort');
    assertClose(exposure(returns), e.exposure, T, 'exposure');
    assertClose(exposure([0.01, 0.0, -0.02, 0.0, 0.03, 0.0, 0.0, -0.01]), e.exposureFlat, T, 'exposureFlat');
  });

  it('handle edge cases like Python', () => {
    expect(riskOfRuin([0.01, -0.01, 0.02, -0.02])).toBeCloseTo(1 / 81, 15); // (0.5/1.5)^4
    expect(riskOfRuin([])).toBe(1);
    expect(riskOfRuin([-0.01, 0])).toBe(1);
    expect(riskOfRuin([0.01, 0.02])).toBe(0);
    expect(cpcIndex([0.02, -0.01, 0.03, -0.01])).toBeCloseTo(3.125, 14);
    expect(cpcIndex([0.01, 0.02])).toBe(Infinity);
    expect(cpcIndex([])).toBe(0);
    expect(exposure([])).toBe(0);
    expect(exposure([0.01, 0, NaN, -0.02])).toBeCloseTo(2 / 3, 15);
  });
});

describe('serenityIndex', () => {
  it('parametric (default) matches Python at TIGHT', () => {
    assertClose(serenityIndex(returns), e.serenityIndex, T, 'serenityIndex');
    assertClose(serenityIndex(drift, { cvarMethod: 'parametric' }), e.serenityIndexDrift, T, 'serenityIndexDrift');
  });

  it('empirical matches the generator at TIGHT', () => {
    assertClose(serenityIndex(returns, { cvarMethod: 'empirical' }), e.serenityIndexEmpirical, T, 'empirical');
    assertClose(serenityIndex(drift, { cvarMethod: 'empirical' }), e.serenityIndexEmpiricalDrift, T, 'empiricalDrift');
  });

  it('empirical matches a hand-computed example', () => {
    // 17 x +1%, then -10%, -10%. Drawdowns: 17 x 0, -0.1, -0.19; with the inception 0
    // that is m = 20 values, so floor(20 * 0.05) + 1 = 2 lowest: CVaR = -0.145.
    // sum = -0.03; mean = -3/1900; sample variance = (17*22^2 + 2*187^2) / 1900^2 / 18;
    // ulcer = sqrt((0.1^2 + 0.19^2) / 18); serenity = sum / (ulcer * 0.145 / std).
    const r = [...Array<number>(17).fill(0.01), -0.1, -0.1];
    const sd = Math.sqrt((17 * 22 ** 2 + 2 * 187 ** 2) / 1900 ** 2 / 18);
    const ulcer = Math.sqrt((0.1 ** 2 + 0.19 ** 2) / 18);
    assertClose(serenityIndex(r, { cvarMethod: 'empirical' }), (-0.03 * sd) / (ulcer * 0.145), T, 'hand');
    // Parametric on the same series (Python: -0.14179409105487403).
    assertClose(serenityIndex(r), -0.14179409105487403, T, 'parametric hand series');
  });

  it('handles degenerate input like Python', () => {
    expect(serenityIndex([0.01, 0.02])).toBe(Infinity); // no drawdown, positive sum
    expect(serenityIndex([-0.01, -0.01])).toBe(0); // no volatility
    expect(serenityIndex([])).toBe(0);
    expect(() => serenityIndex(returns, { cvarMethod: 'x' as 'empirical' })).toThrow(MetricsError);
  });
});

describe('probabilisticSharpeRatio (Python institutional/robustness.py)', () => {
  it('matches Python at TIGHT', () => {
    assertClose(probabilisticSharpeRatio(returns), e.psr, T, 'psr');
    assertClose(probabilisticSharpeRatio(drift), e.psrDrift, T, 'psrDrift');
    assertClose(probabilisticSharpeRatio(drift, { benchmarkSharpe: 0.5 }), e.psrDriftBench, T, 'psrDriftBench');
    assertClose(
      probabilisticSharpeRatio(drift, { benchmarkSharpe: 0.5, periodsPerYear: 52 }),
      e.psrDrift52, T, 'psrDrift52'
    );
  });

  it('handles constant series like Python', () => {
    const c = (v: number) => Array<number>(10).fill(v);
    expect(probabilisticSharpeRatio(c(0.01))).toBe(1);
    expect(probabilisticSharpeRatio(c(-0.01))).toBe(0);
    expect(probabilisticSharpeRatio(c(0), { benchmarkSharpe: -0.5 })).toBe(1);
    expect(probabilisticSharpeRatio(c(0), { benchmarkSharpe: 0.5 })).toBe(0);
    expect(probabilisticSharpeRatio(c(0))).toBe(0.5);
    expect(() => probabilisticSharpeRatio([0.01, 0.02])).toThrow(InsufficientDataError);
  });
});

describe('minimumTrackRecordLength (Python institutional/robustness.py)', () => {
  it('matches Python', () => {
    expect(minimumTrackRecordLength(drift, { unit: 'obs' })).toBe(e.minTrl);
    expect(minimumTrackRecordLength(drift, { confidence: 0.99, benchmarkSharpe: 0.5, unit: 'obs' })).toBe(e.minTrl99Bench);
    assertClose(minimumTrackRecordLength(drift, { unit: 'years' }), e.minTrlYears, T, 'years');
    expect(minimumTrackRecordLength(drift, { unit: 'years', periodsPerYear: 12 })).toBe(e.minTrl / 12);
  });

  it('handles edge cases like Python', () => {
    const c = (v: number) => Array<number>(10).fill(v);
    expect(minimumTrackRecordLength(returns, { unit: 'obs' })).toBe(Infinity); // SR < 0
    expect(minimumTrackRecordLength(c(0.01), { unit: 'obs' })).toBe(3);
    expect(minimumTrackRecordLength(c(0), { benchmarkSharpe: -1, unit: 'obs' })).toBe(683);
    expect(minimumTrackRecordLength(c(0), { unit: 'obs' })).toBe(Infinity);
    expect(minimumTrackRecordLength(c(-0.01), { unit: 'years' })).toBe(Infinity);
    expect(() => minimumTrackRecordLength(drift, { confidence: 1, unit: 'obs' })).toThrow(MetricsError);
    expect(() => minimumTrackRecordLength(drift, { unit: 'days' as 'obs' })).toThrow(MetricsError);
  });
});

describe('expectedMaxSharpe, deflatedSharpeRatio, deflatedSharpeHaircut (scipy)', () => {
  it('expectedMaxSharpe matches the Bailey & Lopez de Prado formula via scipy', () => {
    for (const { nTrials, sharpeStd, expected } of e.expectedMaxSharpe) {
      assertClose(expectedMaxSharpe(nTrials, sharpeStd), expected, T, `E[max SR] N=${nTrials}`);
    }
    expect(expectedMaxSharpe(1, 1.5)).toBe(0);
  });

  it('deflatedSharpeRatio is PSR against E[max SR] (Python PSR, scipy E[max])', () => {
    for (const { nTrials, sharpeStd, expected } of e.deflatedSharpe) {
      assertClose(deflatedSharpeRatio(drift, { nTrials, sharpeStd }), expected, REL, `DSR N=${nTrials}`);
    }
  });

  it('deflatedSharpeHaircut subtracts E[max SR]', () => {
    assertClose(sharpe(drift), e.sharpeDrift, T, 'sharpeDrift');
    for (const { nTrials, sharpeStd, expected } of e.deflatedSharpeHaircut) {
      assertClose(deflatedSharpeHaircut(e.sharpeDrift, nTrials, sharpeStd), expected, T, `haircut N=${nTrials}`);
    }
  });

  it('rejects invalid trials', () => {
    expect(() => expectedMaxSharpe(0, 1)).toThrow(MetricsError);
    expect(() => expectedMaxSharpe(NaN, 1)).toThrow(MetricsError);
    expect(() => expectedMaxSharpe(10, -1)).toThrow(MetricsError);
    expect(() => deflatedSharpeRatio(drift, { nTrials: 0, sharpeStd: 1 })).toThrow(MetricsError);
  });
});
