import { describe, it, expect } from 'vitest';
import { holdingsReturns, marginalContributionToRisk } from '../../src/portfolio/holdings';
import { std } from '../../src/core/utils';
import { InsufficientDataError, MetricsError } from '../../src/exceptions';
import { loadInputs, loadExpected, assertArrayClose, assertClose, TOLERANCES } from '../helpers';

interface HoldingsExpected {
  weights: number[];
  holdingsReturns: number[];
  mcrWeights: number[];
  mcr: number[];
  pcr: number[];
  totalRisk: number;
}

/** Same matrix as generate_holdings() in tests/fixtures/generate-fixtures.py. */
function fixtureMatrix(): number[][] {
  const { returns: a, benchmark: b } = loadInputs();
  const n = a.length;
  const c = a.map((_, t) => (t >= 500 && t < 510 ? NaN : a[(t - 7 + n) % n])); // np.roll(a, 7), gap
  const d = b.map((v, t) => (t < 100 ? NaN : v));
  return [a, b, c, d];
}

describe('holdingsReturns', () => {
  const expected = loadExpected<HoldingsExpected>('holdings');

  it('matches Python nanuquant (held gap drops rows, zero-weight gap does not)', () => {
    const result = holdingsReturns(fixtureMatrix(), expected.weights);
    expect(result).toHaveLength(990);
    assertArrayClose(result, expected.holdingsReturns, TOLERANCES.EXACT);
  });

  it('does not renormalise leverage or shorts', () => {
    const result = holdingsReturns([[0.01, -0.02, 0.03], [0.02, 0.01, -0.01]], [1.0, -0.5]);
    assertArrayClose(result, [0.0, -0.025, 0.035], TOLERANCES.EXACT);
  });

  it('drops a period where a held asset is missing', () => {
    expect(holdingsReturns([[0.01, NaN, 0.03], [0.02, 0.01, NaN]], [0.5, 0.5])).toHaveLength(1);
  });

  it('is all cash (zeros) when every weight is zero', () => {
    expect(holdingsReturns([[0.01, -0.02]], [0])).toEqual([0, 0]);
  });

  it('std of the series equals MCR total risk when nothing is missing', () => {
    const m = fixtureMatrix().slice(0, 2);
    const w = [0.6, -0.2];
    assertClose(std(holdingsReturns(m, w), 1), marginalContributionToRisk(m, w).totalRisk, TOLERANCES.EXACT);
  });

  it('rejects bad weights and ragged series', () => {
    expect(() => holdingsReturns([[0.01], [0.02]], [1])).toThrow(MetricsError);
    expect(() => holdingsReturns([[0.01]], [NaN])).toThrow(/finite/);
    expect(() => holdingsReturns([[0.01, 0.02], [0.03]], [1, 1])).toThrow(/same length/);
  });
});

describe('marginalContributionToRisk', () => {
  const expected = loadExpected<HoldingsExpected>('holdings');

  it('matches Python nanuquant (complete cases across all assets)', () => {
    const result = marginalContributionToRisk(fixtureMatrix(), expected.mcrWeights);
    assertArrayClose(result.mcr, expected.mcr, TOLERANCES.TIGHT);
    assertArrayClose(result.pcr, expected.pcr, TOLERANCES.TIGHT);
    assertClose(result.totalRisk, expected.totalRisk, TOLERANCES.TIGHT);
  });

  it('returns zero risk and equal shares for a flat portfolio', () => {
    const result = marginalContributionToRisk([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02]], [0.5, 0.5]);
    expect(result).toEqual({ mcr: [0, 0], pcr: [0.5, 0.5], totalRisk: 0 });
  });

  it('needs two complete periods', () => {
    expect(() => marginalContributionToRisk([[0.01, NaN], [0.02, 0.03]], [0.5, 0.5])).toThrow(
      InsufficientDataError
    );
    expect(() => marginalContributionToRisk([], [])).toThrow(/empty/);
  });
});
