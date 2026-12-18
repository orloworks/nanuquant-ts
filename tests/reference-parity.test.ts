/**
 * Cross-check against tests/fixtures/expected/reference.json (its `description`
 * field says where the values come from and how the inputs are laid out).
 */

import { describe, it, expect } from 'vitest';
import {
  drawdownStats,
  periodStats,
  trailingReturns,
  smartSharpe,
  smartSortino,
  riskOfRuin,
  cpcIndex,
  serenityIndex,
  probabilisticSharpeRatio,
  autocorrPenalty,
} from '../src';
import { assertClose, loadExpected } from './helpers';

type Values = Record<string, number | null>;
interface Scenario {
  drawdown_stats: Values;
  period_stats: Values;
  trailing_returns: Values;
  return_stats: Values;
  drawdown_episodes: number;
}
const ref = loadExpected<{ returns: number[]; scenarios: Record<string, Scenario> }>('reference');
const returns = ref.returns;
const dates = returns.map((_, i) => new Date(Date.UTC(2020, 0, 1 + i)));
const riskFree: Record<string, number[]> = {
  fixture: returns.map(() => 0),
  fixture_cash: returns.map((_, i) => (0.04 / 252) * (1 + 0.5 * Math.sin(i / 30))),
};
const camel = (key: string): string => key.replace(/_([a-z0-9])/g, (_, c: string) => c.toUpperCase());

/** null expected means NaN or infinite; otherwise |got - want| <= max(rtol |want|, rtol). */
function check(got: number, want: number | null, rtol: number, label: string): void {
  if (want === null) {
    expect(Number.isFinite(got), `${label}: ${got} should be NaN or infinite`).toBe(false);
  } else {
    assertClose(got, want, { rtol, atol: rtol }, label);
  }
}

describe.each(Object.keys(ref.scenarios).sort())('reference scenario %s', (name) => {
  const scn = ref.scenarios[name];

  it.each([
    ['drawdown_stats', () => drawdownStats(returns)],
    ['period_stats', () => periodStats(returns, dates)],
    ['trailing_returns', () => trailingReturns(returns, dates)],
  ] as const)('%s matches at 1e-9', (group, fn) => {
    const got = fn() as unknown as Record<string, number>;
    for (const [key, want] of Object.entries(scn[group])) {
      expect(got, `${group}.${key}`).toHaveProperty(camel(key));
      check(got[camel(key)], want, 1e-9, `${group}.${key}`);
    }
  });

  it('episode count matches', () => {
    expect(drawdownStats(returns).episodes).toBe(scn.drawdown_episodes);
  });

  it('excess-return stats match', () => {
    const rf = riskFree[name];
    expect(rf, `risk-free series for ${name}`).toBeDefined();
    const excess = returns.map((r, i) => r - rf[i]);
    const want = scn.return_stats;
    check(smartSharpe(excess), want.smart_sharpe, 1e-9, 'smart_sharpe');
    check(smartSortino(excess), want.smart_sortino, 1e-9, 'smart_sortino');
    check(riskOfRuin(excess), want.risk_of_ruin, 1e-9, 'risk_of_ruin');
    check(cpcIndex(excess), want.cpc_index, 1e-9, 'cpc_index');
    check(autocorrPenalty(excess), want.autocorr_penalty, 1e-9, 'autocorr_penalty');
    check(
      serenityIndex(excess, { cvarMethod: 'empirical' }),
      want.serenity_index_empirical,
      1e-9,
      'serenity_index_empirical'
    );
    // The fixture's PSR comes from a normal CDF accurate to ~1e-7.
    check(probabilisticSharpeRatio(excess), want.probabilistic_sharpe, 1e-6, 'probabilistic_sharpe');
  });
});
