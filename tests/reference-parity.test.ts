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
  neweyWestTTest,
  benjaminiHochberg,
  hhi,
  effectiveHoldings,
  turnover,
  rollingCagr,
  rollingWinRate,
  rollingCorrelation,
  linearRegression,
  trendClarity,
  sortino,
  cvar,
  consecutiveWins,
  consecutiveLosses,
  informationRatio,
  greeks,
} from '../src';
import { assertClose, loadExpected } from './helpers';

type Values = Record<string, number | null>;
interface Scenario {
  drawdown_stats: Values;
  period_stats: Values;
  trailing_returns: Values;
  return_stats: Values;
  drawdown_episodes: number;
  options: Values;
  series: Record<string, unknown>;
}
type Fit = { slope: number; intercept: number; r_squared: number };
interface Fixed {
  newey_west_flat: { t: number; p: number };
  benjamini_hochberg: { p_values: (number | null)[]; adjusted: (number | null)[] };
  concentration: { weights: number[]; hhi: number; effective_holdings: number | null }[];
  turnover: { new: number[]; old: number[]; turnover: number }[];
}
const ref = loadExpected<{
  returns: number[];
  benchmark: number[];
  scenarios: Record<string, Scenario>;
  fixed: Fixed;
}>('reference');
const returns = ref.returns;
const benchmark = ref.benchmark;
const price: number[] = [];
returns.reduce((p, r) => (price.push(p * (1 + r)), p * (1 + r)), 100);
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

function checkAll(got: number[], want: (number | null)[], label: string): void {
  expect(got.length, `${label} length`).toBe(want.length);
  got.forEach((g, i) => check(g, want[i], 1e-9, `${label}[${i}]`));
}

describe('reference fixed cases', () => {
  it('Newey-West on a flat series is t=0, p=1', () => {
    const { t, p } = ref.fixed.newey_west_flat;
    const got = neweyWestTTest(new Array(100).fill(0.001));
    expect([got.tStat, got.pValue]).toEqual([t, p]);
  });

  it('Benjamini-Hochberg with missing values', () => {
    const bh = ref.fixed.benjamini_hochberg;
    checkAll(benjaminiHochberg(bh.p_values.map((v) => v ?? NaN)), bh.adjusted, 'bh');
  });

  it('concentration and turnover', () => {
    for (const row of ref.fixed.concentration) {
      check(hhi(row.weights), row.hhi, 1e-9, `hhi ${row.weights}`);
      check(effectiveHoldings(row.weights), row.effective_holdings, 1e-9, `effective ${row.weights}`);
    }
    for (const row of ref.fixed.turnover) check(turnover(row.new, row.old), row.turnover, 1e-9, 'turnover');
  });
});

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

  it('Newey-West t at 1e-9, p at abs 2e-7', () => {
    const rf = riskFree[name];
    for (const [key, x] of [
      ['newey_west_excess', returns.map((r, i) => r - rf[i])],
      ['newey_west_vs_benchmark', returns.map((r, i) => r - benchmark[i])],
    ] as const) {
      const want = scn.series[key] as { t: number; p: number };
      const got = neweyWestTTest(x);
      check(got.tStat, want.t, 1e-9, `${key}.t`);
      // The reference's normal CDF is an approximation good to ~1.5e-7.
      assertClose(got.pValue, want.p, { rtol: 0, atol: 2e-7 }, `${key}.p`);
    }
  });

  it('rolling CAGR, win rate and correlation', () => {
    const w = scn.series.rolling_window as number;
    const want = (key: string): (number | null)[] => scn.series[key] as (number | null)[];
    checkAll(rollingCagr(returns, { rollingPeriod: w }).slice(w - 1), want('rolling_cagr'), 'rolling_cagr');
    checkAll(rollingWinRate(returns, { rollingPeriod: w }).slice(w - 1), want('rolling_win_rate'), 'rolling_win_rate');
    checkAll(rollingCorrelation(returns, benchmark, w).slice(w - 1), want('rolling_correlation'), 'rolling_correlation');
  });

  it('linear regression and trend clarity', () => {
    for (const [key, y] of [
      ['linear_regression_returns', returns],
      ['linear_regression_price', price],
    ] as const) {
      const fit = linearRegression(y);
      const want = scn.series[key] as Fit;
      checkAll([fit.slope, fit.intercept, fit.rSquared], [want.slope, want.intercept, want.r_squared], key);
    }
    const t = scn.series.trend_window as number;
    checkAll(trendClarity(price, t).slice(t - 1), scn.series.trend_clarity as (number | null)[], 'trend_clarity');
  });

  it('opt-in conventions', () => {
    const want = scn.options;
    const rf = riskFree[name];
    const excess = returns.map((r, i) => r - rf[i]);
    check(sortino(returns, { riskFreeRate: rf, ddof: 1 }), want.sortino, 1e-9, 'sortino');
    check(-cvar(returns, { strict: true }), want.expected_shortfall, 1e-9, 'expected_shortfall');
    expect(consecutiveWins(excess, { zeros: 'skip' })).toBe(want.max_consec_wins);
    expect(consecutiveLosses(excess, { zeros: 'skip' })).toBe(want.max_consec_losses);
    check(
      informationRatio(returns, benchmark, { annualize: true }),
      want.information_ratio_annualized,
      1e-9,
      'information_ratio_annualized'
    );
    const g = greeks(returns, benchmark, { alphaMethod: 'cagr' });
    check(g.alpha, want.alpha_cagr, 1e-9, 'alpha_cagr');
    check(g.beta, want.beta, 1e-9, 'beta');
  });
});
