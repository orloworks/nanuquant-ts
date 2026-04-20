/**
 * Rebalance Engine Validation Test
 *
 * Validates our rebalancing math against Composer's native rebalancing.
 * Uses 4 single-ticker buy-and-hold symphonies as inputs, then compares
 * our engine's output to Composer's benchmark symphonies (equal-weight
 * and inverse-vol weekly).
 *
 * Run with Composer credentials:
 *   COMPOSER_KEY_ID=xxx COMPOSER_SECRET=yyy npx vitest run tests/portfolio/rebalance-validation.test.ts
 *
 * Skip (default in CI): These tests are skipped unless credentials are set.
 */

import { describe, it, expect } from 'vitest';
import { runRebalanceBacktest, type RebalanceBacktestConfig } from '../../src/portfolio/backtest';

// ── Test Symphony IDs ──

const STRATEGIES = [
  { id: 'a2FTgQdArvAvioBC5Yx4', name: 'Strategy A' },
  { id: 'OaJMmWnA5SKb512Bll50', name: 'Strategy B' },
  { id: 'CLEoU6uK1W8Vh1efWRT2', name: 'Strategy C' },
  { id: 'lRo0hDRjeHcHOpPniQa0', name: 'Strategy D' },
];

const BENCHMARKS = {
  equalWeight: { id: 'iRj52YwkWC8b56Q2kAZO', name: 'Equal Weight Weekly' },
  inverseVol: { id: 'AL9ojQ2q1yglXi4ELEqT', name: 'Inverse Vol Weekly 30d' },
};

const COMPOSER_BASE_URL = 'https://api.composer.trade/api/v0.1';
const MS_PER_DAY = 86400000;

// ── Helpers ──

function epochDayToDateString(epochDay: number): string {
  return new Date(epochDay * MS_PER_DAY).toISOString().slice(0, 10);
}

function hasCreds(): boolean {
  return !!(process.env.COMPOSER_KEY_ID && process.env.COMPOSER_SECRET);
}

async function fetchBacktest(
  symphonyId: string,
  creds: { keyId: string; secret: string },
): Promise<Array<{ date: string; value: number }>> {
  const resp = await fetch(`${COMPOSER_BASE_URL}/symphonies/${symphonyId}/backtest`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-api-key-id': creds.keyId,
      Authorization: `Bearer ${creds.secret}`,
    },
    body: JSON.stringify({
      capital: 100000,
      start_date: '2020-01-01',
      end_date: new Date().toISOString().slice(0, 10),
      slippage_percent: 0,
      spread_markup: 0,
      apply_reg_fee: false,
      apply_taf_fee: false,
      apply_subscription: 'none',
      backtest_version: 'v2',
      broker: 'alpaca',
    }),
  });

  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`Composer backtest ${symphonyId} failed (${resp.status}): ${text.slice(0, 200)}`);
  }

  const raw = (await resp.json()) as Record<string, unknown>;
  const dvmCapital = raw.dvm_capital as Record<string, Record<string, number>> | undefined;
  if (!dvmCapital) throw new Error(`No dvm_capital for ${symphonyId}`);

  const symphonyCapital = dvmCapital[symphonyId];
  if (!symphonyCapital) throw new Error(`dvm_capital missing key ${symphonyId}`);

  const epochDays = Object.keys(symphonyCapital)
    .map(Number)
    .filter((n) => !isNaN(n))
    .sort((a, b) => a - b);

  return epochDays
    .map((ed) => ({ date: epochDayToDateString(ed), value: symphonyCapital[String(ed)] }))
    .filter((v) => Number.isFinite(v.value) && v.value > 0);
}

/** Convert equity curve to daily return series. */
function curveToReturns(values: Array<{ date: string; value: number }>): {
  dates: string[];
  returns: number[];
} {
  const dates: string[] = [];
  const returns: number[] = [];
  for (let i = 1; i < values.length; i++) {
    const prev = values[i - 1].value;
    if (prev > 0) {
      dates.push(values[i].date);
      returns.push((values[i].value - prev) / prev);
    }
  }
  return { dates, returns };
}

/** Align multiple return series to common dates. */
function alignReturns(
  series: Array<{ dates: string[]; returns: number[] }>,
): { dates: string[]; aligned: number[][] } {
  // Build date→return maps
  const maps = series.map((s) => {
    const m = new Map<string, number>();
    s.dates.forEach((d, i) => m.set(d, s.returns[i]));
    return m;
  });

  // Find common dates
  let common = [...maps[0].keys()];
  for (let i = 1; i < maps.length; i++) {
    const set = new Set(maps[i].keys());
    common = common.filter((d) => set.has(d));
  }
  common.sort();

  const aligned = maps.map((m) => common.map((d) => m.get(d)!));
  return { dates: common, aligned };
}

/** Compute metrics from a daily return series for comparison. */
function computeMetrics(returns: number[]) {
  const totalReturn = returns.reduce((acc, r) => acc * (1 + r), 1) - 1;
  const years = returns.length / 252;
  const annualizedReturn = years > 0 ? Math.pow(1 + totalReturn, 1 / years) - 1 : 0;

  const mean = returns.reduce((a, b) => a + b, 0) / returns.length;
  const variance = returns.reduce((a, r) => a + (r - mean) ** 2, 0) / (returns.length - 1);
  const vol = Math.sqrt(variance) * Math.sqrt(252);
  const sharpeRatio = vol > 0 ? (mean * 252) / vol : 0;

  // Max drawdown
  let peak = 1;
  let maxDD = 0;
  let equity = 1;
  for (const r of returns) {
    equity *= 1 + r;
    if (equity > peak) peak = equity;
    const dd = (peak - equity) / peak;
    if (dd > maxDD) maxDD = dd;
  }

  return { totalReturn, annualizedReturn, sharpe: sharpeRatio, maxDrawdown: maxDD, volatility: vol };
}

// ── Tests ──

const skipMsg = 'Set COMPOSER_KEY_ID and COMPOSER_SECRET to run validation tests';

describe.skipIf(!hasCreds())('Rebalance Engine Validation', () => {
  const creds = {
    keyId: process.env.COMPOSER_KEY_ID!,
    secret: process.env.COMPOSER_SECRET!,
  };

  // Shared data fetched once
  let strategyData: Array<{ dates: string[]; returns: number[] }>;
  let alignedDates: string[];
  let alignedReturns: number[][];
  let benchmarkEWData: Array<{ date: string; value: number }>;
  let benchmarkIVData: Array<{ date: string; value: number }>;

  // Fetch all data up front (Composer API is slow)
  it('fetches strategy and benchmark data from Composer', async () => {
    const [sA, sB, sC, sD, bEW, bIV] = await Promise.all([
      fetchBacktest(STRATEGIES[0].id, creds),
      fetchBacktest(STRATEGIES[1].id, creds),
      fetchBacktest(STRATEGIES[2].id, creds),
      fetchBacktest(STRATEGIES[3].id, creds),
      fetchBacktest(BENCHMARKS.equalWeight.id, creds),
      fetchBacktest(BENCHMARKS.inverseVol.id, creds),
    ]);

    benchmarkEWData = bEW;
    benchmarkIVData = bIV;

    strategyData = [sA, sB, sC, sD].map(curveToReturns);
    const result = alignReturns(strategyData);
    alignedDates = result.dates;
    alignedReturns = result.aligned;

    console.log(`Aligned ${alignedDates.length} common trading days`);
    console.log(`Date range: ${alignedDates[0]} to ${alignedDates[alignedDates.length - 1]}`);
    for (let i = 0; i < STRATEGIES.length; i++) {
      console.log(`  ${STRATEGIES[i].name}: ${strategyData[i].returns.length} days raw`);
    }

    expect(alignedDates.length).toBeGreaterThan(100);
  }, 120_000);

  it('Test A: Equal-weight weekly matches Composer benchmark within 2%', () => {
    const config: RebalanceBacktestConfig = {
      allocationMethod: 'equal_weight',
      covarianceMethod: 'sample',
      ewmaHalfLife: 63,
      rebalanceFrequency: 'weekly',
      lookbackDays: 30,
      transactionCostBps: 0,
      initialCapital: 100000,
      minWeight: 0.02,
      maxWeight: 1.0,
      driftThreshold: 0.01,
    };

    // Run our engine
    const result = runRebalanceBacktest(config, alignedReturns, alignedReturns);

    // Compute benchmark metrics from Composer's equity curve
    const benchReturns = curveToReturns(benchmarkEWData);
    const benchMetrics = computeMetrics(benchReturns.returns);
    const ourMetrics = {
      totalReturn: result.totalReturn,
      annualizedReturn: result.annualizedReturn,
      sharpe: result.sharpe,
      maxDrawdown: result.maxDrawdown,
    };

    console.log('\n=== Test A: Equal Weight Weekly ===');
    console.log('Our engine:', ourMetrics);
    console.log('Composer:  ', benchMetrics);
    console.log(`Rebalance count: ${result.rebalanceCount}`);
    console.log(`Total return diff: ${((ourMetrics.totalReturn - benchMetrics.totalReturn) * 100).toFixed(2)}pp`);
    console.log(`Sharpe diff: ${(ourMetrics.sharpe - benchMetrics.sharpe).toFixed(4)}`);

    // Within 2% absolute for total return
    expect(Math.abs(ourMetrics.totalReturn - benchMetrics.totalReturn)).toBeLessThan(0.02);
    // Sharpe within 0.15
    expect(Math.abs(ourMetrics.sharpe - benchMetrics.sharpe)).toBeLessThan(0.15);
    // Max drawdown within 2pp
    expect(Math.abs(Math.abs(ourMetrics.maxDrawdown) - Math.abs(benchMetrics.maxDrawdown))).toBeLessThan(0.02);
  });

  it('Test B: Inverse-vol weekly 30d matches Composer benchmark within 5%', () => {
    const config: RebalanceBacktestConfig = {
      allocationMethod: 'inverse_volatility',
      covarianceMethod: 'sample',
      ewmaHalfLife: 63,
      rebalanceFrequency: 'weekly',
      lookbackDays: 30,
      transactionCostBps: 0,
      initialCapital: 100000,
      minWeight: 0.02,
      maxWeight: 1.0,
      driftThreshold: 0.01,
    };

    const result = runRebalanceBacktest(config, alignedReturns, alignedReturns);

    const benchReturns = curveToReturns(benchmarkIVData);
    const benchMetrics = computeMetrics(benchReturns.returns);
    const ourMetrics = {
      totalReturn: result.totalReturn,
      annualizedReturn: result.annualizedReturn,
      sharpe: result.sharpe,
      maxDrawdown: result.maxDrawdown,
    };

    console.log('\n=== Test B: Inverse Volatility Weekly 30d ===');
    console.log('Our engine:', ourMetrics);
    console.log('Composer:  ', benchMetrics);
    console.log(`Rebalance count: ${result.rebalanceCount}`);
    console.log(`Total return diff: ${((ourMetrics.totalReturn - benchMetrics.totalReturn) * 100).toFixed(2)}pp`);
    console.log(`Sharpe diff: ${(ourMetrics.sharpe - benchMetrics.sharpe).toFixed(4)}`);

    // Within 5% absolute for total return
    expect(Math.abs(ourMetrics.totalReturn - benchMetrics.totalReturn)).toBeLessThan(0.05);
    // Sharpe within 0.2
    expect(Math.abs(ourMetrics.sharpe - benchMetrics.sharpe)).toBeLessThan(0.2);
    // Max drawdown within 3pp
    expect(Math.abs(Math.abs(ourMetrics.maxDrawdown) - Math.abs(benchMetrics.maxDrawdown))).toBeLessThan(0.03);
  });

  it('Test C: EWMA half-life produces different weights for HRP', () => {
    const baseConfig: RebalanceBacktestConfig = {
      allocationMethod: 'hrp',
      covarianceMethod: 'ewma',
      ewmaHalfLife: 21,
      rebalanceFrequency: 'weekly',
      lookbackDays: 60,
      transactionCostBps: 0,
      initialCapital: 100000,
      minWeight: 0.02,
      maxWeight: 1.0,
      driftThreshold: 0.01,
    };

    const slowConfig: RebalanceBacktestConfig = {
      ...baseConfig,
      ewmaHalfLife: 126,
    };

    const fastResult = runRebalanceBacktest(baseConfig, alignedReturns, alignedReturns);
    const slowResult = runRebalanceBacktest(slowConfig, alignedReturns, alignedReturns);

    console.log('\n=== Test C: EWMA Half-Life Effect (HRP) ===');
    console.log('Fast (21d):', {
      totalReturn: fastResult.totalReturn,
      sharpe: fastResult.sharpe,
      rebalanceCount: fastResult.rebalanceCount,
    });
    console.log('Slow (126d):', {
      totalReturn: slowResult.totalReturn,
      sharpe: slowResult.sharpe,
      rebalanceCount: slowResult.rebalanceCount,
    });

    // Both should produce valid results
    expect(Number.isFinite(fastResult.totalReturn)).toBe(true);
    expect(Number.isFinite(slowResult.totalReturn)).toBe(true);
    expect(Number.isFinite(fastResult.sharpe)).toBe(true);
    expect(Number.isFinite(slowResult.sharpe)).toBe(true);

    // Different EWMA half-lives should produce different weight trajectories
    const lastFastWeights = fastResult.weightHistory[fastResult.weightHistory.length - 1].weights;
    const lastSlowWeights = slowResult.weightHistory[slowResult.weightHistory.length - 1].weights;

    const weightDiff = lastFastWeights.reduce(
      (sum, w, i) => sum + Math.abs(w - lastSlowWeights[i]),
      0,
    );

    console.log(`Weight diff (L1): ${weightDiff.toFixed(4)}`);
    console.log(`Fast weights: [${lastFastWeights.map(w => w.toFixed(4)).join(', ')}]`);
    console.log(`Slow weights: [${lastSlowWeights.map(w => w.toFixed(4)).join(', ')}]`);

    // EWMA half-life should cause some weight difference
    expect(weightDiff).toBeGreaterThan(0);
  });

  it('Buy-and-hold baseline is computed alongside rebalanced curve', () => {
    const config: RebalanceBacktestConfig = {
      allocationMethod: 'equal_weight',
      covarianceMethod: 'sample',
      ewmaHalfLife: 63,
      rebalanceFrequency: 'weekly',
      lookbackDays: 30,
      transactionCostBps: 0,
      initialCapital: 100000,
      minWeight: 0.02,
      maxWeight: 1.0,
      driftThreshold: 0.01,
    };

    const result = runRebalanceBacktest(config, alignedReturns, alignedReturns);

    // Buy-and-hold curve should exist and have same length as portfolio curve
    expect(result.buyAndHoldCurve.length).toBe(result.portfolioCurve.length);
    expect(result.buyAndHoldMetrics.totalReturn).not.toBe(0);
    expect(Number.isFinite(result.buyAndHoldMetrics.sharpe)).toBe(true);

    console.log('\n=== Buy-and-Hold vs Rebalanced ===');
    console.log('Rebalanced:', { totalReturn: result.totalReturn, sharpe: result.sharpe });
    console.log('Buy & Hold:', result.buyAndHoldMetrics);
  });
});
