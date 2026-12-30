import { describe, expect, it } from 'vitest';
import * as nq from '../src/index';
import fixture from './fixtures/strategy_fragility_v1.json';

// An independent account with dollar positions, cash, and explicit fees.
function ledger(delay: number) {
  const c = fixture.positions;
  let nav = 1000, prior = [0, 0];
  const net: number[] = [], flow: number[] = [];
  c.assetReturns.forEach((moves, i) => {
    const target = (c.weights[i - delay] ?? [0, 0]).map(w => w * nav);
    const fills = target.reduce((t, x, j) => t + Math.abs(x - prior[j]), 0);
    const fee = fills * c.costBps / 10000;
    const borrow = target.reduce((s, x) => s + Math.max(-x, 0), 0) * c.shortBorrowBpsPerBar / 10000;
    const cash = nav - target[0] - target[1] - fee - borrow;
    prior = target.map((x, j) => x * (1 + moves[j]));
    const end = cash + prior[0] + prior[1];
    net.push(end / nav - 1);
    flow.push(fills / nav);
    nav = end;
  });
  return { net, flow, total: nav / 1000 - 1 };
}

describe('strategyFragilityReport', () => {
  it('rebalances a market-neutral book and reprices trades after delaying all targets', () => {
    const book = structuredClone(fixture.positions), options = fixture.options;
    const r = nq.strategyFragilityReport(book, options);
    expect(nq.strategyFragilityReport(book, options)).toEqual(r);
    const { net, flow, total } = ledger(0);
    const volume = flow.reduce((s, x) => s + x, 0);
    net.forEach((x, i) => {
      expect(r.netReturns[i]).toBeCloseTo(x, 13);
      expect(r.trading!.tradedNotional[i]).toBeCloseTo(flow[i], 13);
    });
    expect(r.trading!.tradingBars).toBe(6);
    expect(r.trading!.totalTradedNotional).toBeCloseTo(volume, 13);
    expect(r.positions).toMatchObject({
      activeBars: 4, longShortBars: 4, sideFlips: 2, meanGross: 1, peakGross: 2, meanNet: 0, meanShort: 0.5,
    });
    expect(r.positions!.longContribution).toBeCloseTo(0.045, 13);
    expect(r.positions!.shortContribution).toBeCloseTo(-0.035, 13);
    expect(r.positions!.executionCost).toBeCloseTo(volume * 0.0005, 13);
    expect(r.positions!.borrowCost).toBeCloseTo(0.0003, 13);
    expect(r.baseline.totalReturn).toBeCloseTo(total, 13);
    expect(r.bestBars).toEqual([3]);
    expect(r.withoutBest.totalReturn).toBeCloseTo((1 + total) / (1 + net[3]) - 1, 13);
    expect(r.delayed!.totalReturn).toBeCloseTo(ledger(1).total, 13);
    const shocked = net.reduce((v, x, i) => v * (1 + x - flow[i] / 1000), 1) - 1;
    expect(r.trading!.atExtraCost.totalReturn).toBeCloseTo(shocked, 13);
    expect(shocked).toBeLessThan(0);
    expect(total).toBeGreaterThan(0);
    const rate = r.trading!.breakEvenExtraBps! / 10000;
    expect(rate).toBeGreaterThan(0);
    expect(rate).toBeLessThan(0.001);
    expect(net.reduce((v, x, i) => v * (1 + x - flow[i] * rate), 1)).toBeCloseTo(1, 13);
    r.baseline.horizons.forEach((row, i) => {
      expect(row.expectedShortfall).toBeCloseTo(r.reverseStress[i].baselineEs, 13);
      expect(r.reverseStress[i]).toEqual(nq.reverseStressTest(r.netReturns, options.stressReturns, {
        horizon: row.horizon, confidence: options.confidence, lossBudget: options.lossBudget,
      }));
    });
    expect(book).toEqual(fixture.positions);
    book.weights[0][0] = 0;
    expect(nq.strategyFragilityReport(book, options).netReturns).not.toEqual(r.netReturns);
  });

  it('charges actual round trips on already-net P&L, preserving bars and breaking ties by time', () => {
    const { netReturns, tradedNotional, extraCostBps, stressedReturns } = structuredClone(fixture.fills);
    const r = nq.strategyFragilityReport(netReturns, { horizons: [1, 2], tradedNotional, extraCostBps });
    expect(r.bestBars).toEqual([0]);
    expect(r.withoutBest.horizons[1].validWindows).toBe(4);
    expect(r.trading!.tradingBars).toBe(4);
    expect(r.trading!.totalTradedNotional).toBe(10);
    const shocked = stressedReturns.reduce((v, x) => v * (1 + x), 1) - 1;
    expect(r.trading!.atExtraCost.totalReturn).toBeCloseTo(shocked, 13);
    expect(r.trading!.atExtraCost.horizons[1].worstStart).toBe(3);
    expect(r).toMatchObject({ positions: null, delayed: null, dailySearch: null, reverseStress: [] });
    expect(netReturns).toEqual(fixture.fills.netReturns);
    expect(tradedNotional).toEqual(fixture.fills.tradedNotional);
    expect(nq.strategyFragilityReport(netReturns, { horizons: [1], removeBest: 10 }).bestBars).toEqual([0, 2]);
    netReturns[0] = 0;
    tradedNotional[0] = 0;
    expect(r.netReturns[0]).toBe(0.002);
    expect(r.trading!.tradedNotional[0]).toBe(2);
  });

  it('allows leveraged shorts and identifies insolvent scenarios', () => {
    const r = nq.strategyFragilityReport({ weights: [[-2], [0]], assetReturns: [[-0.1], [0.6]] }, { horizons: [1] });
    expect(r.netReturns).toEqual([0.2, 0]);
    expect(r.positions!.meanNet).toBe(-1);
    expect(r.delayed).toEqual({ totalReturn: null, deepest: null, longestUnderwater: null, horizons: [], ruinBar: 1 });
    expect(r.trading!.extraCostBps).toBe(1);
    const s = nq.strategyFragilityReport([0], { horizons: [1], tradedNotional: [100], extraCostBps: 100 });
    expect(s.trading!.atExtraCost.ruinBar).toBe(0);
    expect(s.withoutBest).toEqual(s.baseline);
  });

  it('charges entry only for a full long and leaves missing activity unavailable', () => {
    const r = nq.strategyFragilityReport({ weights: [[1], [1]], assetReturns: [[0.1], [-0.1]] }, { horizons: [2] });
    expect(r.trading!.tradedNotional).toEqual([1, 0]);
    expect(r.delayed!.totalReturn).toBeCloseTo(-0.1, 13);
    const losses = nq.strategyFragilityReport([-0.1, 0, -0.1], { horizons: [2] });
    expect(losses.baseline.deepest!.open).toBe(true);
    expect(losses.baseline.longestUnderwater).toBe(3);
    expect(losses.trading).toBeNull();
    expect(losses.bestBars).toEqual([]);
    expect(losses.withoutBest).toEqual(losses.baseline);
  });

  it('prefers the first longest recovery then falls back to the largest gain for daily search', () => {
    const net = [-0.01, 0.02, 0.01, -0.005, 0.01, -0.01, 0.03, -0.02];
    const r = nq.strategyFragilityReport(net, { horizons: [1], dailySearchBudget: 3 });
    expect(r.dailySearch!.move).toEqual([1, 3]);
    expect(r.dailySearch!.comparison!.changedMetrics).toEqual([]);
    expect(r.dailySearch!.comparison!.after.longestUnderwater).toBeGreaterThan(r.baseline.longestUnderwater!);
    expect(nq.strategyFragilityReport(net, { horizons: [1], dailySearchBudget: 8 }).dailySearch!.moveIndex).toBe(6);
  });

  it('includes untraded gains in compounded break-even cost', () => {
    const threshold = (net: number[], tradedNotional: number[]) =>
      nq.strategyFragilityReport(net, { horizons: [1], tradedNotional }).trading!.breakEvenExtraBps;
    expect(threshold([0.1, 0.1], [1, 0])).toBeCloseTo(10000 * (1.1 - 1 / 1.1), 8);
    expect(threshold([0.01, -0.01], [1, 1])).toBe(0);
    expect(threshold([0.1], [0])).toBeNull();
  });

  it('rejects conflicting or unaligned inputs, invalid costs and baseline ruin', () => {
    for (const opts of [
      { removeBest: 0 }, { removeBest: 1.2 }, { dailySearchBudget: -1 }, { tradedNotional: [1] },
      { tradedNotional: [0, -1] }, { extraCostBps: 1 }, { tradedNotional: [1, 1], extraCostBps: Infinity },
      { stressReturns: [-0.1] }, { lossBudget: 0.1 }, { stressReturns: [NaN], lossBudget: 0.1 },
    ]) {
      expect(() => nq.strategyFragilityReport([0, -0.1], { horizons: [1], ...opts })).toThrow(nq.MetricsError);
    }
    for (const data of [
      [0, NaN], [-1], [1e308, 1e308],
      { weights: [[1], [2]], assetReturns: [[0]] },
      { weights: [[1], []], assetReturns: [[0], [1]] },
      { weights: [[1]], assetReturns: [[-1.1]] },
      { weights: [[2]], assetReturns: [[-0.5]] },
      { weights: [[Infinity]], assetReturns: [[0]] },
      { weights: [[1]], assetReturns: [[0]], costBps: -1 },
    ]) {
      expect(() => nq.strategyFragilityReport(data, { horizons: [1] })).toThrow(nq.MetricsError);
    }
    expect(() => nq.strategyFragilityReport(fixture.positions, { horizons: [1], tradedNotional: [1] })).toThrow(nq.MetricsError);
  });
});
