import { describe, expect, it } from 'vitest';
import * as nq from '../src/index';
import c from './fixtures/strategy_replay_v1.json';

function stopFactory() {
  let stopped = false;
  return (state: nq.ReplayState) => {
    stopped ||= state.drawdown <= c.stopDrawdown;
    return stopped ? [0, 0] : c.target;
  };
}

describe('strategyReplay', () => {
  it('isolates the drawdown stop and compares decisions under the same execution', () => {
    const run = (scenarios: nq.ExecutionScenario[]) =>
      nq.strategyReplay(c.assetReturns, stopFactory, {
        horizons: c.horizons, initialEquity: c.initialEquity, scenarios, trace: true,
      });
    const r = run(c.scenarios);
    expect(run(c.scenarios.slice().reverse()).scenarios.reverse()).toEqual(r.scenarios);
    expect(r.baseline.netReturns).toEqual(c.baselineNet);
    expect(r.baseline.bars[0].equity).toBe(950);
    const [delay, miss, half, closed] = r.scenarios;
    expect(delay.replayed.netReturns).toEqual(c.adaptiveDelayNet);
    expect(delay).toMatchObject({ changedDecisions: 4, firstChangedBar: 1 });
    const compound = (net: number[]) => net.reduce((x, y) => x * (1 + y), 1) - 1;
    expect(delay.fixed.totalReturn).toBeCloseTo(compound(c.fixedDelayNet), 13);
    expect(delay.feedbackReturnDelta).toBeCloseTo(compound(c.adaptiveDelayNet) - compound(c.fixedDelayNet), 13);
    expect(delay.replayed.risk.horizons).toEqual(nq.horizonRisk(c.adaptiveDelayNet, { horizons: c.horizons }));
    expect(miss.replayed.netReturns).toEqual(c.adaptiveMissedShortNet);
    expect(miss.replayed.bars[0].fills).toEqual([0.5, 0]);
    expect(miss.fixed.totalReturn).toBeCloseTo(-0.03, 13);
    expect(half.replayed.bars[0].held).toEqual([0.25, -0.25]);
    expect(half.replayed.bars[0].executionCost).toBeCloseTo(0.00025, 13);
    expect(closed.replayed.totalTradedNotional).toBe(0);
    expect(closed.feedbackReturnDelta).toBe(0);
  });

  it('keeps drift on no order and exposes only completed bars', () => {
    const seen: nq.ReplayState[] = [];
    const factory = () => (s: nq.ReplayState) => {
      seen.push(s);
      return s.bar === 0 ? [0.5] : s.bar === 1 ? null : [0];
    };
    const r = nq.strategyReplay([[0.2], [-0.1], [0.3]], factory, {
      horizons: [1], initialEquity: 100, scenarios: [], trace: true,
    }).baseline;
    expect(seen[0]).toEqual({ bar: 0, equity: 100, peakEquity: 100, drawdown: 0, weights: [0], previous: null });
    expect(seen[1].previous).toEqual(r.bars[0]);
    expect(seen[1].weights[0]).toBeCloseTo(60 / 110, 13);
    expect(seen[2].peakEquity).toBeCloseTo(110, 12);
    expect(seen[2].equity).toBeCloseTo(104, 12);
    expect(seen[2].drawdown).toBeCloseTo(104 / 110 - 1, 13);
    expect(r.tradedNotional.slice(0, 2)).toEqual([0.5, 0]);
    expect(r.bars[1].sourceBar).toBeNull();
    expect(r.bars[2].fills[0]).toBeCloseTo(-54 / 104, 13);
    expect(r.risk.totalReturn).toBeCloseTo(0.04, 13);
  });

  it('reacts to a missed hedge even on a flat bar', () => {
    const r = nq.strategyReplay([[0, 0], [-0.2, 0.1]], () => s =>
      s.previous?.fills[1] === 0 ? [0, 0] : [1, -1], {
      horizons: [1], scenarios: [{ name: 'reject', fillFraction: [[1, 0], [1, 1]] }], trace: true,
    }).scenarios[0];
    expect(r.firstChangedBar).toBe(1);
    expect(r.replayed.bars[1].fills).toEqual([-1, 0]);
    expect(r.fixed.totalReturn).toBeCloseTo(-0.3, 13);
    expect(r.feedbackReturnDelta).toBeCloseTo(0.3, 13);
  });

  it('fills a delayed reversal at execution-time NAV and charges the actual short', () => {
    const targets = [[-1], [1], null, [0]];
    const path = nq.strategyReplay([[0.01], [0.1], [0], [0]], () => s => targets[s.bar], {
      horizons: [1], initialEquity: 1000, costBps: 10, shortBorrowBpsPerBar: 5, trace: true,
      scenarios: [{ name: 'lag', delayBars: 1, extraCostBps: 10, fillFraction: [[0], [1], [0.5], [1]] }],
    }).scenarios[0];
    expect(path).toMatchObject({ changedDecisions: 0, firstChangedBar: null });
    const [first, short, flip, last] = path.replayed.bars;
    expect(first).toMatchObject({ sourceBar: null, held: [0] });
    expect(short).toMatchObject({ dueTarget: [-1], target: [1], sourceBar: 0, executionCost: 0.002, borrowCost: 0.0005 });
    expect(short.equity).toBeCloseTo(897.5, 12);
    const dollars = (897.5 + 1100) / 2;
    expect(flip.fills[0]).toBeCloseTo(dollars / 897.5, 13);
    expect(flip.held[0]).toBeCloseTo((dollars - 1100) / 897.5, 13);
    expect(flip.equity).toBeCloseTo(897.5 - dollars * 0.002 - (1100 - dollars) * 0.0005, 12);
    expect(last).toMatchObject({ dueTarget: null, fills: [0], target: [0] });
    expect(last.held[0]).toBeLessThan(0);
  });

  it('copies queued targets, market data and options before user code can mutate them', () => {
    const market = [[0.1], [0.2], [-0.2]], target = [0], horizons = [1];
    const r = nq.strategyReplay(market, () => s => {
      market[1][0] = 0.9;
      horizons[0] = 4;
      target[0] = s.bar === 0 ? 1 : -1;
      expect(Object.isFrozen(s.weights)).toBe(true);
      if (s.previous) expect(Object.isFrozen(s.previous.assetReturns)).toBe(true);
      return target;
    }, { horizons, trace: true });
    target[0] = 0;
    expect(r.scenarios[0].replayed.netReturns).toEqual([0, 0.2, 0.2]);
    expect(r.baseline.bars[0].target).toEqual([1]);
    expect(r.baseline.bars[1].assetReturns).toEqual([0.2]);
  });

  it('matches the scheduled report on turnover, risk, reversals and delayed execution', () => {
    const weights = Array.from({ length: 2520 }, (_, i) => i % 2 ? [-1, 1] : [1, -1]);
    const assetReturns = weights.map((_, i) => i % 2 ? [0.0001, -0.0002] : [0.0002, -0.0001]);
    const options = { costBps: 0.1, shortBorrowBpsPerBar: 0.01, horizons: [1, 12] };
    const old = nq.strategyFragilityReport({ weights, assetReturns, ...options }, options);
    const r = nq.strategyReplay(assetReturns, () => s => weights[s.bar], options);
    expect(r.baseline.netReturns).toEqual(old.netReturns);
    expect(r.baseline.risk).toEqual(old.baseline);
    expect(r.baseline.positions).toEqual(old.positions);
    expect(r.baseline.positions.sideFlips).toBe(5038);
    expect(r.scenarios[0].fixed).toEqual(old.delayed);
    expect(r.scenarios[0].replayed.risk).toEqual(old.delayed);
    expect(r.baseline.bars).toEqual([]);
  });

  it('lets fee drag trigger an equity limit and avert fixed-path ruin', () => {
    const result = nq.strategyReplay([[0], [0.49]], () => s =>
      s.bar === 0 ? [1] : s.equity < 100 ? [0] : [-2], {
      initialEquity: 100, scenarios: [{ name: 'fees', extraCostBps: 100 }], horizons: [1], trace: true,
    });
    const row = result.scenarios[0];
    expect(result.baseline.risk.totalReturn).toBeCloseTo(-0.98, 13);
    expect(row.fixed.ruinBar).toBe(1);
    expect(row.firstChangedBar).toBe(1);
    expect(row.replayed.bars[0].equity).toBe(99);
    expect(row.replayed.bars[1].target).toEqual([0]);
    expect(row.replayed.risk.totalReturn).toBeCloseTo(-0.02, 13);
    expect(row.feedbackReturnDelta).toBeNull();
  });

  it('stops only the insolvent run', () => {
    const r = nq.strategyReplay([[0], [0.6], [0.1]], () => s => [s.bar === 0 ? -2 : 0], {
      horizons: [1, 3], trace: true, scenarios: [{ name: 'late', delayBars: 1 }, { name: 'control' }],
    });
    const [failed, control] = r.scenarios;
    expect(failed.replayed.risk.ruinBar).toBe(1);
    expect(failed.feedbackReturnDelta).toBeNull();
    expect(failed.replayed.bars).toHaveLength(2);
    expect(failed.replayed.bars[1].equity).toBeLessThan(0);
    expect(control.replayed).toEqual(r.baseline);
    expect(() => nq.strategyReplay([[0], [0.6]], () => () => [-2], { horizons: [1] })).toThrow(/insolvent at bar 1/);
  });

  it('prevalidates scenarios and market data before making any decisions', () => {
    const factory = () => { throw Error('unexpected factory'); };
    for (const scenarios of [
      [{ name: '' }], [{ name: 'x' }, { name: 'x' }], [{ name: 'x', delayBars: -1 }],
      [{ name: 'x', delayBars: 0.2 }], [{ name: 'x', extraCostBps: -2 }], [{ name: 'x', fillFraction: 1.1 }],
      [{ name: 'x', fillFraction: [[1, 1]] }], [{ name: 'x', fillFraction: [[NaN]] }],
    ]) {
      expect(() => nq.strategyReplay([[0]], factory, { horizons: [1], scenarios })).toThrow(nq.MetricsError);
    }
    for (const data of [[], [[NaN]], [[-1.1]], [[1], []]]) {
      expect(() => nq.strategyReplay(data, factory, { horizons: [1] })).toThrow(nq.MetricsError);
    }
    expect(() => nq.strategyReplay([[0]], factory, { horizons: [1], initialEquity: 0 })).toThrow(nq.MetricsError);
    expect(() => nq.strategyReplay([[0]], factory, { horizons: [1] })).toThrow('unexpected factory');
    for (const bad of [[1, 2], [NaN], [Infinity], [], Array<number>(1)]) {
      expect(() => nq.strategyReplay([[0]], () => () => bad, { horizons: [1] })).toThrow(/bar 0/);
    }
  });
});
