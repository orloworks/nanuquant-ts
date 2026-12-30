import { MetricsError } from '../exceptions';
import { horizonRisk, type HorizonRisk, type HorizonRiskOptions } from './horizon';
import { recovery, type PathEpisode } from './paths';
import { toDrawdownSeries } from './risk';
import { counterexampleSearch, type CounterexampleResult } from './search';
import { reverseStressTest, type ReverseStressResult } from './stress';
import { validateReturns } from './validation';

export interface StrategyPositions {
  /** Signed start-of-bar weights and same-bar returns, both [bar][asset]. */
  weights: readonly (readonly number[])[];
  assetReturns: readonly (readonly number[])[];
  costBps?: number;
  shortBorrowBpsPerBar?: number;
}

export interface StrategyFragilityOptions extends HorizonRiskOptions {
  removeBest?: number;
  /** Sum of absolute fills / opening NAV per bar, only for realized net returns. */
  tradedNotional?: number[];
  extraCostBps?: number;
  stressReturns?: number[];
  lossBudget?: number;
  /** Opt in only for a daily strategy with a finite default 24-metric profile. */
  dailySearchBudget?: number;
}

/** Exposure per bar and additive contributions in starting-NAV units of each bar. */
export interface PositionSummary {
  activeBars: number;
  longShortBars: number;
  sideFlips: number;
  meanGross: number;
  peakGross: number;
  meanNet: number;
  meanShort: number;
  longContribution: number;
  shortContribution: number;
  executionCost: number;
  borrowCost: number;
}

export interface FragilityScenario {
  totalReturn: number | null;
  deepest: PathEpisode | null;
  longestUnderwater: number | null;
  horizons: HorizonRisk[];
  /** First insolvent bar. A failed scenario has no full-path statistics. */
  ruinBar: number | null;
}

export interface TradingActivity {
  tradedNotional: number[];
  totalTradedNotional: number;
  tradingBars: number;
  breakEvenExtraBps: number | null;
  extraCostBps: number;
  atExtraCost: FragilityScenario;
}

export interface StrategyFragilityReport {
  netReturns: number[];
  baseline: FragilityScenario;
  bestBars: number[];
  withoutBest: FragilityScenario;
  trading: TradingActivity | null;
  positions: PositionSummary | null;
  delayed: FragilityScenario | null;
  reverseStress: ReverseStressResult[];
  dailySearch: CounterexampleResult | null;
}

export function nonnegative(value: number): number {
  if (!Number.isFinite(value) || value < 0) throw new MetricsError('Costs must be finite and nonnegative');
  return value;
}

function bars(series: number[]): number[] {
  if (!Array.isArray(series)) throw new TypeError('Expected an array of returns');
  const data = validateReturns(series, { dropNaN: false });
  if (!data.every(Number.isFinite)) throw new MetricsError('Expected complete, finite bars');
  return data;
}

/** Internal settlement shared by scheduled targets and strategy callbacks. */
export class PositionBook {
  private readonly rate: number;
  private readonly borrow: number;
  drift: number[];
  readonly net: number[] = [];
  readonly traded: number[] = [];
  private activeBars = 0;
  private longShortBars = 0;
  private sideFlips = 0;
  private grossSum = 0;
  private peakGross = 0;
  private netSum = 0;
  private shortSum = 0;
  private longContribution = 0;
  private shortContribution = 0;
  private executionCost = 0;
  private borrowCost = 0;

  constructor(width: number, costBps: number, borrowBps: number) {
    this.rate = nonnegative(costBps) / 10000;
    this.borrow = nonnegative(borrowBps) / 10000;
    this.drift = Array<number>(width).fill(0);
  }

  settle(held: readonly number[], moves: readonly number[]) {
    const width = this.drift.length;
    if (!Array.isArray(held) || !Array.isArray(moves) || held.length !== width || moves.length !== width) {
      throw new MetricsError('Expected the same number of assets in each row');
    }
    let buy = 0, sell = 0, longPnl = 0, shortPnl = 0, flow = 0;
    for (let j = 0; j < width; j++) {
      const weight = held[j], move = moves[j], start = this.drift[j];
      if (!Number.isFinite(weight) || !Number.isFinite(move) || move < -1) {
        throw new MetricsError('Expected finite weights and asset returns at or above -1');
      }
      flow += Math.abs(weight - start);
      if ((start < 0 && weight > 0) || (start > 0 && weight < 0)) this.sideFlips++;
      if (weight > 0) {
        buy += weight;
        longPnl += weight * move;
      } else if (weight < 0) {
        sell -= weight;
        shortPnl += weight * move;
      }
    }
    const gross = buy + sell, fee = flow * this.rate, funding = sell * this.borrow;
    const result = longPnl + shortPnl - fee - funding;
    if (![flow, gross, result].every(Number.isFinite)) throw new MetricsError('Nonfinite position calculation');
    this.net.push(result);
    this.traded.push(flow);
    if (result > -1) {
      this.drift = held.map((w, j) => w * (1 + moves[j]) / (1 + result));
      if (!this.drift.every(Number.isFinite)) throw new MetricsError('Nonfinite drifted position');
    }
    if (gross > 0) this.activeBars++;
    if (buy > 0 && sell > 0) this.longShortBars++;
    this.grossSum += gross;
    this.peakGross = Math.max(this.peakGross, gross);
    this.netSum += buy - sell;
    this.shortSum += sell;
    this.longContribution += longPnl;
    this.shortContribution += shortPnl;
    this.executionCost += fee;
    this.borrowCost += funding;
    return { result, fee, funding };
  }

  summary(): PositionSummary {
    const n = this.net.length;
    const summary = {
      activeBars: this.activeBars, longShortBars: this.longShortBars, sideFlips: this.sideFlips,
      meanGross: this.grossSum / n, peakGross: this.peakGross, meanNet: this.netSum / n,
      meanShort: this.shortSum / n, longContribution: this.longContribution, shortContribution: this.shortContribution,
      executionCost: this.executionCost, borrowCost: this.borrowCost,
    };
    if (!Object.values(summary).every(Number.isFinite)) throw new MetricsError('Nonfinite position summary');
    return summary;
  }
}

function model(book: StrategyPositions, lag: boolean) {
  const { weights, assetReturns, costBps = 0, shortBorrowBpsPerBar = 0 } = book;
  if (!Array.isArray(weights) || !Array.isArray(assetReturns) || weights.length !== assetReturns.length ||
      !Array.isArray(weights[0]) || !weights[0].length) {
    throw new MetricsError('Expected aligned nonempty bar-by-asset matrices');
  }
  const width = weights[0].length;
  const ledger = new PositionBook(width, costBps, shortBorrowBpsPerBar);
  const flat = ledger.drift;
  for (let i = 0; i < weights.length; i++) {
    const held = lag ? (i === 0 ? flat : weights[i - 1]) : weights[i];
    const { result } = ledger.settle(held, assetReturns[i]);
    if (result <= -1) {
      if (lag) break;
      throw new MetricsError(`Baseline insolvent at bar ${i}`);
    }
  }
  return { net: ledger.net, traded: ledger.traded, summary: ledger.summary() };
}

export function scenario(net: number[], options: HorizonRiskOptions): FragilityScenario {
  let wealth = 1;
  for (let i = 0; i < net.length; i++) {
    if (!Number.isFinite(net[i])) throw new MetricsError('Nonfinite scenario return');
    if (net[i] <= -1) {
      return { totalReturn: null, deepest: null, longestUnderwater: null, horizons: [], ruinBar: i };
    }
    wealth *= 1 + net[i];
    if (!Number.isFinite(wealth) || wealth === 0) throw new MetricsError('Cannot resolve wealth at this scale');
  }
  const horizons = horizonRisk(net, options);
  return { totalReturn: wealth - 1, ...recovery(net), horizons, ruinBar: null };
}

function breakEven(net: number[], flow: number[], gain: number): number | null {
  if (!flow.some(t => t > 0)) return null;
  if (gain <= 0) return 0;
  // Extra cost c multiplies wealth by product(1 - c * q).
  // Bound the root using log(1 - x) <= -x and the first insolvent bar.
  const q = flow.map((t, i) => t / (1 + net[i])).filter(x => x > 0);
  const profit = Math.log1p(gain);
  const sum = q.reduce((s, x) => s + x, 0);
  let lo = 0, hi = Math.min(profit / sum, 1 / q.reduce((max, x) => Math.max(max, x), 0));
  if (!Number.isFinite(sum) || !Number.isFinite(hi * 10000)) {
    throw new MetricsError('Cannot resolve break-even cost at this scale');
  }
  for (let step = 0; step < 44; step++) {
    const mid = (lo + hi) / 2;
    let loss = 0;
    for (const x of q) loss -= Math.log1p(-mid * x);
    if (profit > loss) lo = mid;
    else hi = mid;
  }
  return hi * 10000;
}

function recoverySource(net: number[], longest: number, budget: number): number | undefined {
  const dd = toDrawdownSeries(net);
  let run = 0;
  for (let i = 0; i < dd.length; i++) {
    if (dd[i] < 0) run++;
    else {
      if (run === longest && run && i + budget < net.length) return i;
      run = 0;
    }
  }
  return undefined; // use the search's largest-gain rule
}

/**
 * Diagnose net returns or replay signed targets from flat at the caller's bar frequency.
 * Zero the best positive bars in place. Charge 1 additional bp by default at fixed
 * turnover if available. For positions, independently delay targets by one bar and
 * recompute all trades, fees and borrow. Optional daily search reorders realized P&L.
 */
export function strategyFragilityReport(
  strategy: number[] | StrategyPositions, options: StrategyFragilityOptions,
): StrategyFragilityReport {
  const { removeBest = 1, tradedNotional, extraCostBps, stressReturns, lossBudget, dailySearchBudget } = options;
  if (!Number.isSafeInteger(removeBest) || removeBest < 1) {
    throw new MetricsError('Expected a positive integer number of best bars');
  }
  if ((stressReturns === undefined) !== (lossBudget === undefined)) {
    throw new MetricsError('Provide stress returns and loss budget together');
  }
  let net: number[], flow: number[] | undefined;
  let positions: PositionSummary | null = null, delayed: FragilityScenario | null = null;
  if (Array.isArray(strategy)) {
    net = bars(strategy);
    if (tradedNotional !== undefined) {
      flow = bars(tradedNotional);
      if (flow.length !== net.length || flow.some(x => x < 0)) {
        throw new MetricsError('Expected one nonnegative traded notional per bar');
      }
    } else if (extraCostBps !== undefined) throw new MetricsError('Extra costs require traded notional or positions');
  } else {
    if (tradedNotional !== undefined) throw new MetricsError('Provide observed turnover only with net returns');
    const result = model(strategy, false);
    net = result.net;
    flow = result.traded;
    positions = result.summary;
    delayed = scenario(model(strategy, true).net, options);
  }
  const baseline = scenario(net, options);
  if (baseline.ruinBar !== null) throw new MetricsError(`Baseline insolvent at bar ${baseline.ruinBar}`);
  let trading: TradingActivity | null = null;
  if (flow) {
    const bps = nonnegative(extraCostBps === undefined ? 1 : extraCostBps);
    const total = flow.reduce((sum, t) => sum + t, 0);
    if (!Number.isFinite(total)) throw new MetricsError('Nonfinite total traded notional');
    const stressed = net.map((x, i) => x - flow[i] * (bps / 10000));
    trading = {
      tradedNotional: flow, totalTradedNotional: total, tradingBars: flow.filter(t => t > 0).length,
      breakEvenExtraBps: breakEven(net, flow, baseline.totalReturn ?? 0),
      extraCostBps: bps, atExtraCost: scenario(stressed, options),
    };
  }
  const bestBars = net.map((_, i) => i).filter(i => net[i] > 0)
    .sort((a, b) => net[b] - net[a]).slice(0, removeBest);
  const trimmed = net.slice();
  for (const i of bestBars) trimmed[i] = 0;
  const withoutBest = scenario(trimmed, options);
  let reverseStress: ReverseStressResult[] = [];
  if (stressReturns !== undefined && lossBudget !== undefined) {
    const other = bars(stressReturns);
    reverseStress = options.horizons.map(horizon =>
      reverseStressTest(net, other, { horizon, confidence: options.confidence, lossBudget }));
  }
  let dailySearch: CounterexampleResult | null = null;
  if (dailySearchBudget !== undefined) {
    if (!Number.isSafeInteger(dailySearchBudget) || dailySearchBudget < 1) {
      throw new MetricsError('Expected a positive integer daily search budget');
    }
    const moveIndex = recoverySource(net, baseline.longestUnderwater ?? 0, dailySearchBudget);
    dailySearch = counterexampleSearch(net, {
      horizons: options.horizons, confidence: options.confidence, maxCandidates: dailySearchBudget, moveIndex,
    });
  }
  return { netReturns: net, baseline, bestBars, withoutBest, trading, positions, delayed, reverseStress, dailySearch };
}
