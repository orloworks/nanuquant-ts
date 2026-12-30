import { MetricsError } from '../exceptions';
import {
  nonnegative, PositionBook, scenario, type FragilityScenario, type PositionSummary,
} from './fragilityReport';
import { horizonInputs, type HorizonRiskOptions } from './horizon';

export interface ExecutionScenario {
  name: string;
  delayBars?: number;
  extraCostBps?: number;
  /** Scalar or [execution bar][asset]. Unfilled quantities expire. */
  fillFraction?: number | readonly (readonly number[])[];
}

export interface StrategyReplayOptions extends HorizonRiskOptions {
  scenarios?: readonly ExecutionScenario[];
  initialEquity?: number;
  costBps?: number;
  shortBorrowBpsPerBar?: number;
  trace?: boolean;
}

/** A completed bar. Signed fills and holdings are fractions of opening equity. */
export interface ReplayBar {
  readonly bar: number;
  readonly assetReturns: readonly number[];
  readonly target: readonly number[] | null;
  readonly sourceBar: number | null;
  readonly dueTarget: readonly number[] | null;
  readonly fills: readonly number[];
  readonly held: readonly number[];
  readonly executionCost: number;
  readonly borrowCost: number;
  readonly netReturn: number;
  readonly equity: number;
}

export interface ReplayState {
  readonly bar: number;
  readonly equity: number;
  readonly peakEquity: number;
  readonly drawdown: number;
  readonly weights: readonly number[];
  readonly previous: ReplayBar | null;
}

export interface ReplayRun {
  risk: FragilityScenario;
  positions: PositionSummary;
  netReturns: number[];
  tradedNotional: number[];
  totalTradedNotional: number;
  bars: ReplayBar[];
}

export interface ReplayComparison {
  name: string;
  fixed: FragilityScenario;
  replayed: ReplayRun;
  changedDecisions: number;
  firstChangedBar: number | null;
  feedbackReturnDelta: number | null;
}

export interface StrategyReplay {
  baseline: ReplayRun;
  scenarios: ReplayComparison[];
}

type Vector = readonly number[];
type Target = Vector | null;
type Execution = { name: string; delay: number; cost: number; fractions: number | readonly Vector[] };

function matrix(rows: readonly Vector[], fills: boolean): Vector[] {
  if (!Array.isArray(rows) || !Array.isArray(rows[0]) || !rows[0].length) {
    throw new MetricsError('Expected a nonempty bar-by-asset matrix');
  }
  const width = rows[0].length;
  return Array.from(rows, row => {
    if (!Array.isArray(row) || row.length !== width) throw new MetricsError('Expected a rectangular matrix');
    const copy: number[] = Array.from(row);
    for (const x of copy) {
      if (!Number.isFinite(x) || (fills ? x < 0 || x > 1 : x < -1)) {
        throw new MetricsError('Expected finite returns >= -1 and fill fractions in [0, 1]');
      }
    }
    return Object.freeze(copy);
  });
}

function execution(spec: ExecutionScenario, market: Vector[], cost: number): Execution {
  if (typeof spec?.name !== 'string' || !spec.name.trim()) {
    throw new MetricsError('Each execution scenario requires a name');
  }
  const { name, delayBars = 0, extraCostBps = 0, fillFraction = 1 } = spec;
  if (!Number.isSafeInteger(delayBars) || delayBars < 0) {
    throw new MetricsError('Expected a nonnegative integer delay');
  }
  const fractions = typeof fillFraction === 'number' ? fillFraction : matrix(fillFraction, true);
  if (typeof fractions === 'number') {
    if (!Number.isFinite(fractions) || fractions < 0 || fractions > 1) {
      throw new MetricsError('Expected a fill fraction in [0, 1]');
    }
  } else if (fractions.length !== market.length || fractions[0].length !== market[0].length) {
    throw new MetricsError('Align fill fractions to the asset return columns and bars');
  }
  return { name, delay: delayBars, cost: nonnegative(cost + nonnegative(extraCostBps)), fractions };
}

function target(value: Target, width: number, bar: number): Target {
  if (value === null) return null;
  const copy: number[] = Array.isArray(value) ? Array.from(value) : [];
  if (copy.length !== width || !copy.every(Number.isFinite)) {
    throw new MetricsError(`Expected one finite target per asset or null at bar ${bar}`);
  }
  return Object.freeze(copy);
}

function fill(start: Vector, due: Target, fractions: number | Vector): Vector {
  if (due === null || fractions === 0) return start;
  if (fractions === 1) return due;
  return Object.freeze(start.map((a, j) => {
    const f = typeof fractions === 'number' ? fractions : fractions[j];
    return f === 1 ? due[j] : f === 0 ? a : a + f * (due[j] - a);
  }));
}

function sameTarget(a: Target, b: Target): boolean {
  if (a === null || b === null) return a === b;
  return a.every((v, j) => v === b[j]);
}

/**
 * Run a fresh strategy per scenario and compare with the baseline decisions
 * executed under exactly the same conditions. Each opening decision sees
 * drifted positions and the previous completed bar. Submit signed targets,
 * null to send no order, or all zeros to request liquidation. Targets due
 * now execute after the decision at current NAV. No terminal trade is implied.
 * Defaults to a one-bar delay. Enable trace to keep the decision and fill log.
 */
export function strategyReplay(
  assetReturns: readonly (readonly number[])[],
  strategyFactory: () => (state: ReplayState) => readonly number[] | null,
  options: StrategyReplayOptions,
): StrategyReplay {
  const market = matrix(assetReturns, false);
  const { horizons, confidence } = horizonInputs(market.map(row => row[0]), options);
  const riskOptions = { horizons: horizons.slice(), confidence };
  const {
    scenarios = [{ name: 'delayed', delayBars: 1 }], initialEquity = 1,
    costBps = 0, shortBorrowBpsPerBar = 0, trace = false,
  } = options;
  if (typeof strategyFactory !== 'function' || typeof trace !== 'boolean') {
    throw new TypeError('Expected a strategy factory and a boolean trace flag');
  }
  if (!Number.isFinite(initialEquity) || initialEquity <= 0) {
    throw new MetricsError('Expected finite positive initial equity');
  }
  const cost = nonnegative(costBps), borrow = nonnegative(shortBorrowBpsPerBar);
  if (!Array.isArray(scenarios)) throw new TypeError('Expected an array of execution scenarios');
  const specs = Array.from(scenarios, s => execution(s, market, cost));
  if (new Set(specs.map(s => s.name)).size !== specs.length) {
    throw new MetricsError('Execution scenario names must be distinct');
  }
  const width = market[0].length;

  function simulate(spec: Execution, frozen?: Target[]): { run: ReplayRun; decisions: Target[] } {
    const ledger = new PositionBook(width, spec.cost, borrow);
    let equity = initialEquity, peakEquity = equity, previous: ReplayBar | null = null;
    const bars: ReplayBar[] = [], decisions: Target[] = frozen ?? [];
    const decide = frozen ? null : strategyFactory();
    if (!frozen && typeof decide !== 'function') throw new TypeError('Strategy factory must return a decision function');
    for (let bar = 0; bar < market.length; bar++) {
      const start = Object.freeze(ledger.drift);
      if (decide) {
        const state: ReplayState = Object.freeze({
          bar, equity, peakEquity, drawdown: equity / peakEquity - 1, weights: start, previous,
        });
        decisions.push(target(decide(state), width, bar));
      }
      const source = bar - spec.delay;
      const due = source >= 0 ? decisions[source] : null;
      const fraction = typeof spec.fractions === 'number' ? spec.fractions : spec.fractions[bar];
      const held = fill(start, due, fraction);
      const { result, fee, funding } = ledger.settle(held, market[bar]);
      equity *= 1 + result;
      if (!Number.isFinite(equity) || (equity <= 0 && result > -1)) {
        throw new MetricsError(`Cannot resolve account equity at bar ${bar}`);
      }
      peakEquity = Math.max(peakEquity, equity);
      if (decide) {
        previous = Object.freeze({
          bar, assetReturns: market[bar], target: decisions[bar], sourceBar: due === null ? null : source,
          dueTarget: due, fills: Object.freeze(held.map((w, j) => w - start[j])), held,
          executionCost: fee, borrowCost: funding, netReturn: result, equity,
        });
        if (trace) bars.push(previous);
      }
      if (result <= -1) break;
    }
    const risk = scenario(ledger.net, riskOptions);
    const totalTradedNotional = ledger.traded.reduce((sum, flow) => sum + flow, 0);
    if (!Number.isFinite(totalTradedNotional)) throw new MetricsError('Nonfinite total traded notional');
    const run = {
      risk, positions: ledger.summary(), netReturns: ledger.net, tradedNotional: ledger.traded,
      totalTradedNotional, bars,
    };
    return { run, decisions };
  }

  const { run: baseline, decisions: original } = simulate({ name: 'baseline', delay: 0, cost, fractions: 1 });
  if (baseline.risk.ruinBar !== null) throw new MetricsError(`Baseline insolvent at bar ${baseline.risk.ruinBar}`);
  const comparisons = specs.map(spec => {
    const { run: replayed, decisions } = simulate(spec);
    let changedDecisions = 0, firstChangedBar: number | null = null;
    for (let i = 0; i < decisions.length; i++) {
      if (!sameTarget(decisions[i], original[i])) {
        changedDecisions++;
        firstChangedBar ??= i;
      }
    }
    // Matching decisions through the end or ruin imply identical execution.
    const fixed = changedDecisions ? simulate(spec, original).run.risk : replayed.risk;
    const a = replayed.risk.totalReturn, b = fixed.totalReturn;
    const feedbackReturnDelta = a === null || b === null ? null : a - b;
    return { name: spec.name, fixed, replayed, changedDecisions, firstChangedBar, feedbackReturnDelta };
  });
  return { baseline, scenarios: comparisons };
}
