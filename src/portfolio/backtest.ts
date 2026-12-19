/**
 * Walk-forward rebalance backtest engine.
 * No look-ahead: at each rebalance date t, only data[0..t] is visible.
 *
 * Weights are continuous. Broker-specific minimum order sizes are not modeled.
 */

import { sharpe, calmar } from "../core/performance";
import { maxDrawdown, volatility } from "../core/risk";
import { comp } from "../core/returns";
import {
  computeRebalanceWeights,
  PipelineConfig,
  PipelineResult,
  renormalize,
} from "./rebalancePipeline";

export interface RebalanceBacktestConfig extends PipelineConfig {
  lookbackDays: number;
  rebalanceFrequency:
    | "weekly"
    | "monthly"
    | "quarterly"
    | "semiannual"
    | "annual";
  transactionCostBps: number;
  initialCapital: number;
  /** User-defined target weights for 'custom' allocation. Used as initial weights and rebalance target. */
  targetWeights?: number[];
}

/** Summary metrics for a portfolio curve. */
export interface CurveMetrics {
  totalReturn: number;
  annualizedReturn: number;
  sharpe: number;
  calmar: number;
  maxDrawdown: number;
  volatility: number;
}

/** Snapshot of one pipeline step showing weight progression. */
export interface PipelineStepSnapshot {
  step: string;
  description: string;
  weights: number[];
}

/** Detail from the most recent pipeline evaluation. */
export interface PipelineDetail {
  steps: PipelineStepSnapshot[];
  maxDrift: number;
  shouldRebalance: boolean;
}

/** Full audit record for a single rebalance event. */
export interface RebalanceEvent {
  day: number;
  turnover: number;
  cost: number;
  portfolioValue: number;
  beforeWeights: number[];
  afterWeights: number[];
  pipelineSteps: PipelineStepSnapshot[];
}

export interface RebalanceBacktestResult {
  portfolioCurve: number[];
  portfolioReturns: number[];
  sharpe: number;
  calmar: number;
  maxDrawdown: number;
  totalReturn: number;
  annualizedReturn: number;
  volatility: number;
  rebalanceCount: number;
  totalTurnover: number;
  totalCost: number;
  weightHistory: { day: number; weights: number[] }[];
  rebalanceEvents: RebalanceEvent[];
  /** Buy-and-hold baseline: equal-weight start, no rebalancing. */
  buyAndHoldCurve: number[];
  buyAndHoldMetrics: CurveMetrics;
  /** Pipeline step detail from the most recent rebalance evaluation. */
  lastPipelineDetail: PipelineDetail | null;
  /** Warnings collected during backtest (e.g., non-convergence, infeasible constraints). */
  warnings: string[];
  /** Number of warm-up days excluded from portfolioCurve/portfolioReturns.
   *  weightHistory and rebalanceEvents use absolute day indices from the full series,
   *  so subtract warmUpDays to align with the sliced curve arrays. */
  warmUpDays: number;
  /** Tilt methods only: per-strategy true if min-history fallback (live-only scoring) was applied at the last rebalance. */
  usedAbsoluteFallback?: boolean[];
  /** Tilt methods only: per-strategy true if excluded due to non-positive backtest score (ratio mode only) at the last rebalance. */
  excludedByBacktestSign?: boolean[];
}

/** Number of trading days between rebalances. */
function rebalancePeriod(
  freq: RebalanceBacktestConfig["rebalanceFrequency"],
): number {
  switch (freq) {
    case "weekly":
      return 5;
    case "monthly":
      return 21;
    case "quarterly":
      return 63;
    case "semiannual":
      return 126;
    case "annual":
      return 252;
  }
}

/** Build the step-by-step pipeline snapshot from a PipelineResult. */
function buildPipelineDetail(
  pipelineResult: PipelineResult,
  currentWeights: number[],
  config: PipelineConfig,
): PipelineDetail {
  const steps: PipelineStepSnapshot[] = [];

  // Step 1: Base Allocation
  steps.push({
    step: "1. Allocate",
    description: `${config.allocationMethod.replace(/_/g, " ")} method`,
    weights: [...pipelineResult.baseWeights],
  });

  // Step 2: Constrain
  steps.push({
    step: "2. Constrain",
    description: `floor ${(config.minWeight * 100).toFixed(0)}%, ceiling ${(config.maxWeight * 100).toFixed(0)}%`,
    weights: [...pipelineResult.finalWeights],
  });

  // Step 3: Drift Gate
  steps.push({
    step: "3. Drift Gate",
    description: pipelineResult.shouldRebalance
      ? `Max drift ${(pipelineResult.maxDrift * 100).toFixed(1)}% > ${(config.driftThreshold * 100).toFixed(0)}% threshold — REBALANCE`
      : `Max drift ${(pipelineResult.maxDrift * 100).toFixed(1)}% < ${(config.driftThreshold * 100).toFixed(0)}% threshold — SKIP`,
    weights: pipelineResult.shouldRebalance
      ? [...pipelineResult.finalWeights]
      : [...currentWeights],
  });

  return {
    steps,
    maxDrift: pipelineResult.maxDrift,
    shouldRebalance: pipelineResult.shouldRebalance,
  };
}

function computeCurveMetrics(returns: number[], T: number): CurveMetrics {
  const totalReturn = returns.length > 0 ? comp(returns) : 0;
  const years = T / 252;
  const annualizedReturn =
    years > 0 ? Math.pow(1 + totalReturn, 1 / years) - 1 : 0;

  return {
    totalReturn,
    annualizedReturn,
    sharpe: returns.length >= 2 ? sharpe(returns) : 0,
    calmar: returns.length >= 2 ? calmar(returns) : 0,
    maxDrawdown: returns.length >= 2 ? maxDrawdown(returns) : 0,
    volatility: returns.length >= 2 ? volatility(returns) : 0,
  };
}

/**
 * Run walk-forward rebalance backtest.
 * @param config - Pipeline config + backtest params.
 * @param strategyReturns - strategyReturns[i][t] = daily return for strategy i on day t (the "live" window the pipeline scores against).
 * @param backtestReturns - backtestReturns[i][t] = baseline backtest return for strategy i on day t. Required for tilt methods in `tiltMode: "delta"` or `"ratio"` — ignored in `"live"` mode.
 */
export function runRebalanceBacktest(
  config: RebalanceBacktestConfig,
  strategyReturns: number[][],
  backtestReturns: number[][] = [],
): RebalanceBacktestResult {
  const n = strategyReturns.length;
  if (!n) throw new Error("At least one strategy is required");
  const T = strategyReturns[0].length;
  const relativeTilt =
    config.allocationMethod.endsWith("_tilt") &&
    (config.tiltMode === "delta" || config.tiltMode === "ratio");
  if (
    relativeTilt &&
    (backtestReturns.length !== n ||
      backtestReturns.some(
        (row, i) => row.length !== strategyReturns[i].length,
      ))
  ) {
    throw new Error(
      "Relative tilts require backtestReturns aligned with strategyReturns",
    );
  }
  const period = rebalancePeriod(config.rebalanceFrequency);
  const costRate = config.transactionCostBps / 10000;

  // === Rebalanced portfolio ===
  // Custom allocation: start at user-defined weights (renormalized); others start equal-weight
  let weights =
    config.targetWeights && config.targetWeights.length === n
      ? renormalize([...config.targetWeights])
      : new Array(n).fill(1 / n);
  let capital = config.initialCapital;

  // === Buy-and-hold baseline (computed inline) ===
  let bnhWeights = new Array(n).fill(1 / n);
  let bnhCapital = config.initialCapital;

  const allReturns: number[] = [];
  const allCurve: number[] = [capital];
  const bnhAllReturns: number[] = [];
  const bnhAllCurve: number[] = [bnhCapital];
  const weightHistory: { day: number; weights: number[] }[] = [
    { day: 0, weights: [...weights] },
  ];
  const rebalanceEvents: RebalanceEvent[] = [];
  let totalTurnover = 0;
  let totalCost = 0;
  let daysSinceRebalance = 0;
  let lastPipelineResult: PipelineResult | null = null;
  let lastPipelineWeights: number[] | null = null;
  const allWarnings = new Set<string>();

  // Warm-up: first lookbackDays are used to fill the covariance estimator.
  // Metrics are computed only from day warmUp onward so the dead zone
  // (where all methods behave identically) doesn't dominate results.
  const warmUp = Math.max(0, Math.min(config.lookbackDays, T - 1));

  // Preallocate slice buffers once to avoid O(T×K) array allocations inside
  // the rebalance loop. shouldCheck is only true when t >= lookbackDays, so
  // windowLen = lookbackDays exactly at every rebalance check — the buffers are
  // always fully used and can be passed directly without a final .slice().
  const bufferLength = Math.min(config.lookbackDays, T);
  const liveBuffer: number[][] = Array.from({ length: n }, () =>
    new Array<number>(bufferLength).fill(0),
  );
  const backtestBuffer: number[][] = relativeTilt
    ? Array.from({ length: n }, () => new Array<number>(bufferLength).fill(0))
    : [];

  for (let t = 0; t < T; t++) {
    // --- Rebalanced portfolio daily return ---
    let dayReturn = 0;
    for (let i = 0; i < n; i++) {
      dayReturn += weights[i] * strategyReturns[i][t];
    }
    allReturns.push(dayReturn);
    capital *= 1 + dayReturn;
    allCurve.push(capital);

    // --- Buy-and-hold daily return ---
    let bnhDayReturn = 0;
    for (let i = 0; i < n; i++) {
      bnhDayReturn += bnhWeights[i] * strategyReturns[i][t];
    }
    bnhAllReturns.push(bnhDayReturn);
    bnhCapital *= 1 + bnhDayReturn;
    bnhAllCurve.push(bnhCapital);

    // Drift buy-and-hold weights naturally
    for (let i = 0; i < n; i++) {
      bnhWeights[i] *= 1 + strategyReturns[i][t];
    }
    bnhWeights = renormalize(bnhWeights);

    // Drift rebalanced weights by daily returns (geometric)
    for (let i = 0; i < n; i++) {
      weights[i] *= 1 + strategyReturns[i][t];
    }
    weights = renormalize(weights);
    daysSinceRebalance++;

    // Check if rebalance is scheduled
    const shouldCheck =
      daysSinceRebalance >= period && t >= config.lookbackDays;
    if (!shouldCheck) continue;

    // Prepare data window — NO look-ahead: only data[0..t+1]
    // Since shouldCheck requires t >= config.lookbackDays, windowLen = lookbackDays
    // exactly here, so the preallocated buffers are always fully populated.
    const windowStart = t + 1 - config.lookbackDays;
    // Fill preallocated buffers in-place; pass them directly (no per-rebalance allocs).
    for (let i = 0; i < n; i++) {
      const src = strategyReturns[i];
      const buf = liveBuffer[i];
      for (let k = 0; k < config.lookbackDays; k++)
        buf[k] = src[windowStart + k];
    }
    const liveWindow = liveBuffer;
    // Tilt methods in delta/ratio modes need a parallel backtest window.
    // Compare scores over the same dates, without reading future returns.
    let backtestWindow: number[][] | undefined;
    if (relativeTilt) {
      for (let i = 0; i < n; i++) {
        const src = backtestReturns[i];
        const buf = backtestBuffer[i];
        for (let k = 0; k < config.lookbackDays; k++)
          buf[k] = src[windowStart + k];
      }
      backtestWindow = backtestBuffer;
    }

    const result = computeRebalanceWeights(config, {
      returnSeries: liveWindow,
      currentWeights: weights,
      targetWeights: config.targetWeights,
      backtestReturns: backtestWindow,
    });
    for (const w of result.warnings) allWarnings.add(w);

    if (result.shouldRebalance) {
      // Capture pipeline detail for audit
      lastPipelineResult = result;
      lastPipelineWeights = [...weights];
      const detail = buildPipelineDetail(result, weights, config);

      // Compute turnover
      let turnover = 0;
      for (let i = 0; i < n; i++) {
        turnover += Math.abs(result.finalWeights[i] - weights[i]);
      }
      turnover /= 2; // Half-turnover (buys = sells)

      const cost = turnover * costRate;
      const dollarCost = cost * capital;
      capital *= 1 - cost;
      totalTurnover += turnover;
      totalCost += dollarCost;

      rebalanceEvents.push({
        day: t,
        turnover,
        cost,
        portfolioValue: capital,
        beforeWeights: [...weights],
        afterWeights: [...result.finalWeights],
        pipelineSteps: detail.steps,
      });
      weights = [...result.finalWeights];
      weightHistory.push({ day: t, weights: [...weights] });
      daysSinceRebalance = 0;
    }
  }

  // Build pipeline detail lazily from the last rebalance
  const lastPipelineDetail =
    lastPipelineResult && lastPipelineWeights
      ? buildPipelineDetail(lastPipelineResult, lastPipelineWeights, config)
      : null;

  // Slice off warm-up period for metrics — only measure performance
  // from day warmUp onward where allocation methods actually diverge.
  const portfolioReturns = allReturns.slice(warmUp);
  const portfolioCurve = allCurve.slice(warmUp);
  const bnhReturnsPost = bnhAllReturns.slice(warmUp);
  const buyAndHoldCurve = bnhAllCurve.slice(warmUp);
  const measuredDays = T - warmUp;

  // Compute summary metrics on post-warm-up window
  const portfolioMetrics = computeCurveMetrics(portfolioReturns, measuredDays);
  const buyAndHoldMetrics = computeCurveMetrics(bnhReturnsPost, measuredDays);

  return {
    portfolioCurve,
    portfolioReturns,
    ...portfolioMetrics,
    rebalanceCount: rebalanceEvents.length,
    totalTurnover,
    totalCost,
    weightHistory,
    rebalanceEvents,
    buyAndHoldCurve,
    buyAndHoldMetrics,
    lastPipelineDetail,
    warnings: [...allWarnings],
    warmUpDays: warmUp,
    ...(lastPipelineResult?.usedAbsoluteFallback && {
      usedAbsoluteFallback: lastPipelineResult.usedAbsoluteFallback,
      excludedByBacktestSign: lastPipelineResult.excludedByBacktestSign,
    }),
  };
}
