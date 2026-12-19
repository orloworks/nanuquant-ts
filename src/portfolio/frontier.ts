/**
 * Efficient frontier generator.
 *
 * Builds a vol-axis efficient frontier by sweeping target volatility across
 * `[vMin, vMax]` and, at each target, finding the maximum-return weight
 * vector subject to constraints. Each per-point optimization uses the
 * existing Nelder-Mead optimizer (`optimizeWeights`) with a quadratic
 * vol-deviation penalty. Successive points warm-start from the previous
 * point's weights via a continuity-bias term that pulls the optimizer
 * toward the previous solution, giving a smooth frontier curve.
 */

import { getConfig } from "../config";
import { getAnnualizationFactor } from "../core/utils";
import { completeCases } from "../core/validation";
import { buyAndHoldReturns, portfolioMetrics } from "./holdings";
import { optimizeWeights, type OptimizerConfig } from "./optimizer";

export type CovarianceMethod = "sample" | "ledoit_wolf" | "ewma";

export type RiskAxis = "volatility" | "max_drawdown" | "ulcer_index";

export interface PortfolioMetrics {
  annualizedReturn: number;
  volatility: number;
  maxDrawdown: number;
  sharpe: number;
  sortino: number;
  calmar: number;
  ulcerIndex: number;
}

export interface FrontierPoint {
  targetVol: number;
  weights: number[];
  metrics: PortfolioMetrics;
}

export interface EfficientFrontierResult {
  points: FrontierPoint[];
  minVolPointIndex: number;
  maxReturnPointIndex: number;
  maxSharpePointIndex: number;
  equalWeightReference: {
    weights: number[];
    metrics: PortfolioMetrics;
  };
}

export interface OptimizeAtTargetRiskOpts {
  minWeight?: number;
  maxWeight?: number;
  warmStart?: number[];
  /** Accepted for API compatibility; the buy-and-hold evaluation does not use a covariance estimate. */
  covarianceMethod?: CovarianceMethod;
  penaltyK?: number;
  continuityK?: number;
}

export interface GenerateEfficientFrontierOpts {
  nPoints: number;
  /** Accepted for API compatibility; the buy-and-hold evaluation does not use a covariance estimate. */
  covarianceMethod?: CovarianceMethod;
  riskAxis: RiskAxis;
  minWeight?: number;
  maxWeight?: number;
}

const DEFAULT_MIN_WEIGHT = 0.02;
const DEFAULT_MAX_WEIGHT = 0.6;
const DEFAULT_PENALTY_K = 1000;
const DEFAULT_CONTINUITY_K = 0;

/**
 * Precompute each asset's growth path once. For every trial allocation the
 * portfolio value is the dot product of those paths and the starting weights.
 * Accumulate variance online so the optimizer allocates no daily series.
 */
function portfolioScorer(returns: number[][]) {
  const n = returns.length;
  const days = returns[0]?.length ?? 0;
  const growth = new Float64Array(days * n);
  for (let i = 0; i < n; i++) {
    let value = 1;
    for (let t = 0; t < days; t++) {
      value *= 1 + returns[i][t];
      growth[t * n + i] = value;
    }
  }
  const { ddof, periodsPerYear } = getConfig();
  const annual = getAnnualizationFactor(periodsPerYear);
  return (weights: number[]) => {
    const start = weights.reduce((a, b) => a + b, 0);
    let prev = start;
    let mean = 0;
    let m2 = 0;
    let offset = 0;
    for (let t = 0; t < days; t++) {
      let total = 0;
      for (let i = 0; i < n; i++) total += growth[offset++] * weights[i];
      const r = prev > 0 ? total / prev - 1 : 0;
      const delta = r - mean;
      mean += delta / (t + 1);
      m2 += delta * (r - mean);
      prev = total;
    }
    return {
      ret: prev > 0 ? Math.pow(prev / start, annual / days) - 1 : -1,
      vol: days > ddof ? Math.sqrt((annual * m2) / (days - ddof)) : 0,
    };
  };
}

function projectToBox(
  weights: number[],
  minWeight: number,
  maxWeight: number,
): number[] {
  const n = weights.length;
  if (minWeight * n > 1 + 1e-9 || maxWeight * n < 1 - 1e-9) {
    return weights.slice();
  }
  const w = weights.slice();
  for (let iter = 0; iter < 50; iter++) {
    let s = 0;
    for (let i = 0; i < n; i++) {
      if (w[i] < minWeight) w[i] = minWeight;
      else if (w[i] > maxWeight) w[i] = maxWeight;
      s += w[i];
    }
    if (Math.abs(s - 1) < 1e-12) return w;
    const free: number[] = [];
    let freeSum = 0;
    for (let i = 0; i < n; i++) {
      const atLow = w[i] <= minWeight + 1e-15;
      const atHigh = w[i] >= maxWeight - 1e-15;
      if (s > 1 && !atLow) {
        free.push(i);
        freeSum += w[i];
      } else if (s < 1 && !atHigh) {
        free.push(i);
        freeSum += w[i];
      }
    }
    if (free.length === 0 || freeSum <= 0) return w;
    const delta = s - 1;
    for (const i of free) {
      w[i] -= delta * (w[i] / freeSum);
    }
  }
  let s = 0;
  for (let i = 0; i < n; i++) s += w[i];
  if (s > 0) {
    for (let i = 0; i < n; i++) w[i] /= s;
  }
  return w;
}

function validateWarmStart(
  warm: number[] | undefined,
  n: number,
  minWeight: number,
  maxWeight: number,
): number[] | null {
  if (!warm || warm.length !== n) return null;
  let s = 0;
  for (const w of warm) {
    if (!Number.isFinite(w)) return null;
    s += w;
  }
  if (Math.abs(s - 1) > 1e-3) return null;
  const tol = 1e-6;
  for (const w of warm) {
    if (w < minWeight - tol || w > maxWeight + tol) return null;
  }
  return warm.slice();
}

/**
 * Highest-return weights within `[minWeight, maxWeight]`. A buy-and-hold portfolio's
 * final value is `sum(w_i * G_i)` where `G_i` is asset i's total growth, so the
 * maximum is exact: every asset gets `minWeight`, then the remaining budget goes to
 * the highest-growth assets in turn, each up to `maxWeight`.
 */
function maxReturnPortfolio(
  returns: number[][],
  minWeight: number,
  maxWeight: number,
): number[] {
  const n = returns.length;
  if (minWeight * n > 1 + 1e-9 || maxWeight * n < 1 - 1e-9) {
    return new Array<number>(n).fill(1 / n);
  }
  // `returns` has no gaps here (the frontier restricts to complete periods).
  const growth = returns.map((r) => r.reduce((g, x) => g * (1 + x), 1));
  const order = growth.map((_, i) => i).sort((a, b) => growth[b] - growth[a]);
  const w = new Array<number>(n).fill(minWeight);
  let budget = 1 - minWeight * n;
  for (const i of order) {
    if (budget <= 0) break;
    const add = Math.min(maxWeight - minWeight, budget);
    w[i] += add;
    budget -= add;
  }
  return w;
}

/**
 * Metrics for the portfolio the optimizer actually scored: the weights bought at the
 * start of the window and held. (This used to report a quarterly-rebalanced backtest
 * of the same weights, a different portfolio from the one optimized.)
 */
function evaluateWeights(
  returns: number[][],
  weights: number[],
): PortfolioMetrics {
  return portfolioMetrics(buyAndHoldReturns(returns, weights));
}

export function optimizeAtTargetRisk(
  series: number[][],
  baseConfig: OptimizerConfig,
  targetVol: number,
  opts?: OptimizeAtTargetRiskOpts,
): { weights: number[]; metrics: PortfolioMetrics } {
  // One common set of periods for every asset, so the optimizer and the reported
  // metrics see the same history.
  return optimizeOnCompleteReturns(
    completeCases(series),
    baseConfig,
    targetVol,
    opts,
  );
}

function optimizeOnCompleteReturns(
  returns: number[][],
  baseConfig: OptimizerConfig,
  targetVol: number,
  opts?: OptimizeAtTargetRiskOpts,
  score = portfolioScorer(returns),
): { weights: number[]; metrics: PortfolioMetrics } {
  const n = returns.length;
  if (n === 0) {
    throw new Error(
      "optimizeAtTargetRisk: returns must have at least one asset",
    );
  }
  if (returns[0].length < 2)
    throw new Error("Target risk needs at least two complete periods");
  const minWeight = opts?.minWeight ?? DEFAULT_MIN_WEIGHT;
  const maxWeight = opts?.maxWeight ?? DEFAULT_MAX_WEIGHT;
  const penaltyK = opts?.penaltyK ?? DEFAULT_PENALTY_K;
  const continuityK = opts?.continuityK ?? DEFAULT_CONTINUITY_K;

  const warm = validateWarmStart(opts?.warmStart, n, minWeight, maxWeight);

  const objective = (w: number[]): number => {
    const { ret, vol } = score(w);
    const volDiff = vol - targetVol;
    let value = -ret + penaltyK * volDiff * volDiff;
    if (warm && continuityK > 0) {
      let drift = 0;
      for (let i = 0; i < n; i++) {
        const d = w[i] - warm[i];
        drift += d * d;
      }
      value += continuityK * drift;
    }
    return value;
  };

  const perPointConfig: OptimizerConfig = {
    ...baseConfig,
    restarts: Math.max(baseConfig.restarts, warm ? 2 : 4),
    maxIterations: Math.max(baseConfig.maxIterations, 250),
  };
  const result = optimizeWeights(
    objective,
    n,
    { minWeight, maxWeight },
    perPointConfig,
  );

  const projected = projectToBox(result.weights, minWeight, maxWeight);
  const metrics = evaluateWeights(returns, projected);
  return { weights: projected, metrics };
}

export function generateEfficientFrontier(
  series: number[][],
  baseConfig: OptimizerConfig,
  opts: GenerateEfficientFrontierOpts,
): EfficientFrontierResult {
  // One common set of periods for every asset, so the max-return ranking, the
  // optimizer and the reported metrics all see the same history.
  const returns = completeCases(series);
  if (opts.riskAxis !== "volatility") {
    throw new Error(
      "riskAxis '" + opts.riskAxis + "' not supported. Use volatility.",
    );
  }
  const n = returns.length;
  if (n === 0) {
    throw new Error(
      "generateEfficientFrontier: returns must have at least one asset",
    );
  }
  const T = returns[0].length;
  if (T < 2) {
    throw new Error(
      "generateEfficientFrontier: returns must have at least 2 days",
    );
  }
  const minWeight = opts.minWeight ?? DEFAULT_MIN_WEIGHT;
  const maxWeight = opts.maxWeight ?? DEFAULT_MAX_WEIGHT;
  if (!Number.isSafeInteger(opts.nPoints))
    throw new RangeError("nPoints must be an integer");
  const nPoints = Math.max(2, opts.nPoints);

  const score = portfolioScorer(returns);
  const minVolObjective = (w: number[]): number => score(w).vol;
  const minVolResult = optimizeWeights(
    minVolObjective,
    n,
    { minWeight, maxWeight },
    {
      ...baseConfig,
      restarts: Math.max(baseConfig.restarts, 6),
      maxIterations: Math.max(baseConfig.maxIterations, 500),
    },
  );
  const minVolWeights = projectToBox(
    minVolResult.weights,
    minWeight,
    maxWeight,
  );
  const vMin = score(minVolWeights).vol;

  // The frontier ends at the highest-return portfolio: past its volatility every
  // portfolio has more risk and less return, so it is dominated.
  const maxReturnWeights = maxReturnPortfolio(returns, minWeight, maxWeight);
  let vMax = score(maxReturnWeights).vol;
  if (vMax <= vMin) vMax = vMin * 1.0001 + 1e-6;

  const points: FrontierPoint[] = [];
  const minVolMetrics = evaluateWeights(returns, minVolWeights);
  points.push({
    targetVol: vMin,
    weights: minVolWeights,
    metrics: minVolMetrics,
  });
  let prevWeights: number[] = minVolWeights;

  for (let k = 1; k < nPoints; k++) {
    const t = k / (nPoints - 1);
    const targetVol = vMin + t * (vMax - vMin);
    const result = optimizeOnCompleteReturns(
      returns,
      baseConfig,
      targetVol,
      {
        minWeight,
        maxWeight,
        warmStart: prevWeights,
        // Strong enough to keep neighbouring weights close, weak enough that the
        // volatility target is still met.
        continuityK: 2,
      },
      score,
    );
    points.push({
      targetVol,
      weights: result.weights,
      metrics: result.metrics,
    });
    prevWeights = result.weights;
  }

  let minVolPointIndex = 0;
  let maxReturnPointIndex = 0;
  let maxSharpePointIndex = 0;
  for (let i = 1; i < points.length; i++) {
    if (
      points[i].metrics.volatility < points[minVolPointIndex].metrics.volatility
    ) {
      minVolPointIndex = i;
    }
    if (
      points[i].metrics.annualizedReturn >
      points[maxReturnPointIndex].metrics.annualizedReturn
    ) {
      maxReturnPointIndex = i;
    }
    const si = points[i].metrics.sharpe;
    const sb = points[maxSharpePointIndex].metrics.sharpe;
    if (Number.isFinite(si) && (!Number.isFinite(sb) || si > sb)) {
      maxSharpePointIndex = i;
    }
  }

  const ewWeights = new Array<number>(n).fill(1 / n);
  const ewMetrics = evaluateWeights(returns, ewWeights);

  return {
    points,
    minVolPointIndex,
    maxReturnPointIndex,
    maxSharpePointIndex,
    equalWeightReference: {
      weights: ewWeights,
      metrics: ewMetrics,
    },
  };
}
