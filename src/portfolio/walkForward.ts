/**
 * Walk-forward / OOS robustness harness.
 *
 * Slides non-overlapping train/test windows across a multi-asset return
 * matrix, applies a caller-supplied allocator on each train window, then
 * buys those weights at the start of the corresponding test window and holds
 * them. Test-period portfolio returns are stitched contiguously to form an
 * out-of-sample equity curve whose metrics are compared against the average
 * in-sample (train-window) metrics realized by the same per-window weights.
 *
 * Both windows use the buy-and-hold model in `holdings.ts`: weights drift with
 * each asset's returns until the next window, as a real allocation does between
 * rebalances.
 */

import type { PortfolioMetrics } from "./frontier";
import { buyAndHoldReturns, portfolioMetrics } from "./holdings";

export interface WalkForwardOpts {
  trainDays: number;
  testDays: number;
  stepDays?: number;
  minTrainDays?: number;
  /** Annualization for the window metrics. Default: the global config (252). */
  periodsPerYear?: number;
}

export interface AllocatorContext {
  trainReturns: number[][];
  legIndices: number[];
}

export type Allocator = (ctx: AllocatorContext) => number[];

export interface WindowResult {
  trainStart: number;
  trainEnd: number;
  testStart: number;
  testEnd: number;
  weights: number[];
  trainMetrics: PortfolioMetrics;
  testMetrics: PortfolioMetrics;
}

export interface WalkForwardResult {
  windows: WindowResult[];
  stitchedReturns: number[];
  stitchedEquity: number[];
  oosMetrics: PortfolioMetrics;
  inSampleStitchedMetrics: PortfolioMetrics;
  overfitFlags: {
    sharpeDropRatio: number;
    isOverfitProne: boolean;
  };
}

const DEFAULT_MIN_TRAIN_DAYS = 252;
const OVERFIT_SHARPE_DROP_THRESHOLD = 0.7;
const WEIGHT_SUM_TOL = 1e-6;

function sliceWindow(
  returns: number[][],
  start: number,
  end: number,
): number[][] {
  const n = returns.length;
  const out = new Array<number[]>(n);
  for (let i = 0; i < n; i++) out[i] = returns[i].slice(start, end);
  return out;
}

function validateWeights(weights: number[], n: number): void {
  if (!Array.isArray(weights) || weights.length !== n) {
    throw new Error(
      `walkForward: allocator returned weights of length ${weights?.length ?? "undefined"}, expected ${n}`,
    );
  }
  let s = 0;
  for (let i = 0; i < n; i++) {
    const w = weights[i];
    if (!Number.isFinite(w)) {
      throw new Error(
        `walkForward: allocator returned non-finite weight at index ${i}`,
      );
    }
    if (w < -WEIGHT_SUM_TOL || w > 1 + WEIGHT_SUM_TOL) {
      throw new Error(
        `walkForward: allocator returned weight ${w} at index ${i} outside [0, 1]`,
      );
    }
    s += w;
  }
  if (Math.abs(s - 1) > WEIGHT_SUM_TOL) {
    throw new Error(
      `walkForward: allocator weights sum to ${s}, expected 1 (tol ${WEIGHT_SUM_TOL})`,
    );
  }
}

function equityFromReturns(rets: number[]): number[] {
  const eq = new Array<number>(rets.length + 1);
  eq[0] = 1;
  // A missing (NaN) period carries equity over the gap instead of poisoning the rest.
  for (let i = 0; i < rets.length; i++) {
    eq[i + 1] = Number.isNaN(rets[i]) ? eq[i] : eq[i] * (1 + rets[i]);
  }
  return eq;
}

function metricsFromReturns(
  rets: number[],
  periodsPerYear?: number,
): PortfolioMetrics {
  // Raw values, never coerced: a NaN/Inf Sharpe from a degenerate window must reach
  // the caller's finiteness check rather than look like a real zero.
  return portfolioMetrics(rets, periodsPerYear);
}

export function runWalkForward(
  returns: number[][],
  allocator: Allocator,
  opts: WalkForwardOpts,
): WalkForwardResult {
  const n = returns.length;
  if (n === 0) {
    throw new Error("walkForward: returns must contain at least one asset");
  }
  const T = returns[0].length;
  for (let i = 1; i < n; i++) {
    if (returns[i].length !== T) {
      throw new Error(
        `walkForward: leg ${i} has length ${returns[i].length}, expected ${T}`,
      );
    }
  }
  for (const [name, value] of Object.entries({
    trainDays: opts.trainDays,
    testDays: opts.testDays,
    stepDays: opts.stepDays ?? opts.testDays,
  })) {
    if (!Number.isSafeInteger(value))
      throw new Error(`walkForward: ${name} must be an integer`);
  }
  const minTrainDays = opts.minTrainDays ?? DEFAULT_MIN_TRAIN_DAYS;
  if (opts.trainDays <= 0 || opts.trainDays < minTrainDays) {
    throw new Error(
      `walkForward: trainDays ${opts.trainDays} below minTrainDays ${minTrainDays}`,
    );
  }
  if (opts.testDays <= 0) {
    throw new Error("walkForward: testDays must be > 0");
  }
  if (T < opts.trainDays + opts.testDays) {
    throw new Error(
      `walkForward: history length ${T} too short for trainDays ${opts.trainDays} + testDays ${opts.testDays}`,
    );
  }
  const stepDays = opts.stepDays ?? opts.testDays;
  if (stepDays <= 0) throw new Error("walkForward: stepDays must be > 0");

  const legIndices = new Array<number>(n);
  for (let i = 0; i < n; i++) legIndices[i] = i;

  const windows: WindowResult[] = [];
  const stitchedReturns: number[] = [];
  const inSampleAllReturns: number[] = [];

  for (let k = 0; ; k++) {
    const trainStart = k * stepDays;
    const trainEnd = trainStart + opts.trainDays;
    const testStart = trainEnd;
    const testEnd = testStart + opts.testDays;
    if (testEnd > T) break;

    const trainReturns = sliceWindow(returns, trainStart, trainEnd);
    const weights = allocator({ trainReturns, legIndices });
    validateWeights(weights, n);

    const trainPortRet = buyAndHoldReturns(trainReturns, weights);
    const testSlice = sliceWindow(returns, testStart, testEnd);
    const testPortRet = buyAndHoldReturns(testSlice, weights);

    const trainMetrics = metricsFromReturns(trainPortRet, opts.periodsPerYear);
    const testMetrics = metricsFromReturns(testPortRet, opts.periodsPerYear);

    windows.push({
      trainStart,
      trainEnd,
      testStart,
      testEnd,
      weights: weights.slice(),
      trainMetrics,
      testMetrics,
    });
    for (const r of testPortRet) stitchedReturns.push(r);
    for (const r of trainPortRet) inSampleAllReturns.push(r);
  }

  if (windows.length === 0) {
    throw new Error("walkForward: no windows produced; check window sizing");
  }

  const stitchedEquity = equityFromReturns(stitchedReturns);
  const oosMetrics = metricsFromReturns(stitchedReturns, opts.periodsPerYear);
  const inSampleStitchedMetrics = metricsFromReturns(
    inSampleAllReturns,
    opts.periodsPerYear,
  );

  let trainSharpeSum = 0;
  let trainSharpeCount = 0;
  for (const w of windows) {
    if (Number.isFinite(w.trainMetrics.sharpe)) {
      trainSharpeSum += w.trainMetrics.sharpe;
      trainSharpeCount += 1;
    }
  }
  const avgTrainSharpe =
    trainSharpeCount > 0 ? trainSharpeSum / trainSharpeCount : 0;
  const sharpeDropRatio =
    avgTrainSharpe !== 0 && Number.isFinite(avgTrainSharpe)
      ? oosMetrics.sharpe / avgTrainSharpe
      : 0;
  const isOverfitProne =
    Number.isFinite(sharpeDropRatio) &&
    sharpeDropRatio < OVERFIT_SHARPE_DROP_THRESHOLD;

  return {
    windows,
    stitchedReturns,
    stitchedEquity,
    oosMetrics,
    inSampleStitchedMetrics,
    overfitFlags: {
      sharpeDropRatio,
      isOverfitProne,
    },
  };
}
