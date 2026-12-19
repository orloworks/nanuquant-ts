/**
 * Sharpe-tilt allocation.
 *
 * Tilts a baseline weight vector (e.g. HRP) toward strategies whose annualized
 * Sharpe ratio is highest, with optional comparison against a backtest baseline
 * via "delta" (live - backtest) or "ratio" (live / backtest) modes.
 *
 * Design:
 * - Per-strategy live Sharpe is computed from the live return window.
 * - Strategies with insufficient live history (<minLiveHistory observations)
 *   silently fall back to absolute scoring even when "delta"/"ratio" is selected.
 * - Strategies with non-positive backtest Sharpe (<= BACKTEST_SCORE_EPSILON) in
 *   "ratio" mode are excluded so the division doesn't blow up or invert sign.
 * - The shared `tiltAllocate` helper handles the absolute-floor guardrail
 *   (live Sharpe < 0 → softmax score -Infinity), softmax with temperature,
 *   and the convex blend with the baseline.
 */
import { sharpe } from "../core/performance";
import {
  metricTiltWeights,
  type MetricTiltOptions,
  type MetricTiltResult,
} from "./tiltAllocate";

export type SharpeTiltOptions = MetricTiltOptions;
export type SharpeTiltResult = MetricTiltResult;

/**
 * Compute Sharpe-tilted allocation weights.
 *
 * @param liveReturns 2D array, one live daily-return series per strategy.
 * @param opts        Baseline + tilt knobs (see MetricTiltOptions).
 */
export function sharpeTiltWeights(
  liveReturns: number[][],
  opts: SharpeTiltOptions,
): SharpeTiltResult {
  return metricTiltWeights(liveReturns, opts, sharpe, "sharpeTiltWeights");
}
