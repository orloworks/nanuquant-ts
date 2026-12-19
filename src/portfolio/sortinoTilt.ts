/**
 * Sortino-tilt allocation.
 *
 * Tilts a baseline weight vector (e.g. HRP) toward strategies whose annualized
 * Sortino ratio is highest, with optional comparison against a backtest baseline
 * via "delta" (live - backtest) or "ratio" (live / backtest) modes.
 *
 * Uses Sortino (downside deviation) where the Sharpe tilt uses total volatility.
 *
 * Design:
 * - Per-strategy live Sortino is computed from the live return window.
 * - Strategies with insufficient live history (<minLiveHistory observations)
 *   silently fall back to absolute scoring even when "delta"/"ratio" is selected.
 * - Strategies with non-positive backtest Sortino (<= BACKTEST_SCORE_EPSILON)
 *   in "ratio" mode are excluded so the division doesn't blow up or invert sign.
 * - The shared `tiltAllocate` helper handles the absolute-floor guardrail
 *   (live Sortino < 0 → softmax score -Infinity), softmax with temperature,
 *   and the convex blend with the baseline.
 */
import { sortino } from "../core/performance";
import {
  metricTiltWeights,
  type MetricTiltOptions,
  type MetricTiltResult,
} from "./tiltAllocate";

export type SortinoTiltOptions = MetricTiltOptions;
export type SortinoTiltResult = MetricTiltResult;

/**
 * Compute Sortino-tilted allocation weights.
 *
 * @param liveReturns 2D array, one live daily-return series per strategy.
 * @param opts        Baseline + tilt knobs (see MetricTiltOptions).
 */
export function sortinoTiltWeights(
  liveReturns: number[][],
  opts: SortinoTiltOptions,
): SortinoTiltResult {
  return metricTiltWeights(liveReturns, opts, sortino, "sortinoTiltWeights");
}
