/**
 * Calmar-tilt allocation.
 *
 * Tilts a baseline weight vector (e.g. HRP) toward strategies whose annualized
 * Calmar ratio (CAGR / |max drawdown|) is highest, with optional comparison
 * against a backtest baseline via "delta" (live - backtest) or "ratio"
 * (live / backtest) modes.
 *
 * Design:
 * - Per-strategy live Calmar is computed from the live return window.
 * - Strategies with insufficient live history (<minLiveHistory observations)
 *   silently fall back to absolute scoring even when "delta"/"ratio" is selected.
 * - Strategies with non-positive backtest Calmar (<= BACKTEST_SCORE_EPSILON) in
 *   "ratio" mode are excluded so the division doesn't blow up or invert sign.
 * - The shared `tiltAllocate` helper handles the absolute-floor guardrail
 *   (live Calmar < 0 → softmax score -Infinity), softmax with temperature,
 *   and the convex blend with the baseline.
 *
 * Calmar caveat (Infinity handling):
 *   `calmar(r)` returns Infinity when annualized return > 0 AND there is no
 *   drawdown (mdd === 0). Sharpe and Sortino can also return Infinity (zero
 *   total/downside vol). All three tilt wrappers use the shared
 *   {@link sanitizeFiniteScore} helper from `tiltAllocate.ts` to map ±Infinity
 *   to ±SCORE_SENTINEL and NaN to 0 before passing to the softmax.
 */
import { calmar } from "../core/performance";
import {
  metricTiltWeights,
  type MetricTiltOptions,
  type MetricTiltResult,
} from "./tiltAllocate";

export type CalmarTiltOptions = MetricTiltOptions;
export type CalmarTiltResult = MetricTiltResult;

/**
 * Compute Calmar-tilted allocation weights.
 *
 * @param liveReturns 2D array, one live daily-return series per strategy.
 * @param opts        Baseline + tilt knobs (see MetricTiltOptions).
 */
export function calmarTiltWeights(
  liveReturns: number[][],
  opts: CalmarTiltOptions,
): CalmarTiltResult {
  return metricTiltWeights(liveReturns, opts, calmar, "calmarTiltWeights");
}
