/**
 * Test-6 fixture: backtest replay determinism + non-trivial trigger pattern.
 *
 * Same construction as Test-1: 5 algos × 252 days, with the last 52 days
 * being correlated stress. Used to drive `cashOverlayBacktest` and assert
 * deterministic, non-vacuous output (triggerCount > 0, dragBps ≥ 0,
 * maxDDAvoided ≥ 0; bit-identical re-runs).
 */

export { TEST1_RETURNS as TEST6_RETURNS } from "./test1";
