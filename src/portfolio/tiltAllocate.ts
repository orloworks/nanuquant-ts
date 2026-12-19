/**
 * Generic softmax-blend tilt allocator.
 *
 * Extracted from `winRateRecency.ts` so all tilt-style allocation methods
 * (win-rate-recency, sharpe-tilt, sortino-tilt, calmar-tilt) share one
 * implementation of:
 *
 *   1. per-strategy score reduction (live / live − base / live ÷ base)
 *   2. guardrails (negative-live floor, explicit exclusion, absolute-fallback)
 *   3. softmax with temperature (numerically stable: subtract max)
 *   4. convex blend with a baseline weight vector
 *   5. defensive renormalization
 *
 * Each tilt method only needs to provide its own `score(returns) → number`;
 * everything below stays here.
 */

import { validateReturns } from "../core/validation";

export type TiltMode = "live" | "delta" | "ratio";

export interface TiltAllocateOptions {
  /** Baseline weights to tilt away from. Sum to ~1, length === scores.length. */
  baseline: number[];
  /** [0, 1] — 0 = pure baseline, 1 = pure softmax tilt. Clamped. */
  tiltStrength: number;
  /** Softmax temperature. Default 1. Higher = flatter, lower = sharper. */
  temperature?: number;
  /** Scoring form. Default "live". */
  mode?: TiltMode;
  /**
   * Backtest scores for "delta" / "ratio" modes. Required when mode !== "live".
   * Length === scores.length.
   */
  baseScores?: number[];
  /**
   * If true for index i, force live-only scoring for that strategy
   * (i.e. ignore mode/baseScores) — used by callers that detect insufficient
   * live history per-strategy and want to silently fall back. Overrides mode.
   */
  perStrategyAbsoluteFallback?: boolean[];
  /**
   * If true for index i, set that strategy's pre-softmax score to -Infinity
   * (so it gets ~0 softmax weight). Used by callers for ratio-mode exclusion
   * of strategies whose backtest score is zero/negative.
   */
  perStrategyExcluded?: boolean[];
}

export interface TiltAllocateResult {
  /** Final weights, sum to 1 (within floating-point tolerance), length === scores.length. */
  weights: number[];
  /**
   * `"none"` — tilt softmax produced finite per-strategy scores (the normal case).
   * `"all_penalized"` — every strategy was guard-railed off (negative live and/or excluded);
   *   tilt fell back to uniform weights. Callers should surface a warning.
   */
  degeneracy: "none" | "all_penalized";
}

/**
 * Finite sentinel used by tilt wrappers (sharpe/sortino/calmar) to map ±Infinity
 * to a large finite number before softmax. The exact value is unimportant — anything
 * far above realistic Sharpe/Sortino/Calmar values (typical < 10) preserves ranking
 * while keeping `Math.exp` from blowing up after the max-subtract trick.
 */
export const SCORE_SENTINEL = 1e6;

/**
 * Map a possibly-non-finite score to a finite value suitable for the softmax.
 * +Infinity → +sentinel (preserves "this strategy dominates" ranking).
 * −Infinity → −sentinel (preserves "this strategy collapses" ranking — does NOT
 *   trigger the absolute-floor guardrail; pass the live score separately for that).
 * NaN → 0 (treat as no information).
 */
export function sanitizeFiniteScore(score: number): number {
  if (Number.isFinite(score)) return score;
  if (score === Infinity) return SCORE_SENTINEL;
  if (score === -Infinity) return -SCORE_SENTINEL;
  return 0;
}

/**
 * Compute tilted allocation weights.
 *
 * @param scores  Live per-strategy scores (e.g. Sharpe over the lookback window).
 * @param opts    Baseline + tilt knobs (see TiltAllocateOptions).
 * @returns       { weights } — caller's pipeline applies min/max bound constraints afterwards.
 */
export function tiltAllocate(
  scores: number[],
  opts: TiltAllocateOptions,
): TiltAllocateResult {
  const n = scores.length;
  if (opts.baseline.length !== n) {
    throw new Error(
      `tiltAllocate: baseline length ${opts.baseline.length} != ${n}`,
    );
  }
  if (n === 0) return { weights: [], degeneracy: "none" };

  const tiltStrength = Math.max(0, Math.min(1, opts.tiltStrength));
  const temperature =
    opts.temperature !== undefined && opts.temperature > 0
      ? opts.temperature
      : 1;
  const mode: TiltMode = opts.mode ?? "live";
  const baseScores = opts.baseScores;
  const fallback = opts.perStrategyAbsoluteFallback;
  const excluded = opts.perStrategyExcluded;

  // 1. Reduce live → working scores per strategy according to mode + fallback.
  const working = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const forceAbsolute = fallback?.[i] === true;
    if (forceAbsolute || mode === "live" || !baseScores) {
      working[i] = scores[i];
    } else if (mode === "delta") {
      working[i] = scores[i] - baseScores[i];
    } else {
      // ratio. Caller is responsible for excluding zero/negative baseScores
      // via perStrategyExcluded; we just compute the division here.
      working[i] = scores[i] / baseScores[i];
    }
  }

  // 2. Guardrails — applied AFTER mode reduction so the absolute floor checks
  //    the live metric (per design call 9: "any strategy with live_metric < 0
  //    is excluded from the softmax regardless of how favorable its relative
  //    score looks").
  for (let i = 0; i < n; i++) {
    if (scores[i] < 0) {
      working[i] = -Infinity;
    }
    if (excluded?.[i] === true) {
      working[i] = -Infinity;
    }
  }

  // 3. Softmax with temperature (subtract max for numerical stability).
  // Callers should sanitize +Infinity to SCORE_SENTINEL via `sanitizeFiniteScore`
  // before passing scores in. We still defend here: if any working[i] is +Infinity
  // (caller forgot to sanitize), treat that strategy as winner-takes-all rather
  // than silently triggering the all-penalized fallback below.
  let tiltWeights: number[];
  let degeneracy: "none" | "all_penalized" = "none";
  const hasPositiveInfinity = working.some((s) => s === Infinity);
  if (hasPositiveInfinity) {
    tiltWeights = working.map((s) => (s === Infinity ? 1 : 0));
    const total = tiltWeights.reduce((a, b) => a + b, 0);
    tiltWeights = tiltWeights.map((w) => w / total);
  } else {
    const maxS = Math.max(...working);
    if (maxS === -Infinity) {
      // Every strategy was floor-killed (negative live or excluded). Surface
      // this as degeneracy so the pipeline can warn.
      const eligible = working.reduce(
        (count, _, i) => count + (excluded?.[i] ? 0 : 1),
        0,
      );
      tiltWeights = working.map((_, i) =>
        eligible === 0 ? 1 / n : excluded?.[i] ? 0 : 1 / eligible,
      );
      degeneracy = "all_penalized";
    } else {
      const exps = working.map((s) => Math.exp((s - maxS) / temperature));
      const total = exps.reduce((a, b) => a + b, 0);
      if (total === 0) {
        tiltWeights = new Array<number>(n).fill(1 / n);
      } else {
        tiltWeights = exps.map((e) => e / total);
      }
    }
  }

  // 4. Convex blend with baseline.
  const blended = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    blended[i] =
      (1 - tiltStrength) * opts.baseline[i] + tiltStrength * tiltWeights[i];
  }

  // 5. Defensive renormalization against floating-point drift.
  const total = blended.reduce((a, b) => a + b, 0);
  const weights =
    total > 0
      ? blended.map((w) => w / total)
      : new Array<number>(n).fill(1 / n);
  return { weights, degeneracy };
}

/** Backtest score at or below this is treated as zero/negative for ratio-mode. */
const BACKTEST_SCORE_EPSILON = 0.001;

export interface MetricTiltOptions {
  /** Baseline weights to tilt away from. Sum to ~1, length === liveReturns.length. */
  baseline: number[];
  /** [0, 1] — 0 = pure baseline, 1 = pure softmax tilt. Default 0.5. */
  tiltStrength?: number;
  /** Softmax temperature. Default 1. */
  temperature?: number;
  /** Scoring form. Default "live". */
  mode?: TiltMode;
  /** Per-strategy backtest return series. Required for "delta"/"ratio" modes. */
  backtestReturns?: number[][];
  /** Periods per year for the metric's annualization. Default 252. */
  periodsPerYear?: number;
  /** Min live-return length below which a strategy falls back to absolute scoring. Default 60. */
  minLiveHistory?: number;
  /**
   * Sleeves treated as cash (see `cashSleeveMask`): kept out of the tilt, as HRP
   * keeps them out of the risk budget. Otherwise a near-zero-volatility sleeve's
   * enormous Sharpe/Sortino/Calmar would take almost all of the tilt weight.
   */
  cashSleeves?: boolean[];
}

export interface MetricTiltResult {
  /** Final weights, sums to 1. */
  weights: number[];
  /** Per-strategy: true if live history was below `minLiveHistory`. */
  usedAbsoluteFallback: boolean[];
  /** Per-strategy: true if mode==="ratio" and the backtest score was <= epsilon. */
  excludedByBacktestSign: boolean[];
  /**
   * `"all_penalized"` if every strategy was guard-railed off (negative live or
   * ratio-mode excluded) and the softmax fell back to uniform — the caller's
   * pipeline should surface this as a warning.
   */
  degeneracy: "none" | "all_penalized";
}

/**
 * Tilt a baseline weight vector toward the strategies with the best score under
 * `metric` — the shared body of the Sharpe, Sortino and Calmar tilts.
 *
 * - Strategies with fewer than `minLiveHistory` live observations fall back to
 *   absolute scoring even when "delta"/"ratio" is selected.
 * - In "ratio" mode, strategies whose backtest score is at or below
 *   `BACKTEST_SCORE_EPSILON` are excluded so the division can't blow up or flip sign.
 * - ±Infinity scores (zero volatility, zero drawdown) are mapped to a finite
 *   sentinel by {@link sanitizeFiniteScore} so the softmax stays well-defined.
 *
 * @param liveReturns One live daily-return series per strategy.
 * @param opts        Baseline + tilt knobs.
 * @param metric      Score for one return series.
 * @param name        Caller name used in error messages.
 */
export function metricTiltWeights(
  liveReturns: number[][],
  opts: MetricTiltOptions,
  metric: (returns: number[], opts: { periodsPerYear: number }) => number,
  name: string,
): MetricTiltResult {
  const n = liveReturns.length;
  if (opts.baseline.length !== n) {
    throw new Error(`${name}: baseline length ${opts.baseline.length} != ${n}`);
  }
  if (n === 0) {
    return {
      weights: [],
      usedAbsoluteFallback: [],
      excludedByBacktestSign: [],
      degeneracy: "none",
    };
  }

  const tiltStrength = opts.tiltStrength ?? 0.5;
  const temperature = opts.temperature ?? 1;
  const mode: TiltMode = opts.mode ?? "live";
  const periodsPerYear = opts.periodsPerYear ?? 252;
  const minLiveHistory = opts.minLiveHistory ?? 60;

  // Reject delta/ratio modes without parallel backtest data — caller must supply it.
  // Silently substituting zeros would make delta == live and would push every
  // strategy into ratio-mode exclusion (zero baseline → uniform fallback) — both
  // pretend to score against a backtest baseline that doesn't exist.
  if (mode !== "live") {
    if (!opts.backtestReturns || opts.backtestReturns.length !== n) {
      throw new Error(
        `${name}: tiltMode="${mode}" requires backtestReturns of length ${n}`,
      );
    }
  }

  const score = (r: number[]): number =>
    r.length > 0 ? sanitizeFiniteScore(metric(r, { periodsPerYear })) : 0;

  const liveScores = liveReturns.map(score);

  const baseScores: number[] =
    mode !== "live" && opts.backtestReturns
      ? opts.backtestReturns.map(score)
      : new Array<number>(n).fill(0);

  // History is the observed periods: a missing return is not live history.
  const usedAbsoluteFallback = liveReturns.map(
    (r) => validateReturns(r, { allowEmpty: true }).length < minLiveHistory,
  );

  const excludedByBacktestSign =
    mode === "ratio"
      ? baseScores.map((b) => b <= BACKTEST_SCORE_EPSILON)
      : new Array<boolean>(n).fill(false);

  const { weights, degeneracy } = tiltAllocate(liveScores, {
    baseline: opts.baseline,
    tiltStrength,
    temperature,
    mode,
    baseScores,
    perStrategyAbsoluteFallback: usedAbsoluteFallback,
    perStrategyExcluded: excludedByBacktestSign.map(
      (x, i) => x || (opts.cashSleeves?.[i] ?? false),
    ),
  });

  return {
    weights,
    usedAbsoluteFallback,
    excludedByBacktestSign,
    degeneracy,
  };
}
