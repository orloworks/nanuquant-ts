/**
 * Cash-overlay backtest replay.
 *
 * Walks a historical return series day-by-day, computes three portfolio
 * signals + drawdown brake at each rebalance date, applies the overlay to the
 * caller-supplied tilted weights, and produces:
 *
 *   - `withOverlayEquity`     — equity curve as actually applied (overlay live).
 *   - `counterfactualEquity`  — equity curve as if no overlay had been applied.
 *   - aggregate metrics: drag, max DD delta, max DD avoided, turnover, trigger
 *     counts and breakdown, time in cash, R-multiple, worst-trigger outcome.
 *
 * This function is pure and deterministic. Same inputs → bit-identical output.
 */

import { maxDrawdown } from "../core/risk";
import { correlationExcessSeries } from "../core/correlation";
import { sharpeDecay } from "../core/sharpe";
import { breadthCollapse } from "../core/breadth";
import { isMissing } from "../core/validation";
import { getAnnualizationFactor } from "../core/utils";
import { drawdownBrake } from "../core/drawdown";
import {
  cashOverlay,
  CashOverlayProfile,
  CashOverlayResult,
} from "./cashOverlay";

export interface CashOverlayBacktestOptions {
  /** Annualization periods/year for Sharpe. Default 252. */
  periodsPerYear?: number;
  /**
   * Annual risk-free rate. The cash share of the book earns `riskFreeRate /
   * periodsPerYear` per period, the same conversion the Sharpe-decay signal uses.
   * Default 0.
   */
  riskFreeRate?: number;
  /** Endogenous-signal windows. */
  correlationWindow?: number;
  correlationLambda?: number;
  correlationBaselineDays?: number;
  sharpeShortDays?: number;
  sharpeLongDays?: number;
  breadthWindow?: number;
  triggerDD?: number;
  fullDD?: number;
  maxCash?: number;
  /**
   * Day index at which the overlay is allowed to start firing. Days before
   * this index produce overlay = 0 even if signals fire. Default: sharpeLongDays.
   */
  warmupDays?: number;
}

export interface CashOverlayBacktestEntry {
  /** Index of the rebalance day in the returnSeries time axis. */
  dayIndex: number;
  overlay: number;
  inefficacy: number;
  trigger: "endogenous" | "drawdown" | "none";
  signals: {
    correlationExcess: number;
    sharpeDecay: number;
    breadthCollapse: number;
    drawdownBrake: number;
  };
}

/**
 * Worst single trigger window on the counterfactual (no-overlay) curve — i.e.
 * "what would have happened over this window if the overlay had not fired."
 * `dd` is the peak-to-trough drawdown over the window expressed as a negative
 * decimal (e.g. -0.12 for a 12% drawdown). `days` is the window length in
 * days. `startIndex` / `endIndex` index into the equity curve.
 */
export interface WorstTriggerOutcome {
  dd: number;
  days: number;
  startIndex: number;
  endIndex: number;
}

export interface CashOverlayBacktestResult {
  withOverlayEquity: number[];
  counterfactualEquity: number[];
  entries: CashOverlayBacktestEntry[];
  /**
   * Annualized return given up to the overlay, in bps (CAGR without − CAGR with).
   * Negative when the overlay added return, e.g. by sitting in cash through a loss.
   */
  dragBps: number;
  maxDDDelta: number;
  maxDDAvoided: number;
  turnoverFromOverlayBps: number;
  triggerCount: number;
  triggerBreakdown: { endogenous: number; drawdown: number };
  /** Indices (into the equity curve) of days where the overlay was active (overlay > 0). */
  triggerDays: number[];
  /** Fraction of observed days with the overlay active. */
  timeInCash: number;
  /** Max drawdown of the with-overlay equity curve (negative decimal). */
  maxDDWithOverlay: number;
  /** Max drawdown of the counterfactual no-overlay curve (negative decimal). */
  maxDDNoOverlay: number;
  /**
   * R-multiple: (|maxDDNoOverlay| − |maxDDWithOverlay|) / (dragBps / 10000).
   * Trigger-conditional: returns 0 when triggerCount === 0. Reads as "for every 1% of return given up
   * annually, you avoided X% of drawdown in stress." When the overlay gave up no
   * return (dragBps <= 0) it is +Infinity if it also reduced drawdown (a free
   * improvement; serialized as null) and 0 otherwise.
   */
  rMultiple: number;
  /** Worst counterfactual drawdown window during overlay activity. */
  worstTriggerOutcome: WorstTriggerOutcome;
}

/**
 * @param returnSeries          number[][] — `algos × days`
 * @param hrpBaseline           number[]   — not used: the book is built from
 *                                            `tiltedWeightsByDate` alone. Kept
 *                                            so existing callers compile.
 * @param tiltedWeightsByDate   per-rebalance tilted weights, sorted ascending
 *                              by `dayIndex` ∈ [0, days). Each `weights` sums
 *                              to 1 and has length === returnSeries.length.
 * @param profile               cash-overlay risk profile.
 * @param options               see CashOverlayBacktestOptions.
 */
export function cashOverlayBacktest(
  returnSeries: number[][],
  hrpBaseline: number[],
  tiltedWeightsByDate: { dayIndex: number; weights: number[] }[],
  profile: CashOverlayProfile,
  options: CashOverlayBacktestOptions = {},
): CashOverlayBacktestResult {
  void hrpBaseline;
  const k = returnSeries.length;
  if (k === 0) {
    return emptyResult();
  }
  const days = returnSeries[0].length;
  for (const row of returnSeries) {
    if (row.length !== days) {
      throw new Error("cashOverlayBacktest: ragged return series");
    }
  }

  const {
    periodsPerYear = 252,
    riskFreeRate = 0,
    correlationWindow = 60,
    correlationLambda = 0.94,
    correlationBaselineDays = 252,
    sharpeShortDays = 60,
    sharpeLongDays = 252,
    breadthWindow = 20,
    triggerDD = 0.05,
    fullDD = 0.25,
    maxCash = 0.85,
    warmupDays,
  } = options;

  const warmup = warmupDays ?? sharpeLongDays;
  // Same per-period conversion as sharpe() and the Sharpe-decay signal use.
  const cashReturn = riskFreeRate / getAnnualizationFactor(periodsPerYear);

  const sortedRebal = tiltedWeightsByDate
    .slice()
    .sort((a, b) => a.dayIndex - b.dayIndex);

  // For each day we need the most recent tilted-weight vector (or null).
  const baselineByDay = new Array<number[] | null>(days).fill(null);
  let rIdx = 0;
  let currentTilt: number[] | null = null;
  for (let t = 0; t < days; t++) {
    while (rIdx < sortedRebal.length && sortedRebal[rIdx].dayIndex <= t) {
      currentTilt = sortedRebal[rIdx].weights;
      rIdx += 1;
    }
    baselineByDay[t] = currentTilt;
  }

  // precompute correlation excess signal for every day in one O(T) pass.
  // ceSeries[t] = signal using history [0..t-1], identical to calling
  // correlationExcess(returnSeries[*][0..t-1], ...) for each t individually.
  const ceSeries = correlationExcessSeries(returnSeries, {
    window: correlationWindow,
    lambda: correlationLambda,
    baselineDays: correlationBaselineDays,
  });

  // precompute book returns for all days before the loop. bookReturns[i]
  // is the weighted portfolio return on day i using the then-active tilted weights.
  // This avoids the O(T) inner loop being repeated at each rebalance day.
  const bookReturns = new Array<number>(days);
  for (let i = 0; i < days; i++) {
    const w = baselineByDay[i];
    if (!w) {
      bookReturns[i] = 0;
      continue;
    }
    // NaN when any asset's return is missing. Check explicitly: arithmetic would
    // coerce a null (from JSON) to a 0% return instead of a gap.
    let pr = 0;
    for (let a = 0; a < k; a++) {
      if (w[a] === 0) continue; // a gap in an unheld algo doesn't affect the book
      const r = returnSeries[a][i];
      if (isMissing(r)) {
        pr = NaN;
        break;
      }
      pr += w[a] * r;
    }
    bookReturns[i] = pr;
  }

  // Observed (non-gap) book returns in order, and how many precede each day.
  const observedBook: number[] = [];
  const observedBefore = new Array<number>(days + 1);
  for (let i = 0; i < days; i++) {
    observedBefore[i] = observedBook.length;
    if (!Number.isNaN(bookReturns[i])) observedBook.push(bookReturns[i]);
  }
  observedBefore[days] = observedBook.length;

  // Compute book returns (counterfactual: no overlay) and effective weights
  // (with overlay), advancing day-by-day. The overlay scalar is recomputed at
  // each rebalance day by reading the entire history up to that day.
  const counterfactual = new Array<number>(days + 1);
  counterfactual[0] = 1;
  const withOverlay = new Array<number>(days + 1);
  withOverlay[0] = 1;
  const missingDays = new Array<boolean>(days).fill(false);

  const entries: CashOverlayBacktestEntry[] = [];

  // Track the active overlay scalar (updated at rebalance days).
  let activeOverlay = 0;

  // Pre-collect rebalance day indices for fast lookup.
  const rebalDaySet = new Set<number>(sortedRebal.map((r) => r.dayIndex));

  // Indices of days where the overlay was active (overlay > 0). Used for
  // timeInCash + worstTriggerOutcome. Index aligns to the day axis [0, days).
  const triggerDays: number[] = [];

  for (let t = 0; t < days; t++) {
    // If this is a rebalance day, recompute signals using history up through
    // (but NOT including) day t — i.e. the data available at the open of t.
    // For backtest purposes we use history up to and including day t-1.
    if (rebalDaySet.has(t)) {
      // History slice: returnSeries[*][0..t-1] inclusive.
      let entry: CashOverlayBacktestEntry;
      if (t < warmup) {
        activeOverlay = 0;
        entry = {
          dayIndex: t,
          overlay: 0,
          inefficacy: 0,
          trigger: "none",
          signals: {
            correlationExcess: 0,
            sharpeDecay: 0,
            breadthCollapse: 0,
            drawdownBrake: 0,
          },
        };
      } else {
        // H3: use precomputed signal (O(1) lookup instead of O(T) recompute).
        const ce = ceSeries[t];

        // sharpeDecay reads only the trailing max(short, long) observed book
        // returns, so pass just those (gaps excluded) rather than re-filtering the
        // whole history on every rebalance.
        const need = Math.max(sharpeShortDays, sharpeLongDays);
        const seen = observedBefore[t];
        const bookHist = observedBook.slice(Math.max(0, seen - need), seen);
        const sd = sharpeDecay(bookHist, {
          shortDays: sharpeShortDays,
          longDays: sharpeLongDays,
          riskFreeRate,
          periodsPerYear,
        });
        // Slice the raw return matrix for breadthCollapse (history [0..t-1]).
        const hist: number[][] = new Array(k);
        // breadthCollapse reads only the trailing `breadthWindow` days.
        const from = Math.max(0, t - breadthWindow);
        for (let a = 0; a < k; a++) hist[a] = returnSeries[a].slice(from, t);
        const bc = breadthCollapse(hist, { window: breadthWindow });
        // Counterfactual equity up to day t-1 (already populated through index t).
        const cfSlice = counterfactual.slice(0, t + 1);
        const db = drawdownBrake(cfSlice, { triggerDD, fullDD });

        const composite: CashOverlayResult = cashOverlay(
          {
            correlationExcess: ce.value,
            sharpeDecay: sd.value,
            breadthCollapse: bc.value,
            drawdownBrake: db.value,
          },
          { profile, maxCash },
        );

        activeOverlay = composite.overlay;
        entry = {
          dayIndex: t,
          overlay: composite.overlay,
          inefficacy: composite.inefficacy,
          trigger: composite.trigger,
          signals: {
            correlationExcess: ce.value,
            sharpeDecay: sd.value,
            breadthCollapse: bc.value,
            drawdownBrake: db.value,
          },
        };
      }
      entries.push(entry);
    }

    // Use precomputed book return for this day (M3: bookReturns already populated above).
    const cfRet = bookReturns[t];
    if (Number.isNaN(cfRet)) {
      // Missing day: equity carries over and the day stays out of the statistics.
      missingDays[t] = true;
      counterfactual[t + 1] = counterfactual[t];
      withOverlay[t + 1] = withOverlay[t];
    } else {
      counterfactual[t + 1] = counterfactual[t] * (1 + cfRet);
      const liveRet = cfRet * (1 - activeOverlay) + activeOverlay * cashReturn;
      withOverlay[t + 1] = withOverlay[t] * (1 + liveRet);
    }
    if (activeOverlay > 0) triggerDays.push(t);
  }

  // Aggregate metrics, over observed days only.
  const cfRets = stepReturns(counterfactual).map((r, i) =>
    missingDays[i] ? NaN : r,
  );
  const liveRets = stepReturns(withOverlay).map((r, i) =>
    missingDays[i] ? NaN : r,
  );
  const cfDD = maxDrawdown(cfRets);
  const liveDD = maxDrawdown(liveRets);
  // maxDrawdown returns negative (e.g. -0.12 for 12% DD). When the overlay
  // reduces DD, `liveDD` is less negative than `cfDD` so `liveDD − cfDD` is
  // positive (e.g. -0.15 − (-0.20) = +0.05); a negative delta means the
  // overlay made DD worse.
  const maxDDDelta = liveDD - cfDD; // positive if overlay reduced DD
  const maxDDAvoided = Math.max(0, Math.abs(cfDD) - Math.abs(liveDD));
  const maxDDWithOverlay = liveDD;
  const maxDDNoOverlay = cfDD;

  // Drag (annualized bps), geometric and unclamped to match `cashOverlayAttribution.pure.ts`.
  // Arithmetic-mean × periodsPerYear overstates compound drag on volatile
  // strategies; the CAGR-difference formula keeps backtest preview and live
  // readout numerically aligned.
  const finalCf = counterfactual[counterfactual.length - 1];
  const finalLive = withOverlay[withOverlay.length - 1];
  const span = Math.max(1, cfRets.filter((r) => !Number.isNaN(r)).length);
  const annExp = periodsPerYear / span;
  const cagrCf = Math.pow(Math.max(0, finalCf), annExp) - 1;
  const cagrLive = Math.pow(Math.max(0, finalLive), annExp) - 1;
  const dragBps = (cagrCf - cagrLive) * 10000;

  // Turnover from overlay: Σ |overlay_t − overlay_{t-1}|, annualized in bps.
  let turnoverSum = 0;
  for (let i = 1; i < entries.length; i++) {
    turnoverSum += Math.abs(entries[i].overlay - entries[i - 1].overlay);
  }
  // Window length in days = (last rebal − first rebal); fall back to total days.
  const windowDays =
    entries.length >= 2
      ? Math.max(1, entries[entries.length - 1].dayIndex - entries[0].dayIndex)
      : Math.max(1, days);
  const turnoverFromOverlayBps =
    (turnoverSum * 2 * 10000 * periodsPerYear) / windowDays;

  let triggerCount = 0;
  const triggerBreakdown = { endogenous: 0, drawdown: 0 };
  for (const e of entries) {
    if (e.trigger === "endogenous") {
      triggerCount += 1;
      triggerBreakdown.endogenous += 1;
    } else if (e.trigger === "drawdown") {
      triggerCount += 1;
      triggerBreakdown.drawdown += 1;
    }
  }

  // Over observed days only, like the drag: a missing day was neither in cash nor not.
  let observedDays = 0;
  let observedTriggerDays = 0;
  for (let t = 0; t < days; t++) if (!missingDays[t]) observedDays++;
  for (const t of triggerDays) if (!missingDays[t]) observedTriggerDays++;
  const timeInCash = observedDays > 0 ? observedTriggerDays / observedDays : 0;

  // R-multiple is conditional on a trigger.
  // Returns 0 (not Infinity) when triggerCount === 0; the small-sample
  // warning surfaces this case in the UI. The formula uses absolute DD
  // values so a helpful overlay produces a positive R-multiple — both
  // maxDD values are negative decimals, and withOverlay is less negative
  // (closer to zero) when the overlay reduces drawdown.
  let rMultiple = 0;
  if (triggerCount > 0) {
    const ddAvoided = Math.abs(maxDDNoOverlay) - Math.abs(maxDDWithOverlay);
    if (dragBps > 0) {
      rMultiple = ddAvoided / (dragBps / 10000);
    } else if (ddAvoided > 0) {
      rMultiple = Infinity;
    }
  }

  const worstTriggerOutcome = computeWorstTriggerOutcome(
    triggerDays,
    counterfactual,
  );

  return {
    withOverlayEquity: withOverlay,
    counterfactualEquity: counterfactual,
    entries,
    dragBps,
    maxDDDelta,
    maxDDAvoided,
    turnoverFromOverlayBps,
    triggerCount,
    triggerBreakdown,
    triggerDays,
    timeInCash,
    maxDDWithOverlay,
    maxDDNoOverlay,
    rMultiple,
    worstTriggerOutcome,
  };
}

/**
 * Run the backtest under all three non-"off" profiles over the same input,
 * returning aligned per-profile results. Keeps signal compute consistent
 * across profiles by delegating to a shared `cashOverlayBacktest` call.
 *
 * Each profile uses the same options and tilted-weights schedule, so the
 * resulting curves are length-aligned to the same day axis.
 */
export function runMultiProfileBacktest(
  returnSeries: number[][],
  hrpBaseline: number[],
  tiltedWeightsByDate: { dayIndex: number; weights: number[] }[],
  options: CashOverlayBacktestOptions = {},
): Record<CashOverlayProfile, CashOverlayBacktestResult> {
  const profiles: CashOverlayProfile[] = [
    "conservative",
    "moderate",
    "aggressive",
  ];
  const out: Partial<Record<CashOverlayProfile, CashOverlayBacktestResult>> =
    {};
  for (const p of profiles) {
    out[p] = cashOverlayBacktest(
      returnSeries,
      hrpBaseline,
      tiltedWeightsByDate,
      p,
      options,
    );
  }
  return out as Record<CashOverlayProfile, CashOverlayBacktestResult>;
}

/**
 * Among the contiguous windows of `triggerDays`, return the window where the
 * counterfactual curve experienced the largest peak-to-trough drawdown.
 * Drawdown is computed in equity space (equity[end] / equity[peak] − 1) and
 * is at most 0. When no triggers fired, returns a zero-window placeholder.
 */
function computeWorstTriggerOutcome(
  triggerDays: number[],
  counterfactual: number[],
): WorstTriggerOutcome {
  if (triggerDays.length === 0) {
    return { dd: 0, days: 0, startIndex: 0, endIndex: 0 };
  }
  let worst: WorstTriggerOutcome = {
    dd: 0,
    days: 0,
    startIndex: triggerDays[0],
    endIndex: triggerDays[0],
  };
  let i = 0;
  while (i < triggerDays.length) {
    const windowStart = triggerDays[i];
    let j = i;
    while (
      j + 1 < triggerDays.length &&
      triggerDays[j + 1] === triggerDays[j] + 1
    ) {
      j += 1;
    }
    const windowEnd = triggerDays[j];
    // Equity indices are [0, days]; trigger day t corresponds to equity index t
    // (start of day) and t+1 (after day t's return). Take the window peak as
    // max equity over [windowStart, windowEnd+1], then trough = min equity
    // after the peak within the window.
    let peak = counterfactual[windowStart];
    let peakIdx = windowStart;
    let trough = peak;
    let troughIdx = windowStart;
    for (
      let t = windowStart;
      t <= windowEnd + 1 && t < counterfactual.length;
      t++
    ) {
      const v = counterfactual[t];
      if (v > peak) {
        peak = v;
        peakIdx = t;
        trough = v;
        troughIdx = t;
      } else if (v < trough) {
        trough = v;
        troughIdx = t;
      }
    }
    const dd = peak > 0 ? trough / peak - 1 : 0;
    if (dd < worst.dd) {
      worst = {
        dd,
        days: Math.max(0, troughIdx - peakIdx),
        startIndex: peakIdx,
        endIndex: troughIdx,
      };
    }
    i = j + 1;
  }
  return worst;
}

function stepReturns(equity: number[]): number[] {
  const out = new Array<number>(equity.length - 1);
  for (let i = 1; i < equity.length; i++) {
    const prev = equity[i - 1];
    out[i - 1] = prev > 0 ? equity[i] / prev - 1 : 0;
  }
  return out;
}

function emptyResult(): CashOverlayBacktestResult {
  return {
    withOverlayEquity: [1],
    counterfactualEquity: [1],
    entries: [],
    dragBps: 0,
    maxDDDelta: 0,
    maxDDAvoided: 0,
    turnoverFromOverlayBps: 0,
    triggerCount: 0,
    triggerBreakdown: { endogenous: 0, drawdown: 0 },
    triggerDays: [],
    timeInCash: 0,
    maxDDWithOverlay: 0,
    maxDDNoOverlay: 0,
    rMultiple: 0,
    worstTriggerOutcome: { dd: 0, days: 0, startIndex: 0, endIndex: 0 },
  };
}
