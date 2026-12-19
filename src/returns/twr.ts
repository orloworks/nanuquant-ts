/**
 * Time-Weighted Return (TWR) calculation.
 *
 * TWR measures investment performance independent of cash flow timing.
 * It neutralizes the impact of deposits and withdrawals by using geometric
 * linking of sub-period returns.
 */

import { MetricsError } from '../exceptions';

/**
 * Input entry for TWR calculation.
 */
export interface TwrEntry {
  /** End-of-day portfolio value */
  value: number;
  /** Cash flow on this day (positive = deposit, negative = withdrawal) */
  transferAmount?: number;
}

/**
 * Time-Weighted Return (TWR): geometric linking of flow-adjusted sub-period returns,
 * `prod_t (V_t - F_t) / V_{t-1} - 1`. Each period's growth is measured on the value
 * before that period's flow, so deposits and withdrawals do not count as performance.
 *
 * A missing value (NaN or infinite) is linked across: the period runs from the last
 * valid value to the next one, and the flows of the missing days count in that
 * period. Flows after the last valid value are ignored. A value of 0 after a loss (a
 * growth factor of 0) makes the result -1; periods that start from 0 have no capital
 * at risk and are skipped.
 *
 * @param entries - Array of { value: number, transferAmount?: number }
 *   - value: end-of-day portfolio value (AFTER any transfer on that day)
 *   - transferAmount: cash flow on this day (positive=deposit, negative=withdrawal);
 *     undefined or NaN counts as 0
 * @returns TWR as decimal (e.g., 0.15 for 15%), not annualised. 0 for fewer than two
 *   entries or a first value that is not a positive finite number. NaN when a growth
 *   factor or a value is negative: the flows do not fit the values.
 * @throws MetricsError if a transferAmount is infinite.
 *
 * @example
 * ```ts
 * twr([{ value: 100 }, { value: 110 }, { value: 115 }]); // 0.15
 * // Deposit of 100 on day 2: 10% pure investment return
 * twr([{ value: 100 }, { value: 210, transferAmount: 100 }, { value: 231 }]); // 0.10
 * // Missing middle value: linked across
 * twr([{ value: 100 }, { value: NaN }, { value: 110 }]); // 0.10
 * ```
 */
export function twr(entries: TwrEntry[]): number {
  const flows = entries.map((e) => e.transferAmount ?? 0);
  if (flows.some((f) => f === Infinity || f === -Infinity)) {
    throw new MetricsError('transfers must be finite or missing');
  }
  if (entries.length < 2) return 0;
  let prev = entries[0].value;
  if (!(Number.isFinite(prev) && prev > 0)) return 0;

  let growth = 1;
  let pending = 0;
  for (let i = 1; i < entries.length; i++) {
    if (!Number.isNaN(flows[i])) pending += flows[i];
    const curr = entries[i].value;
    if (!Number.isFinite(curr)) continue; // missing: link the last valid value to the next one
    if (curr < 0) return NaN;
    if (prev > 0) {
      const factor = (curr - pending) / prev;
      if (factor < 0) return NaN;
      growth *= factor;
    }
    prev = curr;
    pending = 0;
  }
  return growth - 1;
}

/** Reason a period was excluded from the TWR chain */
export type SkipReason =
  | "non_finite_prev"
  | "non_positive_prev"
  | "non_finite_current"
  | "non_finite_adjusted"
  | "non_positive_adjusted";

/** A period excluded from TWR computation with full context */
export interface SkippedPeriod {
  /** Index of the entry in the input array */
  index: number;
  /** Why this period was excluded */
  reason: SkipReason;
  /** The denominator value at this point */
  denominatorAtSkip: number;
  /** The raw current value */
  currentValue: number;
  /** The transfer amount on this entry */
  transfer: number;
}

/** Diagnostic metadata about a TWR computation */
export interface TwrDiagnostic {
  /** Number of periods that contributed to the geometric chain */
  validPeriods: number;
  /** Total periods in the input (entries.length - 1) */
  totalPeriods: number;
  /** Periods excluded from computation */
  skippedPeriods: SkippedPeriod[];
  /** Whether the result is mathematically trustworthy */
  quality: "exact" | "degraded" | "insufficient";
  /** Human-readable explanation when quality is not "exact" */
  reason?: string;
}

/** Full TWR result with diagnostic transparency */
export interface TwrResult {
  /** TWR as decimal (e.g., 0.15 for 15%) */
  value: number;
  /** Computation diagnostics — callers should check quality before acting */
  diagnostics: TwrDiagnostic;
}

/**
 * Time-Weighted Return with full diagnostic output.
 *
 * Uses a separate skip policy from `twr()` for invalid or non-positive adjusted values:
 * - Returns a typed result with quality metadata
 * - Freezes the chain denominator on skipped periods (no transfer contamination)
 * - Records every skipped period with reason and context
 * - Never throws — safe for reactive query contexts
 *
 * Use this function when downstream consumers need to distinguish
 * clean results from degraded ones (circuit breakers, drift alerts, reports).
 *
 * @param entries - Array of { value, transferAmount? } (same as twr())
 * @returns TwrResult with value + diagnostics
 *
 * @example
 * ```ts
 * const result = twrWithDiagnostics(entries);
 * if (result.diagnostics.quality === 'exact') {
 *   // Safe to use for automated decisions
 *   circuitBreaker.evaluate(result.value);
 * } else {
 *   // Show with warning indicator, suppress automated actions
 *   dashboard.showDegraded(result.value, result.diagnostics.reason);
 * }
 * ```
 */
export function twrWithDiagnostics(entries: TwrEntry[]): TwrResult {
  const totalPeriods = Math.max(0, entries.length - 1);

  if (entries.length < 2) {
    return {
      value: 0,
      diagnostics: {
        validPeriods: 0,
        totalPeriods,
        skippedPeriods: [],
        quality: "insufficient",
        reason: "Need at least 2 entries to compute TWR",
      },
    };
  }

  const firstValue = entries[0].value;
  if (!isFinite(firstValue) || firstValue <= 0) {
    return {
      value: 0,
      diagnostics: {
        validPeriods: 0,
        totalPeriods,
        skippedPeriods: [],
        quality: "insufficient",
        reason: `Invalid starting value: ${firstValue}`,
      },
    };
  }

  let compoundedReturn = 1;
  let validPeriods = 0;
  const skippedPeriods: SkippedPeriod[] = [];

  // Chain denominator: the last value from a VALID period.
  // On skip, this does NOT advance — prevents transfer contamination.
  let chainDenominator = firstValue;

  for (let i = 1; i < entries.length; i++) {
    const curr = entries[i];
    const currValue = curr.value;
    const transferAmount = curr.transferAmount ?? 0;

    // Check: current value must be finite
    if (!isFinite(currValue)) {
      skippedPeriods.push({
        index: i,
        reason: "non_finite_current",
        denominatorAtSkip: chainDenominator,
        currentValue: currValue,
        transfer: transferAmount,
      });
      continue;
    }

    // Check: chain denominator must be positive and finite
    if (!isFinite(chainDenominator) || chainDenominator <= 0) {
      skippedPeriods.push({
        index: i,
        reason: "non_positive_prev",
        denominatorAtSkip: chainDenominator,
        currentValue: currValue,
        transfer: transferAmount,
      });
      // Attempt to recover: if current has a valid adjusted value, reset chain
      const adjusted = currValue - transferAmount;
      if (isFinite(adjusted) && adjusted > 0) {
        chainDenominator = currValue;
      }
      continue;
    }

    const adjustedEndValue = currValue - transferAmount;

    // Check: adjusted end must be finite
    if (!isFinite(adjustedEndValue)) {
      skippedPeriods.push({
        index: i,
        reason: "non_finite_adjusted",
        denominatorAtSkip: chainDenominator,
        currentValue: currValue,
        transfer: transferAmount,
      });
      // Do NOT advance chainDenominator — freeze on skip
      continue;
    }

    // Check: adjusted end must be positive
    // (non-positive means transfer dominates value — unmeasurable period)
    if (adjustedEndValue <= 0) {
      skippedPeriods.push({
        index: i,
        reason: "non_positive_adjusted",
        denominatorAtSkip: chainDenominator,
        currentValue: currValue,
        transfer: transferAmount,
      });
      // Advance chainDenominator to currValue (the portfolio's real value now
      // includes the transfer and IS the new capital base going forward)
      if (currValue > 0) {
        chainDenominator = currValue;
      }
      continue;
    }

    // Valid period: compute and accumulate
    const periodReturn = adjustedEndValue / chainDenominator;
    compoundedReturn *= periodReturn;
    validPeriods++;

    // Advance denominator to the current portfolio value
    // (which includes the transfer — it's now invested capital)
    chainDenominator = currValue;
  }

  // Determine quality
  const skipRatio = totalPeriods > 0 ? skippedPeriods.length / totalPeriods : 0;
  const resultValue = compoundedReturn - 1;
  const nonFiniteResult = !isFinite(resultValue);

  let quality: "exact" | "degraded" | "insufficient";
  let reason: string | undefined;

  if (nonFiniteResult) {
    quality = "insufficient";
    reason = "Computation produced non-finite result";
  } else if (skippedPeriods.length === 0) {
    quality = "exact";
  } else if (validPeriods === 0) {
    quality = "insufficient";
    reason = `All ${totalPeriods} periods were skipped`;
  } else if (skipRatio > 0.2) {
    quality = "degraded";
    reason = `${skippedPeriods.length}/${totalPeriods} periods skipped (${(skipRatio * 100).toFixed(0)}%)`;
  } else {
    quality = "degraded";
    reason = `${skippedPeriods.length} period(s) skipped`;
  }

  return {
    value: nonFiniteResult ? 0 : resultValue,
    diagnostics: {
      validPeriods,
      totalPeriods,
      skippedPeriods,
      quality,
      reason,
    },
  };
}
