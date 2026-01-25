/**
 * Time-Weighted Return (TWR) calculation.
 *
 * TWR measures investment performance independent of cash flow timing.
 * It neutralizes the impact of deposits and withdrawals by using geometric
 * linking of sub-period returns.
 */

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
 * Time-Weighted Return (TWR) using geometric linking.
 *
 * TWR = [(1 + R1) * (1 + R2) * ... * (1 + Rn)] - 1
 *
 * Where each Ri is the sub-period return adjusted for transfers:
 *   Ri = (EndValue - TransferOnDay) / StartValue
 *
 * This approach neutralizes the impact of cash flows (deposits/withdrawals)
 * on the measured performance, showing pure investment return.
 *
 * @param entries - Array of { value: number, transferAmount?: number }
 *   - value: end-of-day portfolio value (AFTER any transfer on that day)
 *   - transferAmount: cash flow on this day (positive=deposit, negative=withdrawal)
 * @returns TWR as decimal (e.g., 0.15 for 15%), or 0 for insufficient data
 *
 * @example
 * ```ts
 * // Simple case: no transfers
 * twr([{ value: 100 }, { value: 110 }, { value: 115 }]);
 * // Returns 0.15 (15% return)
 *
 * // With deposit on day 2
 * twr([
 *   { value: 100 },
 *   { value: 210, transferAmount: 100 },  // Deposited 100
 *   { value: 231 }
 * ]);
 * // Returns 0.10 (10% pure investment return, ignoring deposit)
 * ```
 */
export function twr(entries: TwrEntry[]): number {
  // Need at least 2 entries to compute a return
  if (entries.length < 2) {
    return 0;
  }

  // Validate first entry has positive value
  const firstValue = entries[0].value;
  if (!isFinite(firstValue) || firstValue <= 0) {
    return 0;
  }

  // Initialize compounded return (multiplicative)
  let compoundedReturn = 1;

  // Iterate through consecutive pairs
  for (let i = 1; i < entries.length; i++) {
    const prev = entries[i - 1];
    const curr = entries[i];

    // Skip if previous value is non-positive (can't compute return)
    if (!isFinite(prev.value) || prev.value <= 0) {
      continue;
    }

    // Current value
    const currValue = curr.value;
    if (!isFinite(currValue)) {
      continue;
    }

    // Adjust end value by subtracting transfer amount
    // If transfer = 100 (deposit), adjusted = currValue - 100
    // This gives us the value attributable to investment, not new money
    const transferAmount = curr.transferAmount ?? 0;
    const adjustedEndValue = currValue - transferAmount;

    // Skip if adjusted value is invalid
    if (!isFinite(adjustedEndValue)) {
      continue;
    }

    // Period return: growth factor from previous to adjusted current
    const periodReturn = adjustedEndValue / prev.value;

    // Multiply into compounded return
    compoundedReturn *= periodReturn;
  }

  // Convert multiplicative return to additive (subtract 1)
  return compoundedReturn - 1;
}
