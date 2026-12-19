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
