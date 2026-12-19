/**
 * Breadth-collapse signal for the cash overlay.
 *
 * `breadth` = fraction of algos with positive cumulative return over the
 * trailing `window` days.
 *
 * Locked formula:
 *   value = max(0, 0.5 − breadth) × 2
 *
 * So breadth = 0.5 → value = 0 (half the algos still up — healthy);
 * breadth = 0   → value = 1 (every algo down — full collapse).
 */

import { isMissing } from "./validation";

export interface BreadthCollapseOptions {
  window?: number;
}

export interface BreadthCollapseResult {
  /** Collapse signal in [0, 1]; 0 (no collapse) when there is no data. */
  value: number;
  /**
   * Fraction of algos up over the window. With no data it is 0 alongside a
   * `value` of 0: read `value`.
   */
  breadth: number;
}

export function breadthCollapse(
  returnSeries: number[][],
  options: BreadthCollapseOptions = {},
): BreadthCollapseResult {
  const { window = 20 } = options;
  const k = returnSeries.length;
  if (k === 0) return { value: 0, breadth: 0 };
  const days = returnSeries[0].length;
  if (days === 0) return { value: 0, breadth: 0 };

  const w = Math.min(window, days);
  let positives = 0;
  let observed = 0;
  for (let a = 0; a < k; a++) {
    const row = returnSeries[a];
    let cum = 0;
    let seen = false;
    // A missing return is a gap, not a loss: NaN would make `cum > 0` false and
    // count the algo as down for the whole window.
    for (let i = days - w; i < days; i++) {
      if (!isMissing(row[i])) {
        cum += row[i];
        seen = true;
      }
    }
    // An algo with no return in the window says nothing about breadth.
    if (!seen) continue;
    observed += 1;
    if (cum > 0) positives += 1;
  }
  if (observed === 0) return { value: 0, breadth: 0 };
  const breadth = positives / observed;
  const value = Math.max(0, 0.5 - breadth) * 2;
  return { value, breadth };
}
