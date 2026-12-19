/**
 * Counterfactual no-overlay equity reconstruction.
 *
 * Given a return matrix (`algos × days`) and a history of rebalance weight
 * vectors keyed by date, reconstruct the equity curve that would have been
 * realized if every rebalance had been applied at full notional with no cash
 * overlay. Pure function; no I/O.
 *
 * Date alignment:
 *   - If `options.dates` is supplied (length === days), each weights entry
 *     activates on the first day index whose date is >= the entry's date.
 *   - If `options.dates` is omitted, the j-th weights entry activates on
 *     day index `j` (0-indexed). This is the canonical 3-period synthetic
 *     contract: `weightsHistory.length === 1` → those weights apply from day 0;
 *     `weightsHistory.length === days` → one rebalance per day.
 *
 * Equity recursion:
 *   equity[0] = 1
 *   equity[t+1] = equity[t] × (1 + Σ_i w_i,t × r_i,t)
 * where `w_t` is the most recent weights vector active at day t.
 *
 * The returned array has length `days + 1` (initial 1.0 followed by each step).
 */

export interface CounterfactualEquityOptions {
  /** ISO date strings, parallel to columns of `returnSeries`. */
  dates?: string[];
}

export function counterfactualEquity(
  returnSeries: number[][],
  weightsHistory: { date: string; weights: number[] }[],
  options: CounterfactualEquityOptions = {},
): number[] {
  const k = returnSeries.length;
  if (k === 0) return [1];
  const days = returnSeries[0].length;
  for (const row of returnSeries) {
    if (row.length !== days) {
      throw new Error("counterfactualEquity: ragged return series");
    }
  }
  if (weightsHistory.length === 0) {
    // No weights → no investment; equity stays at 1.
    const flat = new Array<number>(days + 1).fill(1);
    return flat;
  }

  // Build a per-day index map -> weights vector.
  const activeWeights = new Array<number[] | null>(days).fill(null);

  if (options.dates && options.dates.length === days) {
    // Sort weightsHistory by date ascending.
    const sorted = weightsHistory
      .slice()
      .sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0));
    let wIdx = 0;
    let current: number[] | null = null;
    for (let t = 0; t < days; t++) {
      while (wIdx < sorted.length && sorted[wIdx].date <= options.dates[t]) {
        current = sorted[wIdx].weights;
        wIdx += 1;
      }
      activeWeights[t] = current;
    }
  } else {
    // Index-aligned: entry j activates on day j.
    let current: number[] | null = null;
    for (let t = 0; t < days; t++) {
      if (t < weightsHistory.length) current = weightsHistory[t].weights;
      activeWeights[t] = current;
    }
  }

  const equity = new Array<number>(days + 1);
  equity[0] = 1;
  for (let t = 0; t < days; t++) {
    const w = activeWeights[t];
    if (!w) {
      equity[t + 1] = equity[t];
      continue;
    }
    if (w.length !== k) {
      throw new Error(
        `counterfactualEquity: weights length ${w.length} != algos ${k}`,
      );
    }
    let portfolioReturn = 0;
    for (let i = 0; i < k; i++) portfolioReturn += w[i] * returnSeries[i][t];
    equity[t + 1] = equity[t] * (1 + portfolioReturn);
  }
  return equity;
}
