/**
 * Risk of the current holdings, as opposed to the strategy's own return history.
 * Ports Python nanuquant's `holdings_returns` and `marginal_contribution_to_risk`,
 * plus the concentration and turnover of a weight vector (`hhi`,
 * `effective_holdings`, `turnover`).
 */

import { InsufficientDataError, MetricsError } from '../exceptions';
import { sampleCovMatrix } from './covariance';
import { getConfig } from "../config";
import { calmar, sharpe, sortino } from "../core/performance";
import { cagr } from "../core/returns";
import { maxDrawdown, ulcerIndex, volatility } from "../core/risk";
import { isMissing } from "../core/validation";
import type { PortfolioMetrics } from "./frontier";

export interface MCRResult {
  /** Marginal contribution to risk per asset: (Σw)_i / σ_p. */
  mcr: number[];
  /** Share of portfolio risk per asset: w_i · MCR_i / σ_p (sums to 1). */
  pcr: number[];
  /** Portfolio volatility per period (not annualised). */
  totalRisk: number;
}

function checkInputs(returnSeries: number[][], weights: number[]): void {
  if (weights.length !== returnSeries.length) {
    throw new MetricsError(
      `Weight count (${weights.length}) must match asset count (${returnSeries.length})`
    );
  }
  if (!weights.every(Number.isFinite)) {
    throw new MetricsError('Weights must be finite');
  }
  const T = returnSeries.length > 0 ? returnSeries[0].length : 0;
  if (returnSeries.some((s) => s.length !== T)) {
    throw new MetricsError('Every asset return series must have the same length');
  }
}

/** Indices of the periods where every listed asset has a return (no NaN). */
function completeRows(returnSeries: number[][], assets: number[]): number[] {
  const T = returnSeries.length > 0 ? returnSeries[0].length : 0;
  const rows: number[] = [];
  for (let t = 0; t < T; t++) {
    if (assets.every((i) => !Number.isNaN(returnSeries[i][t]))) rows.push(t);
  }
  return rows;
}

/**
 * Returns the current holdings would have earned over the given history.
 *
 * Historical simulation of today's book: each period's return is Σ w_i · r_i with the
 * weights held constant. Pass the result to any return-based metric (`historicalVar`,
 * `cvar`, `volatility`...) to measure what is held now rather than what was held then.
 * Constant weights are exact for a one-period horizon and an approximation over longer
 * ones. Linear positions only: options need a delta or full revaluation.
 *
 * @param returnSeries - returnSeries[i] = asset i's returns (all the same length).
 * @param weights - Position value / NAV per asset. Signed (negative is short) and not
 *   renormalised: a sum above 1 is leverage, below 1 holds the rest in cash at 0 return.
 * @returns Portfolio return per period. Periods where an asset with a non-zero weight is
 *   NaN are dropped; zero-weight assets never drop a period.
 *
 * @example
 * ```ts
 * holdingsReturns([[0.01, -0.02, 0.03], [0.02, 0.01, -0.01]], [0.5, 0.25]);
 * // [0.01, -0.0075, 0.0125]
 * ```
 */
export function holdingsReturns(returnSeries: number[][], weights: number[]): number[] {
  checkInputs(returnSeries, weights);
  const held = weights.flatMap((w, i) => (w !== 0 ? [i] : []));
  return completeRows(returnSeries, held).map((t) => {
    let r = 0;
    for (const i of held) r += weights[i] * returnSeries[i][t];
    return r;
  });
}

/**
 * Marginal contribution to risk (Euler decomposition) of the given weights, from the
 * sample covariance of the periods where every asset is present.
 *
 * @param returnSeries - returnSeries[i] = asset i's returns (all the same length).
 * @param weights - Weight per asset.
 * @throws InsufficientDataError if fewer than two periods have every asset present.
 */
export function marginalContributionToRisk(
  returnSeries: number[][],
  weights: number[]
): MCRResult {
  if (returnSeries.length === 0) throw new MetricsError('Returns matrix is empty');
  checkInputs(returnSeries, weights);
  const n = returnSeries.length;
  const rows = completeRows(returnSeries, weights.map((_, i) => i));
  if (rows.length < 2) {
    throw new InsufficientDataError(2, rows.length, 'marginalContributionToRisk');
  }
  const cov = sampleCovMatrix(returnSeries.map((s) => rows.map((t) => s[t])));

  const sigmaW = cov.map((row) => row.reduce((acc, c, j) => acc + c * weights[j], 0));
  const portVar = weights.reduce((acc, w, i) => acc + w * sigmaW[i], 0);
  if (portVar <= 0) {
    return { mcr: new Array(n).fill(0), pcr: new Array(n).fill(1 / n), totalRisk: 0 };
  }
  const portVol = Math.sqrt(portVar);
  const mcr = sigmaW.map((v) => v / portVol);
  let pcr = mcr.map((m, i) => (weights[i] * m) / portVol);
  const pcrSum = pcr.reduce((a, b) => a + b, 0);
  if (pcrSum > 0) pcr = pcr.map((p) => p / pcrSum);
  return { mcr, pcr, totalRisk: portVol };
}

/**
 * Herfindahl-Hirschman index of portfolio weights: `sum(w_i^2)`.
 *
 * @param weights - Weights as fractions, used as given (not normalised to sum to 1),
 *   so a half-invested book scores lower than the same book fully invested.
 * @returns `1/n` for `n` equal weights, 1 for a single full holding, 0 for no
 *   weights; NaN if any weight is NaN.
 *
 * @example
 * ```ts
 * hhi([0.5, 0.25, 0.25]); // 0.375
 * ```
 */
export function hhi(weights: number[]): number {
  let s = 0;
  for (const w of weights) s += w * w;
  return s;
}

/**
 * Effective number of holdings: `1 / sum(w_i^2)`, the inverse of {@link hhi}.
 *
 * @param weights - Weights as fractions, used as given (not normalised).
 * @returns `n` for `n` equal weights summing to 1; NaN when every weight is zero,
 *   there are no weights, or a weight is NaN.
 *
 * @example
 * ```ts
 * effectiveHoldings([0.25, 0.25, 0.25, 0.25]); // 4
 * ```
 */
export function effectiveHoldings(weights: number[]): number {
  const s2 = hhi(weights);
  return s2 > 0 ? 1 / s2 : NaN;
}

/**
 * One-way turnover between two weight vectors: `0.5 * sum(|new_i - old_i|)`.
 *
 * @param newWeights - Weights after the trade, as fractions.
 * @param oldWeights - Weights before, over the same assets in the same order. An
 *   asset entering or leaving the book is a 0 on the side where it is absent.
 * @returns Fraction of the book traded one way: moving fully from one asset to
 *   another is 1 (two-way turnover would be 2). NaN if any weight is NaN.
 * @throws MetricsError if the vectors differ in length.
 *
 * @example
 * ```ts
 * turnover([0.6, 0.4, 0.0], [0.5, 0.3, 0.2]); // 0.2
 * ```
 */
export function turnover(newWeights: number[], oldWeights: number[]): number {
  if (newWeights.length !== oldWeights.length) {
    throw new MetricsError(
      `weight vectors differ in length: ${newWeights.length} vs ${oldWeights.length}`
    );
  }
  let s = 0;
  for (let i = 0; i < newWeights.length; i++) s += Math.abs(newWeights[i] - oldWeights[i]);
  return 0.5 * s;
}

/**
 * Per-period one-way turnover of a rebalanced portfolio, after price drift, cash
 * included: `0.5 * (sum_i |w_t,i - d_t,i| + |c_t - c^d_t|)` with drifted weights
 * `d_t = w_{t-1} (1 + r_t) / (1 + w_{t-1} . r_t)`, `c_t = 1 - sum_i w_t,i` and
 * `c^d_t = 1 - sum_i d_t,i`. A period that only lets the weights drift trades nothing.
 *
 * Weight not in an asset (`1 - sum(w)`, negative when levered) is cash at a zero
 * return, so going from 0% to 50% invested churns 0.5 and from 2x to 1x leverage 1.0.
 * Turnover from flows into or out of the account is not counted.
 *
 * @param weights - Target weights held at the end of each period: `weights[t][i]`,
 *   rows are periods, columns assets.
 * @param assetReturns - `assetReturns[t][i]`, the return of asset `i` between the
 *   rebalances at `t - 1` and `t`; same shape.
 * @returns Churn per period as a fraction of the book; the first period is 0. NaN for
 *   a period with a non-finite weight (in it or the period before) or return, or a
 *   portfolio value `1 + w_{t-1} . r_t` that is not positive.
 * @throws MetricsError if the shapes differ or a row has the wrong length.
 *
 * @example
 * ```ts
 * churn([[0.5, 0.5], [0.5, 0.5]], [[0, 0], [0.1, -0.1]]); // [0, 0.05]
 * ```
 */
export function churn(weights: number[][], assetReturns: number[][]): number[] {
  const n = weights.length ? weights[0].length : 0;
  if (
    weights.length !== assetReturns.length ||
    weights.some((w, t) => w.length !== n || assetReturns[t].length !== n)
  ) {
    throw new MetricsError('weights and assetReturns must have the same (periods x assets) shape');
  }
  const finite = (row: number[]): boolean => row.every(Number.isFinite);
  const out = weights.map(() => NaN);
  if (out.length) out[0] = finite(weights[0]) ? 0 : NaN;
  for (let t = 1; t < weights.length; t++) {
    const [prev, w, r] = [weights[t - 1], weights[t], assetReturns[t]];
    if (!(finite(w) && finite(prev) && finite(r))) continue;
    let growth = 0;
    for (let i = 0; i < n; i++) growth += prev[i] * r[i];
    const value = 1 + growth;
    if (!(value > 0)) continue;
    let traded = 0;
    let wSum = 0;
    let dSum = 0;
    for (let i = 0; i < n; i++) {
      const drifted = (prev[i] * (1 + r[i])) / value;
      traded += Math.abs(w[i] - drifted);
      wSum += w[i];
      dSum += drifted;
    }
    out[t] = 0.5 * (traded + Math.abs(1 - wSum - (1 - dSum)));
  }
  return out;
}

/**
 * One portfolio model shared by the frontier and walk-forward: weights are set at
 * the start of a window and then held (buy-and-hold), so each asset's weight drifts
 * with its own returns until the next rebalance.
 *
 * Rebalancing back to fixed weights every period instead would add a daily
 * rebalancing effect (a "volatility harvest" or drag) that no real allocation at a
 * weekly/monthly/quarterly cadence experiences.
 */

/**
 * Daily returns of a portfolio that buys `weights` at the start and then holds.
 *
 * A period where a held asset's return is missing is NaN and leaves the holdings
 * unchanged, so a gap never compounds into the later periods. A gap in an asset
 * held at zero weight doesn't affect the portfolio's return.
 *
 * @param returns - Asset returns, one array per asset, all the same length.
 * @param weights - Starting weights (one per asset).
 * @returns Portfolio return per period.
 */
export function buyAndHoldReturns(
  returns: number[][],
  weights: number[],
): number[] {
  const n = returns.length;
  const T = n > 0 ? returns[0].length : 0;
  const holdings = weights.slice();
  let prevTotal = holdings.reduce((a, b) => a + b, 0);
  const out = new Array<number>(T);
  for (let t = 0; t < T; t++) {
    // Only a gap in an asset actually held voids the period.
    let missing = false;
    for (let i = 0; i < n; i++) {
      if (holdings[i] !== 0 && isMissing(returns[i][t])) {
        missing = true;
        break;
      }
    }
    if (missing) {
      out[t] = NaN;
      continue;
    }
    let total = 0;
    for (let i = 0; i < n; i++) {
      if (holdings[i] !== 0) holdings[i] *= 1 + returns[i][t];
      total += holdings[i];
    }
    out[t] = prevTotal > 0 ? total / prevTotal - 1 : 0;
    prevTotal = total;
  }
  return out;
}

/**
 * Standard metric set for a portfolio return series.
 *
 * @param rets - Portfolio returns per period.
 * @param periodsPerYear - Annualization factor. Default: the global config (252).
 */
export function portfolioMetrics(
  rets: number[],
  periodsPerYear = getConfig().periodsPerYear,
): PortfolioMetrics {
  if (rets.length === 0) {
    return {
      annualizedReturn: 0,
      volatility: 0,
      maxDrawdown: 0,
      sharpe: 0,
      sortino: 0,
      calmar: 0,
      ulcerIndex: 0,
    };
  }
  return {
    annualizedReturn: cagr(rets, { periodsPerYear }),
    volatility: volatility(rets, { periodsPerYear }),
    maxDrawdown: maxDrawdown(rets),
    sharpe: sharpe(rets, { periodsPerYear }),
    sortino: sortino(rets, { periodsPerYear }),
    calmar: calmar(rets, { periodsPerYear }),
    ulcerIndex: ulcerIndex(rets),
  };
}
