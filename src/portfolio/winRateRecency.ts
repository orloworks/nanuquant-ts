/**
 * Blend a baseline allocation with a tilt toward recent wins and payoff.
 * The shared tilt allocator handles softmax scoring and normalization.
 */
import { tiltAllocate } from "./tiltAllocate";

export interface WinRateRecencyOptions {
  /** EWMA half-life in periods (e.g. days). Lower = more reactive. Default 63. */
  halfLife?: number;
  /** [0, 1] — 0 = pure baseline, 1 = pure softmax tilt. Default 0.5. */
  tiltStrength?: number;
  /** Softmax temperature. Higher = flatter weights, lower = more concentration. Default 1. */
  temperature?: number;
  /**
   * Baseline weights to tilt away from. Must sum to ~1 and have length === N.
   * Typically HRP or inverseVolatility output. Required.
   */
  baseline: number[];
  /** Sleeves treated as cash (see `cashSleeveMask`): kept out of the tilt. */
  cashSleeves?: boolean[];
}

/**
 * EWMA-decayed fraction of positive returns.
 *
 * Weights more recent observations more heavily via lambda^age, where
 * lambda = 0.5^(1/halfLife). Returns 0 if the series is empty.
 */
export function ewmaWinRate(returns: number[], halfLife: number): number {
  if (returns.length === 0) return 0;
  if (halfLife <= 0) {
    // Degenerate: only the most recent observation matters.
    return returns[returns.length - 1] > 0 ? 1 : 0;
  }
  const lambda = Math.pow(0.5, 1 / halfLife);
  let weightedSum = 0;
  let weightTotal = 0;
  // Most recent observation (last index) has age 0 → weight 1.
  for (let i = returns.length - 1; i >= 0; i--) {
    const age = returns.length - 1 - i;
    const w = Math.pow(lambda, age);
    weightedSum += (returns[i] > 0 ? 1 : 0) * w;
    weightTotal += w;
  }
  return weightTotal > 0 ? weightedSum / weightTotal : 0;
}

/**
 * EWMA-decayed payoff ratio: avg-win / abs(avg-loss), with EWMA weights.
 *
 * Returns 0 when there are no losses (avoids Infinity propagating into the
 * softmax). The caller should treat 0 as "no information" rather than "bad."
 */
export function ewmaPayoffRatio(returns: number[], halfLife: number): number {
  if (returns.length === 0) return 0;
  const lambda = halfLife > 0 ? Math.pow(0.5, 1 / halfLife) : 0;
  let winSum = 0;
  let winW = 0;
  let lossSum = 0;
  let lossW = 0;
  for (let i = returns.length - 1; i >= 0; i--) {
    const age = returns.length - 1 - i;
    const w = halfLife > 0 ? Math.pow(lambda, age) : age === 0 ? 1 : 0;
    const r = returns[i];
    if (r > 0) {
      winSum += r * w;
      winW += w;
    } else if (r < 0) {
      lossSum += r * w;
      lossW += w;
    }
  }
  const avgWin = winW > 0 ? winSum / winW : 0;
  const avgLoss = lossW > 0 ? lossSum / lossW : 0;
  if (avgLoss === 0) return 0;
  return avgWin / Math.abs(avgLoss);
}

/**
 * Recency-weighted expectancy signal per asset.
 *
 * signal_i = ewmaWinRate × ewmaPayoffRatio
 *
 * If payoffRatio is 0 (no losses observed), falls back to ewmaWinRate so
 * a strategy that has only won isn't zeroed out.
 */
function expectancySignal(returns: number[], halfLife: number): number {
  const wr = ewmaWinRate(returns, halfLife);
  const pr = ewmaPayoffRatio(returns, halfLife);
  return pr > 0 ? wr * pr : wr;
}

/**
 * Compute recency-tilted allocation weights.
 *
 * @param returnSeries - 2D array, one daily return series per asset (rows = assets).
 * @param opts.baseline - Baseline weights (e.g. HRP). Must match returnSeries.length.
 * @returns Final weights summing to 1, respecting [minWeight, maxWeight].
 */
export function winRateRecencyWeights(
  returnSeries: number[][],
  opts: WinRateRecencyOptions,
): number[] {
  const n = returnSeries.length;
  if (n === 0) return [];
  if (opts.baseline.length !== n) {
    throw new Error(
      `winRateRecencyWeights: baseline length ${opts.baseline.length} != ${n}`,
    );
  }

  const halfLife = opts.halfLife ?? 63;
  const tiltStrength = opts.tiltStrength ?? 0.5;
  const temperature = opts.temperature ?? 1;

  const signals = returnSeries.map((s) => expectancySignal(s, halfLife));
  const { weights } = tiltAllocate(signals, {
    baseline: opts.baseline,
    tiltStrength,
    temperature,
    mode: "live",
    perStrategyExcluded: opts.cashSleeves,
  });
  return weights;
}
