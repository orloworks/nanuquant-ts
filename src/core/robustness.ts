/**
 * Sharpe-ratio robustness metrics (Bailey & López de Prado): probabilistic and
 * deflated Sharpe ratios, minimum track record length and the expected maximum
 * Sharpe ratio across trials.
 *
 * Sharpe inputs and outputs are annualized, like {@link sharpe}; the statistics are
 * computed on the per-observation Sharpe ratio SR = mean / std.
 */

import { getConfig } from '../config';
import { MetricsError } from '../exceptions';
import { normCdf, normPpfAccurate } from '../stats/normal';
import { kurtosis, skewness } from './distribution';
import { getAnnualizationFactor, mean, std } from './utils';
import { validateMinLength, validateReturns } from './validation';

const EULER_GAMMA = 0.5772156649015329;

interface SharpeMoments {
  n: number;
  /** Per-observation Sharpe ratio; +-Infinity or 0 for a constant series. */
  sr: number;
  /** Variance factor 1 - g3*SR + (g4 - 1)/4 * SR^2; 1 for a constant series. */
  v: number;
  /** Benchmark converted to per-observation units. */
  bench: number;
  constant: boolean;
}

function sharpeMoments(
  returns: number[],
  benchmarkSharpe: number,
  periodsPerYear: number | undefined,
  metric: string
): SharpeMoments {
  const r = validateReturns(returns);
  validateMinLength(r, 3, metric);
  const ann = getAnnualizationFactor(periodsPerYear ?? getConfig().periodsPerYear);
  const bench = benchmarkSharpe / Math.sqrt(ann);
  const m = mean(r);
  // Rounding can leave a tiny nonzero std for a constant series, which would give a
  // huge SR and NaN higher moments; treat it as zero volatility.
  if (r.every((x) => x === r[0])) {
    const sr = m > 0 ? Infinity : m < 0 ? -Infinity : 0;
    return { n: r.length, sr, v: 1, bench, constant: true };
  }
  const sr = m / std(r, 1);
  // With g3 the skewness and g4 the raw kurtosis (excess + 3):
  // 1 - g3*SR + (g4 - 1)/4 * SR^2 = 1 + SR^2/2 - g3*SR + excess/4 * SR^2.
  const v = Math.abs(1 + 0.5 * sr * sr - skewness(r) * sr + (kurtosis(r) / 4) * sr * sr);
  return { n: r.length, sr, v, bench, constant: false };
}

/**
 * Probabilistic Sharpe Ratio: the probability that the true Sharpe ratio exceeds a
 * benchmark, given the sample's length, skewness and kurtosis.
 *
 * `PSR = Phi((SR - SR*) * sqrt(n - 1) / sqrt(1 - g3*SR + (g4 - 1)/4 * SR^2))`, with SR
 * the per-observation Sharpe ratio, SR* the benchmark in the same units, g3 the
 * skewness and g4 the raw kurtosis (bias-corrected sample moments).
 *
 * @param returns - Period returns (at least 3).
 * @param options.benchmarkSharpe - Benchmark Sharpe ratio, annualized. Default: 0.
 * @param options.periodsPerYear - Periods per year, to de-annualize the benchmark.
 * @returns Probability in [0, 1]. A constant series has SR = +Infinity, -Infinity or 0
 *   by the sign of its return; 0.5 when SR and the benchmark are both 0.
 * @throws InsufficientDataError for fewer than 3 returns.
 *
 * @example
 * ```ts
 * probabilisticSharpeRatio(returns);                          // P(SR > 0)
 * probabilisticSharpeRatio(returns, { benchmarkSharpe: 0.5 }); // P(SR > 0.5 annualized)
 * ```
 */
export function probabilisticSharpeRatio(
  returns: number[],
  options: { benchmarkSharpe?: number; periodsPerYear?: number } = {}
): number {
  const { benchmarkSharpe = 0, periodsPerYear } = options;
  const { n, sr, v, bench, constant } = sharpeMoments(
    returns, benchmarkSharpe, periodsPerYear, 'probabilisticSharpeRatio'
  );
  if (constant) return sr > bench ? 1 : sr < bench ? 0 : 0.5;
  const se = Math.sqrt(v / (n - 1));
  if (se === 0) return sr > bench ? 1 : 0;
  return normCdf((sr - bench) / se);
}

/**
 * Expected maximum Sharpe ratio among `nTrials` independent trials with no skill,
 * whose Sharpe ratios have standard deviation `sharpeStd` (Bailey & López de Prado):
 *
 * `E[max SR] = sharpeStd * ((1 - gamma) * PhiInv(1 - 1/N) + gamma * PhiInv(1 - 1/(N e)))`,
 * with gamma the Euler-Mascheroni constant.
 *
 * @param nTrials - Number of trials (>= 1). One trial gives 0.
 * @param sharpeStd - Standard deviation of the trials' Sharpe ratios (>= 0), in the
 *   units the result should have (annualized for {@link deflatedSharpeRatio}).
 * @returns Expected maximum Sharpe ratio.
 * @throws MetricsError if `nTrials < 1` or `sharpeStd < 0`.
 *
 * @example
 * ```ts
 * expectedMaxSharpe(100, 1); // ~2.53
 * ```
 */
export function expectedMaxSharpe(nTrials: number, sharpeStd: number): number {
  if (!(nTrials >= 1)) throw new MetricsError(`nTrials must be >= 1, got ${nTrials}`);
  if (!(sharpeStd >= 0)) throw new MetricsError(`sharpeStd must be >= 0, got ${sharpeStd}`);
  if (nTrials === 1) return 0;
  return (
    sharpeStd *
    ((1 - EULER_GAMMA) * normPpfAccurate(1 - 1 / nTrials) +
      EULER_GAMMA * normPpfAccurate(1 - 1 / (nTrials * Math.E)))
  );
}

/**
 * Sharpe ratio less the expected maximum Sharpe ratio of `nTrials` no-skill trials:
 * `rawSharpe - expectedMaxSharpe(nTrials, sharpeStd)`.
 *
 * @param rawSharpe - Observed Sharpe ratio (same units as `sharpeStd`).
 * @param nTrials - Number of trials (>= 1).
 * @param sharpeStd - Standard deviation of the trials' Sharpe ratios (>= 0).
 * @returns The haircut Sharpe ratio; negative when the selection could be luck.
 * @throws MetricsError if `nTrials < 1` or `sharpeStd < 0`.
 *
 * @example
 * ```ts
 * deflatedSharpeHaircut(1.2, 10, 0.5); // 1.2 - 0.787 = 0.413
 * ```
 */
export function deflatedSharpeHaircut(
  rawSharpe: number,
  nTrials: number,
  sharpeStd: number
): number {
  return rawSharpe - expectedMaxSharpe(nTrials, sharpeStd);
}

/**
 * Deflated Sharpe Ratio: the {@link probabilisticSharpeRatio} against the expected
 * maximum Sharpe ratio of `nTrials` no-skill trials ({@link expectedMaxSharpe}).
 * Near 1 suggests skill; near 0 suggests the best of many backtests by chance.
 *
 * @param returns - Period returns (at least 3).
 * @param options.nTrials - Number of independent trials (backtests) tried, >= 1.
 * @param options.sharpeStd - Standard deviation of the trials' annualized Sharpe ratios.
 * @param options.periodsPerYear - Periods per year, to de-annualize the benchmark.
 * @returns Probability in [0, 1].
 * @throws InsufficientDataError for fewer than 3 returns; MetricsError for invalid trials.
 *
 * @example
 * ```ts
 * deflatedSharpeRatio(returns, { nTrials: 100, sharpeStd: 0.5 });
 * ```
 */
export function deflatedSharpeRatio(
  returns: number[],
  options: { nTrials: number; sharpeStd: number; periodsPerYear?: number }
): number {
  const { nTrials, sharpeStd, periodsPerYear } = options;
  return probabilisticSharpeRatio(returns, {
    benchmarkSharpe: expectedMaxSharpe(nTrials, sharpeStd),
    periodsPerYear,
  });
}

/**
 * Minimum Track Record Length: how many observations are needed to say, at the given
 * confidence, that the Sharpe ratio exceeds a benchmark (Bailey & López de Prado).
 *
 * `n* = ceil(1 + (1 - g3*SR + (g4 - 1)/4 * SR^2) * (PhiInv(confidence) / (SR - SR*))^2)`,
 * with the moments of {@link probabilisticSharpeRatio}.
 *
 * @param returns - Period returns (at least 3), for the Sharpe ratio and moments.
 * @param options.confidence - Confidence level in (0, 1). Default: 0.95.
 * @param options.benchmarkSharpe - Benchmark Sharpe ratio, annualized. Default: 0.
 * @param options.unit - `'obs'` for a whole number of observations, or `'years'` for
 *   that number divided by `periodsPerYear`.
 * @param options.periodsPerYear - Periods per year. Default: config (252).
 * @returns Required track record; Infinity when SR does not exceed the benchmark. A
 *   constant positive series needs `ceil(1 + PhiInv(confidence)^2 / 2)` observations.
 * @throws InsufficientDataError for fewer than 3 returns; MetricsError for a
 *   confidence outside (0, 1).
 *
 * @example
 * ```ts
 * minimumTrackRecordLength(returns, { unit: 'years' });
 * minimumTrackRecordLength(returns, { confidence: 0.99, benchmarkSharpe: 0.5, unit: 'obs' });
 * ```
 */
export function minimumTrackRecordLength(
  returns: number[],
  options: {
    confidence?: number;
    benchmarkSharpe?: number;
    unit: 'obs' | 'years';
    periodsPerYear?: number;
  }
): number {
  const { confidence = 0.95, benchmarkSharpe = 0, unit, periodsPerYear } = options;
  if (!(confidence > 0 && confidence < 1)) {
    throw new MetricsError(`confidence must be in (0, 1), got ${confidence}`);
  }
  if (unit !== 'obs' && unit !== 'years') {
    throw new MetricsError(`unit must be 'obs' or 'years', got ${String(unit)}`);
  }
  const { sr, v, bench } = sharpeMoments(
    returns, benchmarkSharpe, periodsPerYear, 'minimumTrackRecordLength'
  );
  const z = normPpfAccurate(confidence);
  let obs: number;
  if (sr <= bench) {
    obs = Infinity;
  } else if (sr === Infinity) {
    obs = Math.ceil(1 + 0.5 * z * z); // the formula's limit as SR -> infinity
  } else {
    obs = Math.ceil(1 + v * (z / (sr - bench)) ** 2);
  }
  if (unit === 'obs') return obs;
  return obs / getAnnualizationFactor(periodsPerYear ?? getConfig().periodsPerYear);
}
