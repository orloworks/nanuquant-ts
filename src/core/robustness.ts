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
import { getAnnualizationFactor, mean, quantile, std } from './utils';
import { alignPair, validateMinLength, validateProbability, validateReturns } from './validation';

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

export interface NeweyWestResult {
  /** Mean over its Newey-West standard error. */
  tStat: number;
  /** One-tailed p-value in the direction of the mean: `1 - Phi(|t|)`. */
  pValue: number;
  /** Bartlett lag used. */
  lags: number;
}

/**
 * Test whether the mean return differs from zero, robust to autocorrelation
 * (Newey-West / Bartlett-weighted long-run variance).
 *
 * `gamma_j = sum((x_t - m)(x_{t-j} - m)) / n`,
 * `longRun = gamma_0 + 2 sum_{j=1..L} (1 - j/(L+1)) gamma_j`,
 * `t = m / sqrt(longRun / n)`, `p = 1 - Phi(|t|)`. Double p for a two-sided test.
 *
 * @param returns - Period returns, or excess returns over a benchmark for a paired
 *   test. NaN values are dropped.
 * @param options.lags - Bartlett lag `L`. Default `floor(4 (n/100)^(2/9))` (0 when
 *   n <= 1). Clamped to `[0, n - 1]`.
 * @returns A constant series gives `t = 0, p = 1`; fewer than two observations, or a
 *   non-positive long-run variance, give NaN for both.
 *
 * @example
 * ```ts
 * neweyWestTTest(returns.map((r, i) => r - benchmark[i])); // { tStat, pValue, lags }
 * ```
 */
export function neweyWestTTest(
  returns: number[],
  options: { lags?: number } = {}
): NeweyWestResult {
  if (options.lags !== undefined && !Number.isInteger(options.lags)) {
    throw new MetricsError(`lags must be an integer, got ${options.lags}`);
  }
  const x = validateReturns(returns, { allowEmpty: true });
  const n = x.length;
  const defaultLags = n <= 1 ? 0 : Math.floor(4 * (n / 100) ** (2 / 9));
  const lags = Math.max(0, Math.min(options.lags ?? defaultLags, n - 1));
  if (n < 2) return { tStat: NaN, pValue: NaN, lags };
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of x) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (lo === hi) return { tStat: 0, pValue: 1, lags };

  const m = mean(x);
  const d = x.map((v) => v - m);
  let longRun = 0;
  for (let t = 0; t < n; t++) longRun += d[t] * d[t];
  longRun /= n;
  for (let j = 1; j <= lags; j++) {
    let gamma = 0;
    for (let t = j; t < n; t++) gamma += d[t] * d[t - j];
    longRun += (2 * (1 - j / (lags + 1)) * gamma) / n;
  }
  const varMean = longRun / n;
  if (!(varMean > 0)) return { tStat: NaN, pValue: NaN, lags };
  const tStat = m / Math.sqrt(varMean);
  return { tStat, pValue: normCdf(-Math.abs(tStat)), lags };
}

/**
 * Benjamini-Hochberg false-discovery-rate adjusted p-values.
 *
 * Over the `m` present p-values sorted ascending (ties keep input order), the value
 * at rank `k` is `min(1, min_{j >= k} p_(j) m / j)`.
 *
 * @param pValues - Raw p-values in [0, 1]. A NaN is left out of the family and comes
 *   back as NaN in its position.
 * @returns Adjusted p-values in the input order.
 * @throws MetricsError if a p-value is outside [0, 1].
 *
 * @example
 * ```ts
 * benjaminiHochberg([0.01, 0.04, 0.03]); // [0.03, 0.04, 0.04]
 * ```
 */
export function benjaminiHochberg(pValues: number[]): number[] {
  const order: number[] = [];
  for (let i = 0; i < pValues.length; i++) {
    const p = pValues[i];
    if (Number.isNaN(p)) continue;
    if (p < 0 || p > 1) throw new MetricsError(`p-values must be in [0, 1], got ${p}`);
    order.push(i);
  }
  order.sort((a, b) => pValues[a] - pValues[b]); // stable: ties keep input order
  const m = order.length;
  const out = new Array<number>(pValues.length).fill(NaN);
  let running = 1;
  for (let k = m - 1; k >= 0; k--) {
    running = Math.min(running, (pValues[order[k]] * m) / (k + 1));
    out[order[k]] = running;
  }
  return out;
}

export interface TailProfile {
  /** `min(0.5 * tailConcentration + 0.5 * min(wrDelta / 0.15, 1), 1)`; read it with {@link fragilityBand}. */
  tailScore: number;
  /** Share of total gains from gain days at or above the `quantile` of the gains; 0 with fewer than two gain days. */
  tailConcentration: number;
  /** Population `mean(z^4) - 3`; 0 when there is no spread. */
  excessKurtosis: number;
  /** Share of winning periods. */
  baseWinRate: number;
  /** Win rate over periods with `|r|` strictly below the `quantile` of `|r|`; the base rate when fewer than 5 remain. */
  strippedWinRate: number;
  /** `max(baseWinRate - strippedWinRate, 0)`. */
  wrDelta: number;
}

/**
 * How much of a win rate and of the gains rests on a few extreme days.
 *
 * @param returns - Period returns (for a signal, the returns on the days it fired).
 * @param benchmark - Benchmark returns on the same periods. A period is a win when the
 *   return beats the benchmark, or beats 0 without one. Rows where either is missing
 *   are dropped.
 * @param options.quantile - Cut point for the extreme days, as a fraction (linear
 *   interpolation). Default 0.95.
 * @returns Every field is NaN with fewer than 5 periods.
 * @throws BenchmarkMismatchError if `benchmark` differs in length from `returns`.
 * @throws Error if `quantile` is outside [0, 1].
 *
 * @example
 * ```ts
 * tailProfile([0.01, -0.02, 0.03, 0.01, -0.01, 0.2]).baseWinRate; // 0.666...
 * ```
 */
export function tailProfile(
  returns: number[],
  benchmark?: number[],
  options: { quantile?: number } = {}
): TailProfile {
  const q = options.quantile ?? 0.95;
  validateProbability(q, 'quantile');
  let r: number[];
  let b: number[];
  if (benchmark === undefined) {
    r = validateReturns(returns);
    b = new Array<number>(r.length).fill(0);
  } else {
    [r, b] = alignPair(returns, benchmark);
  }
  const n = r.length;
  if (n < 5) {
    return {
      tailScore: NaN,
      tailConcentration: NaN,
      excessKurtosis: NaN,
      baseWinRate: NaN,
      strippedWinRate: NaN,
      wrDelta: NaN,
    };
  }
  const abs = r.map(Math.abs);
  const cut = quantile(abs, q);
  let wins = 0;
  let kept = 0;
  let keptWins = 0;
  for (let i = 0; i < n; i++) {
    const win = r[i] > b[i];
    if (win) wins++;
    if (abs[i] < cut) {
      kept++;
      if (win) keptWins++;
    }
  }
  const base = wins / n;
  const stripped = kept >= 5 ? keptWins / kept : base;
  const wrDelta = Math.max(base - stripped, 0);
  const gains = r.filter((v) => v > 0).sort((x, y) => x - y);
  let total = 0;
  for (const g of gains) total += g;
  let concentration = 0;
  if (gains.length > 1 && total > 0) {
    // The gains at and above the `quantile` rank; by position, so ties don't all count.
    let top = 0;
    for (let i = Math.ceil(q * (gains.length - 1)); i < gains.length; i++) top += gains[i];
    concentration = top / total;
  }
  const sigma = std(r, 0);
  let kurt = 0;
  if (sigma > 0) {
    const m = mean(r);
    let s4 = 0;
    for (const v of r) s4 += ((v - m) / sigma) ** 4;
    kurt = s4 / n - 3;
  }
  return {
    tailScore: Math.min(0.5 * concentration + 0.5 * Math.min(wrDelta / 0.15, 1), 1),
    tailConcentration: concentration,
    excessKurtosis: kurt,
    baseWinRate: base,
    strippedWinRate: stripped,
    wrDelta,
  };
}

/**
 * Count-weighted coefficient of variation of win rates across a parameter grid.
 *
 * `min(1, sqrt(var) / |mean|)` with `mean = sum(n * wr) / sum(n)` and
 * `var = sum(n * (wr - mean)^2) / sum(n)`. Read it with {@link fragilityBand}.
 *
 * @param winRates - Win rate of each grid cell.
 * @param counts - Observations behind each cell, the weights. Cells with a NaN win
 *   rate or a count <= 0 (or NaN) are skipped.
 * @returns NaN when the mean is 0 or no cell counts.
 * @throws MetricsError if the inputs differ in length.
 *
 * @example
 * ```ts
 * fragility([0.5, 0.6, 0.4], [100, 100, 100]); // 0.163299...
 * ```
 */
export function fragility(winRates: number[], counts: number[]): number {
  if (winRates.length !== counts.length) {
    throw new MetricsError(
      `winRates and counts differ in length (${winRates.length} vs ${counts.length})`
    );
  }
  const wr: number[] = [];
  const n: number[] = [];
  for (let i = 0; i < winRates.length; i++) {
    if (!Number.isNaN(winRates[i]) && counts[i] > 0) {
      wr.push(winRates[i]);
      n.push(counts[i]);
    }
  }
  let weight = 0;
  let sw = 0;
  for (let i = 0; i < wr.length; i++) {
    weight += n[i];
    sw += n[i] * wr[i];
  }
  if (!(weight > 0)) return NaN;
  const m = sw / weight;
  let sv = 0;
  for (let i = 0; i < wr.length; i++) sv += n[i] * (wr[i] - m) ** 2;
  return m === 0 ? NaN : Math.min(1, Math.sqrt(sv / weight) / Math.abs(m));
}

export type FragilityBand = 'robust' | 'stable' | 'moderate' | 'fragile' | 'very fragile';

/**
 * Band for a {@link fragility} score or a {@link tailProfile} `tailScore`: strict `<`
 * at 0.15, 0.35, 0.55 and 0.75.
 *
 * @returns The band, or null for NaN.
 */
export function fragilityBand(score: number): FragilityBand | null {
  if (Number.isNaN(score)) return null;
  if (score < 0.15) return 'robust';
  if (score < 0.35) return 'stable';
  if (score < 0.55) return 'moderate';
  if (score < 0.75) return 'fragile';
  return 'very fragile';
}
