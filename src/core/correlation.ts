/**
 * Correlation metrics for nanuquant.
 *
 * This module provides correlation-based metrics including conditional correlations.
 */

import { mean, std, sum } from './utils';
import { isMissing, alignPair, validateBenchmarkMatch, validateWindow } from './validation';
import { toDrawdownSeries } from './risk';

/**
 * Calculate Pearson correlation coefficient.
 *
 * @param x - First array.
 * @param y - Second array.
 * @returns Pearson correlation coefficient (-1 to 1).
 *
 * @example
 * ```ts
 * const x = [0.02, -0.01, 0.03, 0.01, -0.02];
 * const y = [0.01, -0.02, 0.02, 0.01, -0.01];
 * correlation(x, y); // ~0.77
 * ```
 */
export function correlation(x: number[], y: number[]): number {
  const [validatedX, validatedY] = alignPair(x, y, { allowEmpty: true });

  if (validatedX.length < 2) {
    return 0.0;
  }

  const n = validatedX.length;
  const meanX = mean(validatedX);
  const meanY = mean(validatedY);

  // Sample covariance (N-1 denominator)
  const covSum = sum(
    validatedX.map((xi, i) => (xi - meanX) * (validatedY[i] - meanY))
  );
  const cov = covSum / (n - 1);

  // Sample standard deviations
  const stdX = std(validatedX, 1);
  const stdY = std(validatedY, 1);

  if (stdX === 0 || stdY === 0) {
    return 0.0;
  }

  return cov / (stdX * stdY);
}

/**
 * Calculate sample covariance.
 *
 * @param x - First array.
 * @param y - Second array.
 * @param ddof - Delta degrees of freedom. Default: 1 (sample covariance).
 * @returns Sample covariance.
 *
 * @example
 * ```ts
 * const x = [0.02, -0.01, 0.03, 0.01, -0.02];
 * const y = [0.01, -0.02, 0.02, 0.01, -0.01];
 * covariance(x, y); // ~0.000175
 * ```
 */
export function covariance(x: number[], y: number[], ddof: number = 1): number {
  const [validatedX, validatedY] = alignPair(x, y, { allowEmpty: true });

  if (validatedX.length <= ddof) {
    return 0.0;
  }

  const n = validatedX.length;
  const meanX = mean(validatedX);
  const meanY = mean(validatedY);

  const covSum = sum(
    validatedX.map((xi, i) => (xi - meanX) * (validatedY[i] - meanY))
  );

  return covSum / (n - ddof);
}

/**
 * Calculate correlation during downside regimes.
 *
 * Measures correlation specifically during periods when the first series
 * experiences returns below the threshold.
 *
 * @param returns1 - First return series (used to define downside regime).
 * @param returns2 - Second return series.
 * @param options - Optional parameters.
 * @param options.threshold - Return threshold defining "downside". Default: 0.
 * @returns Pearson correlation during downside periods (-1 to 1), or NaN if insufficient data.
 *
 * @example
 * ```ts
 * const r1 = [0.02, -0.03, -0.01, 0.01, -0.02];
 * const r2 = [0.01, -0.02, 0.02, 0.01, -0.01];
 * downsideCorrelation(r1, r2); // correlation when r1 < 0
 * ```
 */
export function downsideCorrelation(
  returns1: number[],
  returns2: number[],
  options: { threshold?: number } = {}
): number {
  const [validated1, validated2] = alignPair(returns1, returns2, { allowEmpty: true });

  const { threshold = 0.0 } = options;

  // Filter to downside periods (where returns1 < threshold)
  const indices: number[] = [];
  for (let i = 0; i < validated1.length; i++) {
    if (validated1[i] < threshold) {
      indices.push(i);
    }
  }

  if (indices.length < 2) {
    return NaN;
  }

  const r1Down = indices.map((i) => validated1[i]);
  const r2Down = indices.map((i) => validated2[i]);

  return correlation(r1Down, r2Down);
}

/**
 * Calculate correlation during upside regimes.
 *
 * Measures correlation specifically during periods when the first series
 * experiences returns above the threshold.
 *
 * @param returns1 - First return series (used to define upside regime).
 * @param returns2 - Second return series.
 * @param options - Optional parameters.
 * @param options.threshold - Return threshold defining "upside". Default: 0.
 * @returns Pearson correlation during upside periods (-1 to 1), or NaN if insufficient data.
 *
 * @example
 * ```ts
 * const r1 = [0.02, -0.03, 0.01, 0.03, -0.02];
 * const r2 = [0.01, -0.02, 0.02, 0.01, -0.01];
 * upsideCorrelation(r1, r2); // correlation when r1 > 0
 * ```
 */
export function upsideCorrelation(
  returns1: number[],
  returns2: number[],
  options: { threshold?: number } = {}
): number {
  const [validated1, validated2] = alignPair(returns1, returns2, { allowEmpty: true });

  const { threshold = 0.0 } = options;

  // Filter to upside periods (where returns1 > threshold)
  const indices: number[] = [];
  for (let i = 0; i < validated1.length; i++) {
    if (validated1[i] > threshold) {
      indices.push(i);
    }
  }

  if (indices.length < 2) {
    return NaN;
  }

  const r1Up = indices.map((i) => validated1[i]);
  const r2Up = indices.map((i) => validated2[i]);

  return correlation(r1Up, r2Up);
}

/**
 * Calculate the rolling Pearson correlation of two same-length series.
 *
 * Positional, like the other rolling metrics: the output has the input's length and
 * is NaN for the first `windowSize - 1` positions, for any window where either series
 * is missing (NaN), and where either series is constant over the window (correlation
 * undefined).
 *
 * @param x - First series (e.g. strategy returns).
 * @param y - Second series observed on the same periods (e.g. benchmark).
 * @param windowSize - Size of the rolling window. Default: 126.
 * @returns Array of rolling correlations.
 * @throws BenchmarkMismatchError if the series differ in length.
 *
 * @example
 * ```ts
 * const x = [0.01, 0.02, -0.01, 0.03, 0.01, -0.02, 0.02];
 * const y = [0.005, 0.01, -0.02, 0.02, 0.005, -0.01, 0.01];
 * rollingCorrelation(x, y, 5);
 * ```
 */
export function rollingCorrelation(
  x: number[],
  y: number[],
  windowSize: number = 126
): number[] {
  validateBenchmarkMatch(x, y);
  validateWindow(windowSize, 'windowSize');
  const result: number[] = new Array(x.length).fill(NaN);

  for (let i = windowSize - 1; i < x.length; i++) {
    const start = i - windowSize + 1;
    let sx = 0;
    let sy = 0;
    let flatX = true;
    let flatY = true;
    let missing = false;
    for (let j = start; j <= i; j++) {
      if (Number.isNaN(x[j]) || Number.isNaN(y[j])) {
        missing = true;
        break;
      }
      sx += x[j];
      sy += y[j];
      if (x[j] !== x[start]) flatX = false;
      if (y[j] !== y[start]) flatY = false;
    }
    if (missing || flatX || flatY) continue;
    const mx = sx / windowSize;
    const my = sy / windowSize;
    let cov = 0;
    let vx = 0;
    let vy = 0;
    for (let j = start; j <= i; j++) {
      const dx = x[j] - mx;
      const dy = y[j] - my;
      cov += dx * dy;
      vx += dx * dx;
      vy += dy * dy;
    }
    result[i] = cov / Math.sqrt(vx * vy);
  }

  return result;
}

/**
 * Pearson correlation of two return series' drawdown series: whether the two are
 * under water at the same time and by proportionate amounts, which return
 * correlation (day-to-day moves) can miss.
 *
 * Only periods where both returns are present are kept, and the drawdowns are
 * computed on those periods, so both wealth paths skip the same days. Drawdown series
 * are persistent, so this is noisier than its value suggests; compare it with the
 * return correlation rather than test it as if the periods were independent.
 *
 * @param returnsA - Period returns.
 * @param returnsB - Period returns observed on the same periods.
 * @returns Correlation in [-1, 1]. NaN when either series never draws down, its
 *   drawdown series is constant (e.g. ruined from the first period), or fewer than
 *   two periods have both returns.
 * @throws BenchmarkMismatchError if the series differ in length.
 * @throws EmptySeriesError if no period has both returns.
 *
 * @example
 * ```ts
 * drawdownCorrelation(
 *   [0.01, -0.03, -0.02, 0.04, 0.01, -0.01],
 *   [0.02, -0.02, -0.03, 0.03, 0.02, -0.02]
 * ); // 0.9219
 * ```
 */
export function drawdownCorrelation(returnsA: number[], returnsB: number[]): number {
  const [a, b] = alignPair(returnsA, returnsB);
  const ddA = toDrawdownSeries(a);
  const ddB = toDrawdownSeries(b);
  const flat = (dd: number[]): boolean => dd.every((v) => v === dd[0]);
  if (ddA.length < 2 || flat(ddA) || flat(ddB)) return NaN;
  return Math.max(-1, Math.min(1, correlation(ddA, ddB)));
}

/**
 * Calculate Pearson correlation coefficient, or `null` when it is not
 * actually computable.
 *
 * `correlation()` reports a hard-coded `0.0` for degenerate input (n < 2, or
 * either series has zero variance) to match the Python NanuQuant contract —
 * but a `0.0` in that case is a fabricated value, not a measurement. This
 * variant surfaces that distinction explicitly instead of letting a
 * degenerate result masquerade as "no correlation" downstream.
 *
 * @param x - First array.
 * @param y - Second array.
 * @returns Pearson correlation coefficient (-1 to 1), or `null` if not computable.
 */
export function correlationOrNull(x: number[], y: number[]): number | null {
  const [validatedX, validatedY] = alignPair(x, y, { allowEmpty: true });

  if (validatedX.length < 2) {
    return null;
  }

  const stdX = std(validatedX, 1);
  const stdY = std(validatedY, 1);
  if (stdX === 0 || stdY === 0) {
    return null;
  }

  return correlation(validatedX, validatedY);
}

/**
 * EWMA pairwise correlation excess signal.
 *
 * Computes an EWMA correlation matrix over the trailing `window` days using
 * RiskMetrics-style decay (`lambda` 0.94), reduces it to a scalar `rho` by
 * averaging the off-diagonal entries, computes a trailing-1y median baseline
 * of `rho`, and normalizes to `[0, 1]`.
 *
 * Locked formula (per math review):
 *   value = clip(0, (rho − baseline) / max(1 − baseline, 0.01), 1)
 *
 * Returns `value: 0` when fewer than `baselineDays` of pairwise corr history
 * exist (cold-start = no signal).
 *
 * @param returnSeries  number[][] — `algos × days`; rows are per-algo daily returns.
 * @param options       window (default 60), lambda (default 0.94), baselineDays (default 252).
 * @returns             { value, rho, baseline }
 */
export function correlationExcess(
  returnSeries: number[][],
  options: { window?: number; lambda?: number; baselineDays?: number } = {},
): { value: number; rho: number; baseline: number } {
  const { window = 60, lambda = 0.94, baselineDays = 252 } = options;
  validateWindow(window);
  validateWindow(baselineDays, "baselineDays");
  if (!(lambda > 0 && lambda <= 1)) throw new RangeError("lambda must be in (0, 1]");
  const k = returnSeries.length;
  if (k < 2) return { value: 0, rho: 0, baseline: 0 };
  const days = returnSeries[0].length;
  for (const row of returnSeries) {
    if (row.length !== days) {
      throw new Error(
        "correlationExcess: all return series must have the same length",
      );
    }
  }

  // Rolling EWMA-rho history. For each end-day t (where t >= window-1), compute the
  // EWMA covariance/correlation matrix over [t-window+1 .. t] and reduce to mean
  // off-diagonal correlation.
  //
  // weights only depend on window + lambda (not on t), so hoist outside the loop.
  const ewmaWeights = new Array<number>(window);
  {
    let wSum = 0;
    for (let i = 0; i < window; i++) {
      // i=0 is oldest sample, i=window-1 is most recent.
      const w = Math.pow(lambda, window - 1 - i);
      ewmaWeights[i] = w;
      wSum += w;
    }
    for (let i = 0; i < window; i++) ewmaWeights[i] /= wSum;
  }

  const rhoHistory: number[] = [];
  for (let t = window - 1; t < days; t++) {
    rhoHistory.push(
      ewmaMeanCorrelation(returnSeries, t - window + 1, ewmaWeights),
    );
  }

  if (rhoHistory.length === 0) return { value: 0, rho: 0, baseline: 0 };
  const rho = rhoHistory[rhoHistory.length - 1];

  if (rhoHistory.length < baselineDays) {
    return { value: 0, rho, baseline: 0 };
  }
  // Trailing-1y median (use the last `baselineDays` of rhoHistory ending at the
  // current observation, inclusive).
  const slice = rhoHistory.slice(rhoHistory.length - baselineDays);
  const sorted = slice.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const baseline =
    sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];

  const denom = Math.max(1 - baseline, 0.01);
  const raw = (rho - baseline) / denom;
  const value = Math.max(0, Math.min(1, raw));
  return { value, rho, baseline };
}

/**
 * Mean pairwise EWMA correlation over the window starting at `start`.
 *
 * Each pair uses only the days where both assets have a return, with the EWMA
 * weights renormalized over those days, so a gap in one asset never drops or
 * zeroes the pair. Without gaps this is the plain EWMA correlation. Near-constant
 * windows (variance at floating-point noise) are skipped: they produce spurious
 * ±1 correlations that are not signal.
 */
function ewmaMeanCorrelation(
  returnSeries: number[][],
  start: number,
  weights: number[],
): number {
  const k = returnSeries.length;
  const window = weights.length;
  // Per-asset moments over the full window, for the (usual) assets with no gap.
  const complete = new Array<boolean>(k);
  const mean = new Array<number>(k).fill(NaN);
  const variance = new Array<number>(k).fill(NaN);
  for (let a = 0; a < k; a++) {
    const x = returnSeries[a];
    complete[a] = true;
    for (let i = 0; i < window; i++) {
      if (isMissing(x[start + i])) {
        complete[a] = false;
        break;
      }
    }
    if (!complete[a]) continue;
    let m = 0;
    for (let i = 0; i < window; i++) m += weights[i] * x[start + i];
    let v = 0;
    for (let i = 0; i < window; i++) {
      const d = x[start + i] - m;
      v += weights[i] * d * d;
    }
    mean[a] = m;
    variance[a] = v;
  }

  let off = 0;
  let pairs = 0;
  for (let a = 0; a < k; a++) {
    const xa = returnSeries[a];
    for (let b = a + 1; b < k; b++) {
      const xb = returnSeries[b];
      let ma: number;
      let mb: number;
      let va: number;
      let vb: number;
      let cab = 0;
      if (complete[a] && complete[b]) {
        ma = mean[a];
        mb = mean[b];
        va = variance[a];
        vb = variance[b];
        for (let i = 0; i < window; i++) {
          cab += weights[i] * (xa[start + i] - ma) * (xb[start + i] - mb);
        }
      } else {
        // Pairwise-complete: weights renormalized over the days both have.
        let total = 0;
        for (let i = 0; i < window; i++) {
          if (!isMissing(xa[start + i]) && !isMissing(xb[start + i])) {
            total += weights[i];
          }
        }
        if (total === 0) continue;
        ma = 0;
        mb = 0;
        for (let i = 0; i < window; i++) {
          if (isMissing(xa[start + i]) || isMissing(xb[start + i])) continue;
          ma += (weights[i] / total) * xa[start + i];
          mb += (weights[i] / total) * xb[start + i];
        }
        va = 0;
        vb = 0;
        for (let i = 0; i < window; i++) {
          if (isMissing(xa[start + i]) || isMissing(xb[start + i])) continue;
          const w = weights[i] / total;
          const da = xa[start + i] - ma;
          const db = xb[start + i] - mb;
          cab += w * da * db;
          va += w * da * da;
          vb += w * db * db;
        }
      }
      if (va > 1e-16 && vb > 1e-16) {
        off += cab / Math.sqrt(va * vb);
        pairs += 1;
      }
    }
  }
  return pairs > 0 ? off / pairs : 0;
}

/**
 * O(T) precomputed series variant of `correlationExcess`.
 *
 * Runs the EWMA rho computation once over the full `returnSeries` (all days),
 * then for each query day index `t` returns the signal value that would have
 * been produced by calling `correlationExcess(returnSeries[*][0..t-1], options)`.
 *
 * The returned array has length `days` (one entry per day). Entry at index `t`
 * represents the signal available at the open of day `t`, i.e. using history
 * through day `t-1`. Entries before `window + baselineDays - 1` days of history
 * exist are `{ value: 0, rho: 0, baseline: 0 }` (cold-start, identical to the
 * scalar function's cold-start behaviour).
 *
 * @param returnSeries  number[][] — `algos × days`; rows are per-algo daily returns.
 * @param options       window (default 60), lambda (default 0.94), baselineDays (default 252).
 * @returns             Array of length `days`; index `t` = signal at open of day `t`.
 */
export function correlationExcessSeries(
  returnSeries: number[][],
  options: { window?: number; lambda?: number; baselineDays?: number } = {},
): Array<{ value: number; rho: number; baseline: number }> {
  const { window = 60, lambda = 0.94, baselineDays = 252 } = options;
  validateWindow(window);
  validateWindow(baselineDays, "baselineDays");
  if (!(lambda > 0 && lambda <= 1)) throw new RangeError("lambda must be in (0, 1]");
  const k = returnSeries.length;
  const zero = { value: 0, rho: 0, baseline: 0 };
  if (k < 2) {
    const days = returnSeries.length > 0 ? returnSeries[0].length : 0;
    return new Array(days).fill(zero);
  }
  const days = returnSeries[0].length;
  for (const row of returnSeries) {
    if (row.length !== days) {
      throw new Error(
        "correlationExcessSeries: all return series must have the same length",
      );
    }
  }

  // Precompute normalized EWMA weights (identical to correlationExcess — same fix as M2).
  const ewmaWeights = new Array<number>(window);
  {
    let wSum = 0;
    for (let i = 0; i < window; i++) {
      const w = Math.pow(lambda, window - 1 - i);
      ewmaWeights[i] = w;
      wSum += w;
    }
    for (let i = 0; i < window; i++) ewmaWeights[i] /= wSum;
  }

  // Compute rhoHistory over the full series in a single pass. rhoHistory[j]
  // corresponds to end-day index (window - 1 + j) in the full series — identical
  // logic to correlationExcess's inner loop.
  const rhoHistory: number[] = [];
  for (let t = window - 1; t < days; t++) {
    rhoHistory.push(
      ewmaMeanCorrelation(returnSeries, t - window + 1, ewmaWeights),
    );
  }

  // Build the per-day result array. Day t uses history [0..t-1], so it uses
  // rhoHistory entries up to index (t - 1) - (window - 1) = t - window.
  const result: Array<{ value: number; rho: number; baseline: number }> =
    new Array(days).fill(zero);

  for (let t = 0; t < days; t++) {
    // rhoHistory index for the signal at day t: the last rho using history
    // through day t-1 is at rhoHistory index (t - 1) - (window - 1) = t - window.
    const rhoIdx = t - window;
    if (rhoIdx < 0) {
      // Not enough history for even one EWMA window.
      result[t] = zero;
      continue;
    }
    const rho = rhoHistory[rhoIdx];
    // rhoHistory has rhoIdx+1 entries available (indices 0..rhoIdx).
    if (rhoIdx + 1 < baselineDays) {
      // Cold-start: not enough rho history for baseline.
      result[t] = { value: 0, rho, baseline: 0 };
      continue;
    }
    // Trailing baselineDays median over rhoHistory[0..rhoIdx].
    const sliceEnd = rhoIdx + 1;
    const sliceStart = sliceEnd - baselineDays;
    const slice = rhoHistory.slice(sliceStart, sliceEnd);
    const sorted = slice.slice().sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    const baseline =
      sorted.length % 2 === 0
        ? (sorted[mid - 1] + sorted[mid]) / 2
        : sorted[mid];
    const denom = Math.max(1 - baseline, 0.01);
    const raw = (rho - baseline) / denom;
    const value = Math.max(0, Math.min(1, raw));
    result[t] = { value, rho, baseline };
  }

  return result;
}
