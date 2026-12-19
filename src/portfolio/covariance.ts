/**
 * Covariance matrix estimation for portfolio optimization.
 * Includes sample covariance, Ledoit-Wolf shrinkage, and EWMA.
 *
 * Inputs are asset-major: returnSeries[i] holds asset i's T returns. A period where
 * any asset is NaN is dropped for every asset (never zero-filled).
 */

import { MetricsError } from '../exceptions';
import { mean } from '../core/utils';
import { matCreate, matGetDiag } from './matrix';

export interface CovarianceResult {
  matrix: number[][];
  correlationMatrix: number[][];
  volatilities: number[];
  shrinkageIntensity: number;
}

/** Keep only periods where every asset is present; needs at least 2 such periods. */
function completeCases(returnSeries: number[][]): number[][] {
  const T = returnSeries.length ? returnSeries[0].length : 0;
  if (returnSeries.some((s) => s.length !== T)) {
    throw new MetricsError('Every return series must have the same length');
  }
  const keep: number[] = [];
  for (let t = 0; t < T; t++) {
    if (returnSeries.every((s) => !Number.isNaN(s[t]))) keep.push(t);
  }
  const rows = returnSeries.length ? keep.length : 0;
  if (rows < 2) {
    throw new MetricsError(`Need at least 2 rows with every asset present, got ${rows} (of ${T})`);
  }
  return keep.length === T ? returnSeries : returnSeries.map((s) => keep.map((t) => s[t]));
}

/** Demeaned series and their cross-products divided by `divisor`. */
function demeanedCov(series: number[][], divisor: number): { x: number[][]; s: number[][] } {
  const n = series.length;
  const T = series[0].length;
  const x = series.map((r) => {
    const m = mean(r);
    return r.map((v) => v - m);
  });
  const s = matCreate(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let acc = 0;
      for (let t = 0; t < T; t++) acc += x[i][t] * x[j][t];
      s[i][j] = s[j][i] = acc / divisor;
    }
  }
  return { x, s };
}

/**
 * Sample covariance matrix (ddof = 1).
 * @param returnSeries - returnSeries[i] = array of T returns for asset i.
 * @throws MetricsError if fewer than two periods have every asset present.
 */
export function sampleCovMatrix(returnSeries: number[][]): number[][] {
  const series = completeCases(returnSeries);
  return demeanedCov(series, series[0].length - 1).s;
}

/** Correlations (zero-vol asset: 0 off-diagonal, 1 on it) and annualised vols. */
function result(cov: number[][], shrinkage: number, periodsPerYear: number): CovarianceResult {
  if (!Number.isFinite(periodsPerYear) || periodsPerYear <= 0) {
    throw new MetricsError("periodsPerYear must be finite and positive");
  }
  const n = cov.length;
  const vols = matGetDiag(cov).map((v) => Math.sqrt(Math.max(v, 0)));
  const corr = matCreate(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const outer = vols[i] * vols[j];
      corr[i][j] = outer === 0 ? (i === j ? 1 : 0) : cov[i][j] / outer;
    }
  }
  return {
    matrix: cov,
    correlationMatrix: corr,
    volatilities: vols.map((v) => v * Math.sqrt(periodsPerYear)),
    shrinkageIntensity: shrinkage,
  };
}

/**
 * Ledoit-Wolf shrinkage of the sample covariance toward a structured target.
 *
 * `Σ = δF + (1−δ)S`, `δ = clip((π − ρ) / (γT), 0, 1)` (Ledoit & Wolf 2003, 2004),
 * with the papers' 1/T moments throughout. For the constant-correlation target ρ
 * includes the θ terms of Ledoit & Wolf (2004, Appendix B). The returned matrix is
 * scaled by T/(T−1) by default, so its diagonal equals the ddof-1 variances; δ and the
 * correlations are unchanged by that scaling. When the target equals the sample up
 * to rounding (γ ≤ 1e-20·‖S‖²), δ = 1.
 *
 * @param returnSeries - returnSeries[i] = array of T returns for asset i.
 * @param target - 'diagonal' (sample variances) or 'constant_correlation'
 *   (sample variances, every correlation set to the average sample correlation).
 * @param periodsPerYear - Annualization of reported volatility. Default: 252.
 * @param ddof - 1 for sample scaling, 0 for the original 1/T estimate.
 * @throws MetricsError if fewer than two periods have every asset present, or the
 *   target is unknown.
 */
export function shrinkCovMatrix(
  returnSeries: number[][],
  target: 'diagonal' | 'constant_correlation' = 'diagonal',
  periodsPerYear = 252,
  ddof: 0 | 1 = 1
): CovarianceResult {
  if (ddof !== 0 && ddof !== 1) throw new MetricsError("ddof must be 0 or 1");
  if (target !== 'diagonal' && target !== 'constant_correlation') {
    throw new MetricsError(`target must be 'diagonal' or 'constant_correlation', got '${String(target)}'`);
  }
  const series = completeCases(returnSeries);
  const n = series.length;
  const T = series[0].length;
  const { x, s } = demeanedCov(series, T); // the paper's 1/T moments
  const variance = matGetDiag(s);
  const vols = variance.map((v) => Math.sqrt(Math.max(v, 0)));

  // pi_ij = mean_t (x_ti x_tj)^2 - s_ij^2 = mean_t (x_ti x_tj - s_ij)^2
  let pi = 0;
  let rho = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let acc = 0;
      for (let t = 0; t < T; t++) acc += x[i][t] * x[i][t] * x[j][t] * x[j][t];
      const pij = acc / T - s[i][j] * s[i][j];
      pi += pij;
      if (i === j) rho += pij;
    }
  }

  const f = matCreate(n, n);
  if (target === 'diagonal') {
    for (let i = 0; i < n; i++) f[i][i] = variance[i];
  } else {
    let rhoSum = 0;
    let count = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (vols[i] > 0 && vols[j] > 0) {
          rhoSum += s[i][j] / (vols[i] * vols[j]);
          count++;
        }
      }
    }
    const rbar = count > 0 ? rhoSum / count : 0;
    // theta_ii,ij = mean_t x_ti^3 x_tj - s_ii s_ij, weighted by sqrt(s_jj / s_ii);
    // summed over ordered pairs, the paper's two symmetric halves are one term each.
    let thetaSum = 0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        f[i][j] = i === j ? variance[i] : rbar * vols[i] * vols[j];
        if (i === j || !(vols[i] > 0)) continue;
        let acc = 0;
        for (let t = 0; t < T; t++) acc += x[i][t] * x[i][t] * x[i][t] * x[j][t];
        thetaSum += (vols[j] / vols[i]) * (acc / T - variance[i] * s[i][j]);
      }
    }
    rho += rbar * thetaSum;
  }

  let gamma = 0;
  let sNorm = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      gamma += (f[i][j] - s[i][j]) ** 2;
      sNorm += s[i][j] * s[i][j];
    }
  }
  const degenerate = gamma <= 1e-20 * sNorm; // target is S up to rounding
  const delta = degenerate ? 1 : Math.min(1, Math.max(0, (pi - rho) / (gamma * T)));
  const scale = T / (T - ddof);
  const shrunk = f.map((row, i) => row.map((fij, j) => (delta * fij + (1 - delta) * s[i][j]) * scale));
  return result(shrunk, delta, periodsPerYear);
}

/**
 * EWMA covariance matrix with exponential decay.
 * Uses zero-mean convention (RiskMetrics): daily returns are assumed zero-mean
 * because the mean is noise on daily data and using a global mean contaminates
 * the exponential weighting (mean estimated equally over all days, but EWMA
 * weights recent days more heavily).
 * @param halfLife - Half-life in periods for exponential weighting (> 0).
 * @throws MetricsError if halfLife is not positive or fewer than two periods have
 *   every asset present.
 */
export function ewmaCovMatrix(
  returnSeries: number[][],
  halfLife: number = 63,
  periodsPerYear = 252
): CovarianceResult {
  if (!(halfLife > 0)) throw new MetricsError(`halfLife must be positive, got ${halfLife}`);
  const series = completeCases(returnSeries);
  const n = series.length;
  const T = series[0].length;
  const lambda = Math.exp(-Math.LN2 / halfLife);

  const cov = matCreate(n, n);
  let weightSum = 0;

  // Most recent observation has highest weight; zero-mean (RiskMetrics convention)
  for (let t = T - 1; t >= 0; t--) {
    const w = Math.pow(lambda, T - 1 - t);
    weightSum += w;
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        const v = w * series[i][t] * series[j][t];
        cov[i][j] += v;
        if (i !== j) cov[j][i] += v;
      }
    }
  }

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      cov[i][j] /= weightSum;
    }
  }

  return result(cov, 0, periodsPerYear);
}
