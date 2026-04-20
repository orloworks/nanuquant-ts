/**
 * Covariance matrix estimation for portfolio optimization.
 * Includes sample covariance, Ledoit-Wolf shrinkage, and EWMA.
 */

import { mean } from '../core/utils';
import { matCreate, matAdd, matScale, matDiag, matGetDiag } from './matrix';

export interface CovarianceResult {
  matrix: number[][];
  correlationMatrix: number[][];
  volatilities: number[];
  shrinkageIntensity: number;
}

/**
 * Sample covariance matrix from multiple return series.
 * @param returnSeries - returnSeries[i] = array of T returns for asset i.
 */
export function sampleCovMatrix(returnSeries: number[][]): number[][] {
  const n = returnSeries.length;
  const T = returnSeries[0].length;
  const means = returnSeries.map(s => mean(s));
  const cov = matCreate(n, n);

  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      for (let t = 0; t < T; t++) {
        s += (returnSeries[i][t] - means[i]) * (returnSeries[j][t] - means[j]);
      }
      const v = s / (T - 1);
      cov[i][j] = v;
      cov[j][i] = v;
    }
  }
  return cov;
}

/**
 * Convert covariance matrix to correlation matrix + volatilities.
 */
function covToCorr(cov: number[][]): { correlationMatrix: number[][]; volatilities: number[] } {
  const n = cov.length;
  const vols = matGetDiag(cov).map(v => Math.sqrt(Math.max(v, 0)));
  const corr = matCreate(n, n);

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (vols[i] === 0 || vols[j] === 0) {
        corr[i][j] = i === j ? 1 : 0;
      } else {
        corr[i][j] = cov[i][j] / (vols[i] * vols[j]);
      }
    }
  }
  return { correlationMatrix: corr, volatilities: vols };
}

/**
 * Ledoit-Wolf shrinkage toward diagonal target.
 * Implements Ledoit & Wolf (2004) optimal shrinkage intensity.
 */
export function shrinkCovMatrix(
  returnSeries: number[][],
  target: 'diagonal' | 'constant_correlation' = 'diagonal'
): CovarianceResult {
  const n = returnSeries.length;
  const T = returnSeries[0].length;
  const S = sampleCovMatrix(returnSeries);
  const means = returnSeries.map(s => mean(s));

  // Demeaned returns: X[i][t] = r_it - mean_i
  const X = returnSeries.map((s, i) => s.map(r => r - means[i]));

  // Build shrinkage target F
  let F: number[][];
  if (target === 'diagonal') {
    F = matDiag(matGetDiag(S));
  } else {
    // Constant correlation: average off-diagonal correlation
    const vols = matGetDiag(S).map(v => Math.sqrt(Math.max(v, 0)));
    let rhoSum = 0;
    let rhoCount = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (vols[i] > 0 && vols[j] > 0) {
          rhoSum += S[i][j] / (vols[i] * vols[j]);
          rhoCount++;
        }
      }
    }
    const avgRho = rhoCount > 0 ? rhoSum / rhoCount : 0;
    F = matCreate(n, n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) {
          F[i][j] = S[i][i];
        } else {
          F[i][j] = avgRho * vols[i] * vols[j];
        }
      }
    }
  }

  // Compute optimal shrinkage intensity δ
  // π̂: sum of asymptotic variances of √T × s_ij
  let piHat = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let t = 0; t < T; t++) {
        s += (X[i][t] * X[j][t] - S[i][j]) ** 2;
      }
      piHat += s / T;
    }
  }

  // ρ̂: sum of asymptotic covariances of target with sample
  let rhoHat = 0;
  if (target === 'diagonal') {
    // Only diagonal terms contribute
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let t = 0; t < T; t++) {
        s += (X[i][t] * X[i][t] - S[i][i]) ** 2;
      }
      rhoHat += s / T;
    }
  } else {
    // For constant correlation target, more complex — use diagonal approximation
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let t = 0; t < T; t++) {
        s += (X[i][t] * X[i][t] - S[i][i]) ** 2;
      }
      rhoHat += s / T;
    }
  }

  // γ̂: squared Frobenius distance between sample and target
  let gammaHat = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      gammaHat += (F[i][j] - S[i][j]) ** 2;
    }
  }

  // Optimal δ = min(1, max(0, (π̂ - ρ̂) / (γ̂ × T)))
  const delta = gammaHat === 0
    ? 1
    : Math.min(1, Math.max(0, (piHat - rhoHat) / (gammaHat * T)));

  // Σ_shrunk = δ × F + (1-δ) × S
  const shrunk = matAdd(matScale(F, delta), matScale(S, 1 - delta));
  const { correlationMatrix, volatilities } = covToCorr(shrunk);

  // Annualize volatilities (252 trading days)
  const annualizedVols = volatilities.map(v => v * Math.sqrt(252));

  return {
    matrix: shrunk,
    correlationMatrix,
    volatilities: annualizedVols,
    shrinkageIntensity: delta,
  };
}

/**
 * EWMA covariance matrix with exponential decay.
 * Uses zero-mean convention (RiskMetrics): daily returns are assumed zero-mean
 * because the mean is noise on daily data and using a global mean contaminates
 * the exponential weighting (mean estimated equally over all days, but EWMA
 * weights recent days more heavily).
 * @param halfLife - Half-life in periods for exponential weighting.
 */
export function ewmaCovMatrix(
  returnSeries: number[][],
  halfLife: number = 63
): CovarianceResult {
  const n = returnSeries.length;
  const T = returnSeries[0].length;
  const lambda = Math.exp(-Math.LN2 / halfLife);

  const cov = matCreate(n, n);
  let weightSum = 0;

  // Most recent observation has highest weight; zero-mean (RiskMetrics convention)
  for (let t = T - 1; t >= 0; t--) {
    const w = Math.pow(lambda, T - 1 - t);
    weightSum += w;
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        const v = w * returnSeries[i][t] * returnSeries[j][t];
        cov[i][j] += v;
        if (i !== j) cov[j][i] += v;
      }
    }
  }

  // Normalize
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      cov[i][j] /= weightSum;
    }
  }

  const { correlationMatrix, volatilities } = covToCorr(cov);
  const annualizedVols = volatilities.map(v => v * Math.sqrt(252));

  return {
    matrix: cov,
    correlationMatrix,
    volatilities: annualizedVols,
    shrinkageIntensity: 0,
  };
}
