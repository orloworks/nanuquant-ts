/**
 * Portfolio allocation methods.
 * All return weight arrays summing to 1.0.
 */

import { MetricsError } from '../exceptions';
import { sampleCovMatrix } from './covariance';
import { matCreate } from './matrix';
import { completeCases } from '../core/validation';
import { mean } from '../core/utils';
import { correlation } from '../core/correlation';

/** Equal weight: w_i = 1/N (empty for N = 0). Throws MetricsError for N < 0. */
export function equalWeight(n: number): number[] {
  if (n < 0) throw new MetricsError(`n must be >= 0, got ${n}`);
  return new Array<number>(n).fill(1 / n);
}

/** Inverse volatility: w_i = (1/σ_i) / Σ(1/σ_j) */
export function inverseVolatility(volatilities: number[]): number[] {
  const invVols = volatilities.map(v => (v > 0 ? 1 / v : 0));
  const total = invVols.reduce((a, b) => a + b, 0);
  if (total === 0) return equalWeight(volatilities.length);
  return invVols.map(iv => iv / total);
}

/**
 * Risk parity: equal risk contribution via iterative fixed-point solve.
 * Each asset contributes equally to total portfolio variance.
 */
export function riskParity(covMatrix: number[][], maxIter = 100, tol = 1e-8, warnings?: string[]): number[] {
  const n = covMatrix.length;
  let w = new Array(n).fill(1 / n);

  for (let iter = 0; iter < maxIter; iter++) {
    // Marginal risk contribution: (Σ × w)
    const sigmaW: number[] = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        sigmaW[i] += covMatrix[i][j] * w[j];
      }
    }

    // Portfolio variance
    let portVar = 0;
    for (let i = 0; i < n; i++) portVar += w[i] * sigmaW[i];
    const portVol = Math.sqrt(Math.max(portVar, 0));
    if (portVol === 0) return equalWeight(n);

    // Risk contribution: RC_i = w_i × (Σw)_i / σ_p
    const rc = w.map((wi, i) => wi * sigmaW[i] / portVol);

    // Target: equal risk contribution = portVol / n
    const targetRC = portVol / n;

    // Update: w_new_i = w_i × (targetRC / RC_i)
    const wNew = w.map((wi, i) => {
      const rci = rc[i];
      return rci > 0 ? wi * (targetRC / rci) : wi;
    });

    // Renormalize
    const total = wNew.reduce((a, b) => a + b, 0);
    const wNorm = wNew.map(v => v / total);

    // Check convergence
    let maxDiff = 0;
    for (let i = 0; i < n; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(wNorm[i] - w[i]));
    }

    w = wNorm;
    if (maxDiff < tol) return w;
  }

  if (warnings) {
    warnings.push(`Risk parity did not converge in ${maxIter} iterations.`);
  }
  return w;
}

/**
 * Hierarchical Risk Parity (HRP).
 * Ward linkage → quasi-diagonalization → recursive bisection.
 * Pure TS implementation, no external deps.
 */
export function hrp(
  returnSeries: number[][],
  precomputedCov?: number[][],
  periodsPerYear?: number,
  cashVolThreshold?: number,
): number[] {
  // Existing v3 calls retain inverse-volatility weighting within clusters.
  if (periodsPerYear !== undefined || cashVolThreshold !== undefined) {
    return cashAwareHrp(returnSeries, precomputedCov, periodsPerYear, cashVolThreshold);
  }
  const n = returnSeries.length;
  if (n <= 1) return [1];
  if (n === 2) return inverseVolatility(
    returnSeries.map(s => {
      const m = mean(s);
      const v = s.reduce((acc, r) => acc + (r - m) ** 2, 0) / (s.length - 1);
      return Math.sqrt(v * 252);
    })
  );

  return hrpCore(returnSeries, precomputedCov ?? sampleCovMatrix(returnSeries), false);
}

/** Default annualized volatility below which HRP treats a sleeve as cash. */
export const HRP_CASH_VOL_THRESHOLD = 0.01;

/**
 * Hierarchical Risk Parity (HRP), López de Prado (2016).
 * Ward linkage → quasi-diagonalization → recursive bisection, with each cluster's
 * variance taken at its inverse-variance weights (`getClusterVar`/`getIVP`).
 * López de Prado uses single linkage; Ward is a common variant.
 *
 * Sleeves whose annualized volatility is below `cashVolThreshold` are treated as
 * cash: they are left out of the risk budget with weight 0 (the rebalance
 * pipeline's `minWeight` floor then gives them their minimum). Inverse-variance
 * weighting would otherwise hand a flat or near-flat sleeve almost the whole
 * allocation, and capping it at `maxWeight` would spread the rest evenly, losing
 * the risk structure among the real strategies. If every sleeve is cash-like, the
 * weights are equal.
 *
 * @param series - One return series per sleeve.
 * @param precomputedCov - Per-period covariance to use instead of the sample one.
 * @param periodsPerYear - Annualization for the cash test. Default: 252.
 * @param cashVolThreshold - Annualized volatility below which a sleeve is cash.
 *   Default: `HRP_CASH_VOL_THRESHOLD` (1%). Pass 0 to include every sleeve.
 */
export function cashAwareHrp(
  series: number[][],
  precomputedCov?: number[][],
  periodsPerYear: number = 252,
  cashVolThreshold: number = HRP_CASH_VOL_THRESHOLD,
): number[] {
  // Correlation and covariance must come from one common set of periods.
  const complete = completeCases(series);
  const n = complete.length;
  if (n <= 1) return [1];

  const cov = precomputedCov ?? sampleCovMatrix(complete);
  const cash = cashSleeveMask(cov, periodsPerYear, cashVolThreshold);
  const risky: number[] = [];
  for (let i = 0; i < n; i++) if (!cash[i]) risky.push(i);
  if (risky.length === 0) return new Array<number>(n).fill(1 / n);

  const out = new Array<number>(n).fill(0);
  if (risky.length === 1) {
    out[risky[0]] = 1;
    return out;
  }
  const sub = hrpCore(
    risky.map((i) => complete[i]),
    risky.map((i) => risky.map((j) => cov[i][j])),
  );
  risky.forEach((i, k) => {
    out[i] = sub[k];
  });
  return out;
}

/**
 * Which sleeves count as cash: annualized volatility (from the per-period
 * covariance diagonal) below `threshold`. Shared by HRP and the tilts built on
 * it, so a sleeve kept out of the risk budget is kept out of the tilt too.
 *
 * @param cov - Per-period covariance matrix.
 * @param periodsPerYear - Periods per year of the returns behind `cov`.
 * @param threshold - Annualized volatility cutoff. Default: `HRP_CASH_VOL_THRESHOLD`.
 */
export function cashSleeveMask(
  cov: number[][],
  periodsPerYear: number,
  threshold: number = HRP_CASH_VOL_THRESHOLD,
): boolean[] {
  return cov.map(
    (row, i) => Math.sqrt(Math.max(row[i], 0) * periodsPerYear) < threshold,
  );
}

/** HRP over sleeves that all carry risk. */
function hrpCore(returnSeries: number[][], covMatrix: number[][], inverseVariance = true): number[] {
  const n = returnSeries.length;

  // Step 1: Compute correlation matrix and distance matrix
  const corrMatrix = matCreate(n, n);
  for (let i = 0; i < n; i++) {
    corrMatrix[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const rho = correlation(returnSeries[i], returnSeries[j]);
      corrMatrix[i][j] = rho;
      corrMatrix[j][i] = rho;
    }
  }

  // Distance: d(i,j) = sqrt(0.5 * (1 - rho))
  const dist = matCreate(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = Math.sqrt(0.5 * (1 - corrMatrix[i][j]));
      dist[i][j] = d;
      dist[j][i] = d;
    }
  }

  // Step 2: Ward linkage (agglomerative clustering)
  const order = wardLinkageOrder(dist, n);

  // Step 3: Recursive bisection on quasi-diag order
  const weights = new Array(n).fill(1);
  recursiveBisection(weights, covMatrix, order, 0, order.length, inverseVariance);

  // Renormalize
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map((w) => w / total);
}

/**
 * Ward linkage: returns quasi-diagonalized ordering of assets.
 * Uses condensed distance matrix, merges closest clusters.
 */
function wardLinkageOrder(dist: number[][], n: number): number[] {
  // Track which cluster each item belongs to
  const clusters: number[][] = Array.from({ length: n }, (_, i) => [i]);
  const active = new Set(Array.from({ length: n }, (_, i) => i));

  // Condensed distances between clusters
  const clusterDist = matCreate(n * 2, n * 2, Infinity);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      clusterDist[i][j] = dist[i][j];
      clusterDist[j][i] = dist[i][j];
    }
  }

  let nextCluster = n;

  for (let step = 0; step < n - 1; step++) {
    // Find closest pair (skip NaN distances from degenerate Ward updates)
    let minDist = Infinity;
    let ci = -1, cj = -1;
    const activeArr = [...active];
    for (let ai = 0; ai < activeArr.length; ai++) {
      for (let aj = ai + 1; aj < activeArr.length; aj++) {
        const d = clusterDist[activeArr[ai]][activeArr[aj]];
        if (Number.isFinite(d) && d < minDist) {
          minDist = d;
          ci = activeArr[ai];
          cj = activeArr[aj];
        }
      }
    }

    // If no finite distance found, merge first two active clusters
    if (ci === -1 || cj === -1) {
      ci = activeArr[0];
      cj = activeArr[1];
    }

    // Merge ci and cj into new cluster
    const newCluster = [...clusters[ci], ...clusters[cj]];
    clusters[nextCluster] = newCluster;

    // Ward distance update
    const ni = clusters[ci].length;
    const nj = clusters[cj].length;
    for (const k of active) {
      if (k === ci || k === cj) continue;
      const nk = clusters[k].length;
      const total = ni + nj + nk;
      const wardArg =
        ((ni + nk) * clusterDist[ci][k] ** 2 +
         (nj + nk) * clusterDist[cj][k] ** 2 -
         nk * clusterDist[ci][cj] ** 2) / total;
      // Clamp to 0 — numerical precision can produce small negatives
      const dNew = Math.sqrt(Math.max(0, wardArg));
      clusterDist[nextCluster][k] = dNew;
      clusterDist[k][nextCluster] = dNew;
    }

    active.delete(ci);
    active.delete(cj);
    active.add(nextCluster);
    nextCluster++;
  }

  // The last cluster contains all items in quasi-diag order
  return clusters[nextCluster - 1];
}

/**
 * Recursive bisection: split ordered assets and allocate by inverse variance.
 */
function recursiveBisection(
  weights: number[],
  covMatrix: number[][],
  order: number[],
  start: number,
  end: number,
  inverseVariance: boolean
): void {
  if (end - start <= 1) return;

  const mid = Math.floor((start + end) / 2);
  const left = order.slice(start, mid);
  const right = order.slice(mid, end);

  const variance = inverseVariance ? inverseVarianceCluster : clusterVariance;
  const leftVar = variance(covMatrix, left);
  const rightVar = variance(covMatrix, right);

  // Allocation factor: proportional to inverse variance
  const totalInvVar = (leftVar > 0 ? 1 / leftVar : 0) + (rightVar > 0 ? 1 / rightVar : 0);
  const leftAlloc = inverseVariance
    ? (leftVar + rightVar > 0 ? 1 - leftVar / (leftVar + rightVar) : 0.5)
    : totalInvVar > 0 ? (leftVar > 0 ? (1 / leftVar) / totalInvVar : 0) : 0.5;
  const rightAlloc = 1 - leftAlloc;

  for (const i of left) weights[i] *= leftAlloc;
  for (const i of right) weights[i] *= rightAlloc;

  recursiveBisection(weights, covMatrix, order, start, mid, inverseVariance);
  recursiveBisection(weights, covMatrix, order, mid, end, inverseVariance);
}

/** Compute cluster variance using inverse-vol weights within cluster. */
function clusterVariance(covMatrix: number[][], indices: number[]): number {
  const n = indices.length;
  if (n === 0) return 0;
  if (n === 1) return covMatrix[indices[0]][indices[0]];

  // Inverse-vol weights within this cluster
  const vols = indices.map(i => Math.sqrt(Math.max(covMatrix[i][i], 0)));
  const invVols = vols.map(v => (v > 0 ? 1 / v : 0));
  const total = invVols.reduce((a, b) => a + b, 0);
  const w = total > 0 ? invVols.map(iv => iv / total) : new Array(n).fill(1 / n);

  // Portfolio variance = w' Σ_cluster w
  let portVar = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      portVar += w[i] * w[j] * covMatrix[indices[i]][indices[j]];
    }
  }
  return portVar;
}

/**
 * Variance of a cluster held at inverse-variance weights (López de Prado's
 * `getClusterVar`). A cluster containing a zero-variance asset can be held
 * riskless, so its variance is 0.
 */
function inverseVarianceCluster(covMatrix: number[][], indices: number[]): number {
  const n = indices.length;
  if (n === 0) return 0;
  if (n === 1) return Math.max(covMatrix[indices[0]][indices[0]], 0);

  const variances = indices.map((i) => Math.max(covMatrix[i][i], 0));
  if (variances.some((v) => v === 0)) return 0;
  const inv = variances.map((v) => 1 / v);
  const total = inv.reduce((a, b) => a + b, 0);
  const w = inv.map((x) => x / total);

  // Portfolio variance = w' Σ_cluster w
  let portVar = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      portVar += w[i] * w[j] * covMatrix[indices[i]][indices[j]];
    }
  }
  return portVar;
}
