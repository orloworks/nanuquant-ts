/**
 * Simplified Rebalance Pipeline (3 steps).
 * Step 1: ALLOCATE — base weights from allocation method + covariance
 * Step 2: CONSTRAIN — floor/ceiling clamp + single renormalization
 * Step 3: DRIFT GATE — rebalance only if weights drifted beyond threshold
 */

import { equalWeight, inverseVolatility, riskParity, hrp } from "./allocation";
import { shrinkCovMatrix, ewmaCovMatrix, sampleCovMatrix } from "./covariance";
import { volatility } from "../core/risk";

export interface PipelineConfig {
  allocationMethod:
    | "equal_weight"
    | "inverse_volatility"
    | "risk_parity"
    | "hrp"
    | "custom";
  covarianceMethod: "sample" | "ledoit_wolf" | "ewma";
  ewmaHalfLife: number;
  minWeight: number;
  maxWeight: number;
  driftThreshold: number;
}

export interface PipelineResult {
  baseWeights: number[];
  finalWeights: number[];
  shouldRebalance: boolean;
  maxDrift: number;
  warnings: string[];
}

export interface PipelineData {
  /** returnSeries[i] = daily returns for strategy i (within lookback window). */
  returnSeries: number[][];
  /** Current portfolio weights (for drift gate). */
  currentWeights: number[];
  /** User-defined target weights for 'custom' allocation method. */
  targetWeights?: number[];
}

/** Renormalize weights to sum to 1. Falls back to equal weight if total is zero. Pushes diagnostics to the optional warnings array. */
export function renormalize(weights: number[], warnings?: string[]): number[] {
  const total = weights.reduce((a, b) => a + b, 0);
  if (total === 0) {
    if (warnings) {
      warnings.push(
        "All strategies penalized to zero — falling back to equal weight.",
      );
    }
    return equalWeight(weights.length);
  }
  return weights.map((w) => w / total);
}

export const DEFAULT_PIPELINE_CONFIG: PipelineConfig = {
  allocationMethod: "inverse_volatility",
  covarianceMethod: "ledoit_wolf",
  ewmaHalfLife: 63,
  minWeight: 0.02,
  maxWeight: 0.6,
  driftThreshold: 0.05,
};

/**
 * Run the simplified 3-step rebalancing pipeline.
 */
export function computeRebalanceWeights(
  config: PipelineConfig,
  data: PipelineData,
): PipelineResult {
  const n = data.returnSeries.length;
  const warnings: string[] = [];

  // Step 1: ALLOCATE — compute base weights
  let baseWeights: number[];
  switch (config.allocationMethod) {
    case "equal_weight":
      baseWeights = equalWeight(n);
      break;
    case "inverse_volatility": {
      const vols = data.returnSeries.map((s) =>
        volatility(s, { annualize: true }),
      );
      baseWeights = inverseVolatility(vols);
      break;
    }
    case "risk_parity": {
      const covResult = computeCovMatrix(data.returnSeries, config);
      baseWeights = riskParity(covResult, 100, 1e-8, warnings);
      break;
    }
    case "hrp": {
      const covResult = computeCovMatrix(data.returnSeries, config);
      baseWeights = hrp(data.returnSeries, covResult);
      break;
    }
    case "custom": {
      if (!data.targetWeights || data.targetWeights.length !== n) {
        throw new Error(
          `Custom allocation requires targetWeights of length ${n}, got ${data.targetWeights?.length ?? "undefined"}`,
        );
      }
      baseWeights = renormalize([...data.targetWeights], warnings);
      break;
    }
  }

  let weights = [...baseWeights];

  // Step 2: CONSTRAIN — iterative clamp+renormalize until all bounds satisfied.
  // A single pass can violate the floor after renormalization (e.g., 10 strategies,
  // minWeight=0.05, maxWeight=0.40 — capping pushes sum > 1, renorm pushes below floor).
  // Iterate up to 20 times; if infeasible (minWeight * n > 1), warn and accept best effort.
  const maxConstrainIter = 20;
  for (let iter = 0; iter < maxConstrainIter; iter++) {
    let violated = false;
    for (let i = 0; i < n; i++) {
      const clamped = Math.max(
        config.minWeight,
        Math.min(config.maxWeight, weights[i]),
      );
      if (clamped !== weights[i]) violated = true;
      weights[i] = clamped;
    }
    weights = renormalize(weights, warnings);
    if (!violated) break;
    if (iter === maxConstrainIter - 1) {
      warnings.push(
        `Weight constraints may not be fully satisfiable (min=${config.minWeight}, max=${config.maxWeight}, n=${n}). Using best-effort weights.`,
      );
    }
  }

  // Step 3: DRIFT GATE — skip rebalance if drift below threshold
  let maxDrift = 0;
  for (let i = 0; i < n; i++) {
    const drift = Math.abs(weights[i] - (data.currentWeights[i] ?? 0));
    maxDrift = Math.max(maxDrift, drift);
  }
  const shouldRebalance = maxDrift > config.driftThreshold;

  return {
    baseWeights,
    finalWeights: weights,
    shouldRebalance,
    maxDrift,
    warnings,
  };
}

/** Helper to compute covariance matrix with the chosen method + EWMA half-life. */
function computeCovMatrix(
  returnSeries: number[][],
  config: PipelineConfig,
): number[][] {
  // If covarianceMethod is explicitly ewma, or if ewmaHalfLife is set and method uses covariance
  if (config.covarianceMethod === "ewma") {
    return ewmaCovMatrix(returnSeries, config.ewmaHalfLife).matrix;
  }
  switch (config.covarianceMethod) {
    case "ledoit_wolf":
      return shrinkCovMatrix(returnSeries).matrix;
    default:
      return sampleCovMatrix(returnSeries);
  }
}
