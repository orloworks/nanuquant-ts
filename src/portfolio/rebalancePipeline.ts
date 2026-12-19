/**
 * Simplified Rebalance Pipeline (3 steps).
 * Step 1: ALLOCATE — base weights from allocation method + covariance
 * Step 2: CONSTRAIN — floor/ceiling clamp + single renormalization
 * Step 3: DRIFT GATE — rebalance only if weights drifted beyond threshold
 */

import {
  equalWeight,
  inverseVolatility,
  riskParity,
  hrp,
  cashSleeveMask,
} from "./allocation";
import { shrinkCovMatrix, ewmaCovMatrix, sampleCovMatrix } from "./covariance";
import { winRateRecencyWeights } from "./winRateRecency";
import { sharpeTiltWeights } from "./sharpeTilt";
import { sortinoTiltWeights } from "./sortinoTilt";
import { calmarTiltWeights } from "./calmarTilt";
import type { TiltMode } from "./tiltAllocate";
import { volatility } from "../core/risk";

type BaseAllocationMethod = "equal_weight" | "inverse_volatility" | "risk_parity" | "hrp" | "custom";

export interface PipelineConfig {
  /** Ledoit-Wolf scaling. Defaults to sample (1). Use 0 for population scaling. */
  covarianceDdof?: 0 | 1;
  /** Opt in to inverse-variance HRP with cash filtering. Tilts always use it. */
  cashVolThreshold?: number;
  allocationMethod:
    | BaseAllocationMethod
    | "win_rate_recency"
    | "sharpe_tilt"
    | "sortino_tilt"
    | "calmar_tilt";
  covarianceMethod: "sample" | "ledoit_wolf" | "ewma";
  ewmaHalfLife: number;
  minWeight: number;
  maxWeight: number;
  driftThreshold: number;
  /** Win-rate recency: EWMA half-life for the win-rate signal. Default 63. */
  winRateHalfLife?: number;
  /** Win-rate recency: blend strength in [0, 1]. Default 0.5. */
  winRateTiltStrength?: number;
  /** Win-rate recency: softmax temperature. Default 1.0. */
  winRateTemperature?: number;
  /** Generic tilt parameters — apply to sharpe_tilt, sortino_tilt, calmar_tilt. Default 0.5. */
  tiltStrength?: number;
  /** Generic tilt parameters — softmax temperature. Default 1.0. */
  tiltTemperature?: number;
  /** Tilt scoring mode. "live" = current metric only; "delta" = current − backtest; "ratio" = current / backtest. Default "live". */
  tiltMode?: TiltMode;
  /**
   * Lookback days for tilt-method scoring (sharpe / sortino / calmar). When set,
   * the per-strategy score is computed on the trailing `tiltLookbackDays` of each
   * series. The HRP baseline (and any covariance) still uses the full lookback
   * window. Unset = use the full `returnSeries`.
   */
  tiltLookbackDays?: number;
  /** Periods per year for tilt-method scoring (sharpe/sortino/calmar). Default 252. */
  periodsPerYear?: number;
  /** Min live-history days for tilt methods before falling back to absolute scoring. Default 60. */
  minLiveHistory?: number;
}

export interface PipelineResult {
  baseWeights: number[];
  finalWeights: number[];
  shouldRebalance: boolean;
  maxDrift: number;
  warnings: string[];
  /** Tilt methods only: per-strategy true if min-history fallback (live-only scoring) was applied. */
  usedAbsoluteFallback?: boolean[];
  /** Tilt methods only: per-strategy true if excluded due to non-positive backtest score (ratio mode only). */
  excludedByBacktestSign?: boolean[];
}

export interface PipelineData {
  /** returnSeries[i] = daily returns for strategy i (within lookback window). */
  returnSeries: number[][];
  /** Current portfolio weights (for drift gate). */
  currentWeights: number[];
  /** User-defined target weights for 'custom' allocation method. */
  targetWeights?: number[];
  /** Optional per-strategy backtest return series — required for tilt methods in delta/ratio modes. */
  backtestReturns?: number[][];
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

// Spreading the defaults into a v3 config must not introduce a tilt method.
export const DEFAULT_PIPELINE_CONFIG: PipelineConfig & { allocationMethod: BaseAllocationMethod } = {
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
  let usedAbsoluteFallback: boolean[] | undefined;
  let excludedByBacktestSign: boolean[] | undefined;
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
      baseWeights = hrp(
        data.returnSeries,
        computeCovMatrix(data.returnSeries, config),
        config.periodsPerYear,
        config.cashVolThreshold,
      );
      break;
    }
    case "win_rate_recency": {
      // Compute HRP as the baseline so the tilt is a deviation from a
      // diversified anchor rather than from equal weights.
      const { baseline, cashSleeves } = hrpBaseline(data, config);
      baseWeights = winRateRecencyWeights(data.returnSeries, {
        baseline,
        cashSleeves,
        halfLife: config.winRateHalfLife ?? 63,
        tiltStrength: config.winRateTiltStrength ?? config.tiltStrength ?? 0.5,
        temperature: config.winRateTemperature ?? config.tiltTemperature ?? 1.0,
      });
      break;
    }
    case "sortino_tilt":
    case "calmar_tilt":
    case "sharpe_tilt": {
      const tilt = {
        sharpe_tilt: sharpeTiltWeights,
        sortino_tilt: sortinoTiltWeights,
        calmar_tilt: calmarTiltWeights,
      }[config.allocationMethod];
      const { baseline, cashSleeves } = hrpBaseline(data, config);
      const liveScoring = sliceTiltWindow(data.returnSeries, config);
      const baseScoring = data.backtestReturns
        ? sliceTiltWindow(data.backtestReturns, config)
        : undefined;
      const result = tilt(liveScoring, {
        baseline,
        tiltStrength: config.tiltStrength ?? 0.5,
        temperature: config.tiltTemperature ?? 1.0,
        mode: config.tiltMode ?? "live",
        backtestReturns: baseScoring,
        periodsPerYear: config.periodsPerYear,
        minLiveHistory: config.minLiveHistory,
        cashSleeves,
      });
      baseWeights = result.weights;
      usedAbsoluteFallback = result.usedAbsoluteFallback;
      excludedByBacktestSign = result.excludedByBacktestSign;
      if (result.degeneracy === "all_penalized") {
        warnings.push(
          `${config.allocationMethod}: all strategies penalized. Using a uniform tilt over eligible strategies.`,
        );
      }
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
    ...(usedAbsoluteFallback && {
      usedAbsoluteFallback,
      excludedByBacktestSign,
    }),
  };
}

/**
 * Slice each strategy's return series to the trailing `tiltLookbackDays` window
 * for tilt scoring. The HRP baseline still uses the full `returnSeries`, so
 * `tiltLookbackDays` shortens *only* the window the per-strategy score (Sharpe /
 * Sortino / Calmar) is computed over. If `tiltLookbackDays` is unset or longer
 * than the available data, the original series is returned unchanged.
 */
function sliceTiltWindow(
  series: number[][],
  config: PipelineConfig,
): number[][] {
  const w = config.tiltLookbackDays;
  if (!w || w <= 0) return series;
  return series.map((s) => (s.length > w ? s.slice(s.length - w) : s));
}

/**
 * HRP weights plus which sleeves it treated as cash, annualized at the pipeline's
 * own periodsPerYear (so weekly or monthly returns get the right cash cutoff).
 */
function hrpBaseline(
  data: PipelineData,
  config: PipelineConfig,
): { baseline: number[]; cashSleeves: boolean[] } {
  const cov = computeCovMatrix(data.returnSeries, config);
  const ppy = config.periodsPerYear ?? 252;
  return {
    baseline: hrp(data.returnSeries, cov, ppy, config.cashVolThreshold),
    cashSleeves: cashSleeveMask(cov, ppy, config.cashVolThreshold),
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
      return shrinkCovMatrix(
        returnSeries,
        "diagonal",
        config.periodsPerYear,
        config.covarianceDdof,
      ).matrix;
    default:
      return sampleCovMatrix(returnSeries);
  }
}
