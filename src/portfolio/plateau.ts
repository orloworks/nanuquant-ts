/**
 * Plateau Detection — Parameter grid sweep + robustness scoring.
 * Sweeps the pipeline config space and finds stable regions.
 */

import { runRebalanceBacktest, RebalanceBacktestConfig } from "./backtest";
import { PipelineConfig } from "./rebalancePipeline";
import { mean, std } from "../core/utils";

export interface PlateauSweepConfig {
  methods: PipelineConfig["allocationMethod"][];
  lookbacks: number[];
  frequencies: RebalanceBacktestConfig["rebalanceFrequency"][];
  maxWeights: number[];
  driftThresholds: number[];
  ewmaHalfLifes: number[];
  transactionCosts?: number[];
  maxGridPoints?: number;
  // Fixed pipeline params
  covarianceMethod?: PipelineConfig["covarianceMethod"];
  minWeight?: number;
  initialCapital?: number;
}

export interface GridPoint {
  params: Record<string, string | number | boolean>;
  sharpe: number;
  maxDD: number;
  calmar: number;
  totalReturn: number;
}

export interface PlateauAnalysis {
  grid: GridPoint[];
  bestPoint: GridPoint;
  robustnessScore: number;
  plateauWidth: number;
  smoothness: number;
  worstCaseRatio: number;
  baselineBeatRate: number;
  sensitivityByDimension: Record<string, number>;
}

/** Methods that use the full covariance matrix and benefit from EWMA. */
const COV_AWARE_METHODS = new Set(["risk_parity", "hrp"]);

/** Methods that ignore return data for weight computation (lookback has no effect). */
const LOOKBACK_INDEPENDENT_METHODS = new Set(["equal_weight", "custom"]);

/** Generate all grid configurations. */
export function generateGrid(
  sweep: PlateauSweepConfig,
): RebalanceBacktestConfig[] {
  const maxPoints = sweep.maxGridPoints ?? 2000;
  const txCosts = sweep.transactionCosts ?? [5];
  const covMethod = sweep.covarianceMethod ?? "ledoit_wolf";
  const minW = sweep.minWeight ?? 0.02;
  const initCap = sweep.initialCapital ?? 100000;

  const configs: RebalanceBacktestConfig[] = [];

  for (const method of sweep.methods) {
    // EWMA only matters for covariance-aware methods
    const halfLifes = COV_AWARE_METHODS.has(method)
      ? sweep.ewmaHalfLifes
      : [63];
    // Lookback has no effect on methods that don't use return data for allocation
    const lookbacks = LOOKBACK_INDEPENDENT_METHODS.has(method)
      ? [sweep.lookbacks[0]]
      : sweep.lookbacks;

    for (const lookback of lookbacks) {
      for (const freq of sweep.frequencies) {
        for (const maxW of sweep.maxWeights) {
          for (const drift of sweep.driftThresholds) {
            for (const halfLife of halfLifes) {
              for (const txCost of txCosts) {
                if (configs.length >= maxPoints) return configs;
                configs.push({
                  allocationMethod: method,
                  covarianceMethod: covMethod,
                  ewmaHalfLife: halfLife,
                  minWeight: minW,
                  maxWeight: maxW,
                  driftThreshold: drift,
                  lookbackDays: lookback,
                  rebalanceFrequency: freq,
                  transactionCostBps: txCost,
                  initialCapital: initCap,
                });
              }
            }
          }
        }
      }
    }
  }

  return configs;
}

/**
 * Run plateau sweep: backtest every grid point and compute robustness.
 */
export function runPlateauSweep(
  sweep: PlateauSweepConfig,
  strategyReturns: number[][],
  backtestReturns: number[][],
): PlateauAnalysis {
  const configs = generateGrid(sweep);
  const grid: GridPoint[] = [];

  for (const config of configs) {
    try {
      const result = runRebalanceBacktest(
        config,
        strategyReturns,
        backtestReturns,
      );
      grid.push({
        params: {
          method: config.allocationMethod,
          lookback: config.lookbackDays,
          frequency: config.rebalanceFrequency,
          maxWeight: config.maxWeight,
          driftThreshold: config.driftThreshold,
          ewmaHalfLife: config.ewmaHalfLife,
          txCost: config.transactionCostBps,
        },
        sharpe: result.sharpe,
        maxDD: result.maxDrawdown,
        calmar: result.calmar,
        totalReturn: result.totalReturn,
      });
    } catch {
      // Skip failed combos (e.g., non-positive-definite matrix, HRP clustering failures)
    }
  }

  // Empty grid — every combo failed
  if (grid.length === 0) {
    return {
      grid: [],
      bestPoint: { params: {}, sharpe: 0, maxDD: 0, calmar: 0, totalReturn: 0 },
      robustnessScore: 0,
      plateauWidth: 0,
      smoothness: 0,
      worstCaseRatio: 0,
      baselineBeatRate: 0,
      sensitivityByDimension: {},
    };
  }

  // Filter: maxDrawdown must be better than -25%
  const viable = grid.filter((g) => g.maxDD > -0.25);
  const searchGrid = viable.length > 0 ? viable : grid;

  // Find best point by Sharpe
  const sharpes = searchGrid.map((g) => g.sharpe);
  const bestIdx = sharpes.indexOf(Math.max(...sharpes));
  const bestPoint = searchGrid[bestIdx];
  const bestSharpe = bestPoint.sharpe;

  // Plateau width: fraction within 10% of best Sharpe
  const allSharpes = grid.map((g) => g.sharpe);
  const threshold = bestSharpe - Math.abs(bestSharpe) * 0.1;
  const withinPlateau = allSharpes.filter((s) => s >= threshold).length;
  const plateauWidth = grid.length > 0 ? withinPlateau / grid.length : 0;

  // Smoothness: 1 - normalized std of Sharpe values
  const sharpeStd = allSharpes.length > 1 ? std(allSharpes) : 0;
  const sharpeRange = Math.max(...allSharpes) - Math.min(...allSharpes);
  const smoothness =
    sharpeRange > 0 ? Math.max(0, 1 - sharpeStd / sharpeRange) : 1;

  // Worst-case ratio
  const worstSharpe = Math.min(...allSharpes);
  const worstCaseRatio =
    bestSharpe > 0 ? Math.max(0, worstSharpe / bestSharpe) : 0;

  // Baseline beat rate: fraction beating equal-weight baseline
  const baseline = grid.find((g) => g.params.method === "equal_weight");
  const baselineSharpe = baseline?.sharpe ?? 0;
  const baselineBeaters = allSharpes.filter((s) => s > baselineSharpe).length;
  const baselineBeatRate = grid.length > 0 ? baselineBeaters / grid.length : 0;

  // Robustness score: weighted composite
  const robustnessScore = Math.min(
    1,
    Math.max(
      0,
      0.4 * plateauWidth +
        0.3 * smoothness +
        0.2 * worstCaseRatio +
        0.1 * baselineBeatRate,
    ),
  );

  // Sensitivity by dimension
  const sensitivityByDimension = computeSensitivity(grid);

  return {
    grid,
    bestPoint,
    robustnessScore,
    plateauWidth,
    smoothness,
    worstCaseRatio,
    baselineBeatRate,
    sensitivityByDimension,
  };
}

/** Per-dimension sensitivity: range of Sharpe when varying that dimension. */
function computeSensitivity(grid: GridPoint[]): Record<string, number> {
  const dims = [
    "method",
    "lookback",
    "frequency",
    "maxWeight",
    "driftThreshold",
    "ewmaHalfLife",
    "txCost",
  ];
  const result: Record<string, number> = {};

  for (const dim of dims) {
    const values = [...new Set(grid.map((g) => String(g.params[dim])))];
    if (values.length <= 1) {
      result[dim] = 0;
      continue;
    }

    // For each unique value, compute mean Sharpe
    const meanSharpes: number[] = [];
    for (const val of values) {
      const matching = grid.filter((g) => String(g.params[dim]) === val);
      meanSharpes.push(mean(matching.map((g) => g.sharpe)));
    }

    result[dim] = Math.max(...meanSharpes) - Math.min(...meanSharpes);
  }

  return result;
}
