/**
 * Plateau Detection — Parameter grid sweep + robustness scoring.
 * Sweeps the pipeline config space and finds stable regions.
 */

import { runRebalanceBacktest, RebalanceBacktestConfig } from "./backtest";
import { PipelineConfig } from "./rebalancePipeline";
import { mean, std } from "../core/utils";

export interface PlateauSweepConfig {
  /** Use stratified sampling and skip redundant covariance axes. */
  gridMode?: "legacy" | "sample";
  tiltMode?: PipelineConfig["tiltMode"];
  cashVolThreshold?: number;
  periodsPerYear?: number;
  covarianceDdof?: 0 | 1;
  methods: PipelineConfig["allocationMethod"][];
  lookbacks: number[];
  frequencies: RebalanceBacktestConfig["rebalanceFrequency"][];
  maxWeights: number[];
  driftThresholds: number[];
  ewmaHalfLifes: number[];
  transactionCosts?: number[];
  /**
   * Most grid points to backtest. Default: 2000. Legacy grids take the first
   * points in order. Sample mode uses a fixed seed across the full grid.
   */
  maxGridPoints?: number;
  /**
   * Points whose max drawdown is at or below this limit are not eligible as the best
   * point (they still count in the robustness statistics). Default: -0.25.
   */
  maxDrawdownLimit?: number;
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

export interface GridFailure {
  params: Record<string, string | number | boolean>;
  error: string;
}

export interface PlateauAnalysis {
  grid: GridPoint[];
  /** Grid points whose backtest threw or returned a non-finite Sharpe, with the reason. */
  failures?: GridFailure[];
  /** Size of the full grid before sampling down to `maxGridPoints`. */
  totalGridPoints?: number;
  /** True when the grid was capped, whether by truncation or sampling. */
  sampled?: boolean;
  bestPoint: GridPoint;
  robustnessScore: number;
  plateauWidth: number;
  smoothness: number;
  worstCaseRatio: number;
  baselineBeatRate: number;
  sensitivityByDimension: Record<string, number>;
}

/**
 * Methods whose weights depend on the covariance matrix, so an EWMA half-life
 * changes them: risk parity, HRP, and the tilts (which tilt away from an HRP
 * baseline built on the same covariance).
 */
const COV_AWARE_METHODS = new Set([
  "risk_parity",
  "hrp",
  "win_rate_recency",
  "sharpe_tilt",
  "sortino_tilt",
  "calmar_tilt",
]);

const DEFAULT_MAX_GRID_POINTS = 2000;

/** Methods that ignore return data for weight computation (lookback has no effect). */
const LOOKBACK_INDEPENDENT_METHODS = new Set(["equal_weight", "custom"]);

/** The swept values for one allocation method; the grid is their Cartesian product. */
interface MethodAxes {
  method: PlateauSweepConfig["methods"][number];
  lookbacks: number[];
  halfLifes: number[];
}

function methodAxes(sweep: PlateauSweepConfig): MethodAxes[] {
  const covMethod = sweep.covarianceMethod ?? "ledoit_wolf";
  return sweep.methods.map((method) => ({
    method,
    // Lookback has no effect on methods that don't use return data for allocation
    lookbacks: LOOKBACK_INDEPENDENT_METHODS.has(method)
      ? [sweep.lookbacks[0]]
      : sweep.lookbacks,
    // The half-life only reaches the weights through an EWMA covariance, so sweeping
    // it for any other method or covariance estimator just repeats identical backtests.
    halfLifes:
      COV_AWARE_METHODS.has(method) &&
      (sweep.gridMode !== "sample" || covMethod === "ewma")
        ? sweep.ewmaHalfLifes
        : [63],
  }));
}

/** Grid points per method lookback, i.e. the size of the inner dimensions. */
function innerSize(sweep: PlateauSweepConfig, halfLifeCount: number): number {
  const txCosts = sweep.transactionCosts ?? [5];
  return (
    sweep.frequencies.length *
    sweep.maxWeights.length *
    sweep.driftThresholds.length *
    halfLifeCount *
    txCosts.length
  );
}

/**
 * The configuration at position `index` of the grid, in nested-loop order (method,
 * lookback, frequency, maxWeight, drift, half-life, transaction cost; the last
 * varies fastest). Lets a sample of a large grid be built without enumerating it.
 */
function gridConfigAt(
  sweep: PlateauSweepConfig,
  axes: MethodAxes[],
  index: number,
): RebalanceBacktestConfig {
  const txCosts = sweep.transactionCosts ?? [5];
  let rest = index;
  for (const a of axes) {
    const size = a.lookbacks.length * innerSize(sweep, a.halfLifes.length);
    if (rest >= size) {
      rest -= size;
      continue;
    }
    const pick = <T>(values: T[]): T => {
      const v = values[rest % values.length];
      rest = Math.floor(rest / values.length);
      return v;
    };
    const txCost = pick(txCosts);
    const halfLife = pick(a.halfLifes);
    const drift = pick(sweep.driftThresholds);
    const maxW = pick(sweep.maxWeights);
    const freq = pick(sweep.frequencies);
    const lookback = pick(a.lookbacks);
    return {
      allocationMethod: a.method,
      ...(sweep.tiltMode && { tiltMode: sweep.tiltMode }),
      ...(sweep.cashVolThreshold !== undefined && {
        cashVolThreshold: sweep.cashVolThreshold,
      }),
      ...(sweep.periodsPerYear !== undefined && {
        periodsPerYear: sweep.periodsPerYear,
      }),
      ...(sweep.covarianceDdof !== undefined && {
        covarianceDdof: sweep.covarianceDdof,
      }),
      covarianceMethod: sweep.covarianceMethod ?? "ledoit_wolf",
      ewmaHalfLife: halfLife,
      minWeight: sweep.minWeight ?? 0.02,
      maxWeight: maxW,
      driftThreshold: drift,
      lookbackDays: lookback,
      rebalanceFrequency: freq,
      transactionCostBps: txCost,
      initialCapital: sweep.initialCapital ?? 100000,
    };
  }
  throw new RangeError(`grid index ${index} out of range`);
}

/**
 * `count` distinct indices from `[0, total)`, picked at random (fixed seed, so the
 * sample is reproducible) and sorted. A fixed stride over the nested-loop grid would
 * alias with an inner dimension and never visit some of its values. Floyd's algorithm
 * keeps memory proportional to `count`, not to the grid.
 */
function sampleIndices(total: number, maxCount: number): number[] {
  // A fractional cap would make Floyd's loop yield fractional indices.
  const count = Math.floor(maxCount);
  if (total <= count) return Array.from({ length: total }, (_, i) => i);
  if (!(count > 0)) return [];
  let seed = 0x9e3779b9;
  const rand = (): number => {
    // mulberry32
    seed = (seed + 0x6d2b79f5) | 0;
    let t = seed;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const picked = new Set<number>();
  for (let j = total - count; j < total; j++) {
    const t = Math.floor(rand() * (j + 1));
    picked.add(picked.has(t) ? j : t);
  }
  return Array.from(picked).sort((a, b) => a - b);
}

/**
 * Sample `cap` grid indices with every method represented: each method's block (the
 * method is the outermost loop, so its points are contiguous) gets a share of the
 * cap proportional to its size, but at least one point. Sampling the whole grid
 * uniformly could miss a small method entirely (one equal_weight point among
 * thousands of HRP points).
 */
function sampleByMethod(sizes: number[], cap: number): number[] {
  const total = sizes.reduce((s, n) => s + n, 0);
  if (total <= cap) return Array.from({ length: total }, (_, i) => i);
  if (cap < sizes.filter((n) => n > 0).length) return sampleIndices(total, cap);
  const quotas = sizes.map((n) =>
    n === 0 ? 0 : Math.min(n, Math.max(1, Math.floor((cap * n) / total))),
  );
  let left = cap - quotas.reduce((s, q) => s + q, 0);
  // Raising small methods to one point can overshoot the cap: take the excess back
  // from the largest quotas, never below one point per method.
  while (left < 0) {
    let largest = 0;
    for (let m = 1; m < quotas.length; m++) {
      if (quotas[m] > quotas[largest]) largest = m;
    }
    quotas[largest]--;
    left++;
  }
  while (left > 0) {
    // One more point to the method with the most unsampled points.
    let best = -1;
    for (let m = 0; m < sizes.length; m++) {
      if (
        quotas[m] < sizes[m] &&
        (best < 0 || sizes[m] - quotas[m] > sizes[best] - quotas[best])
      ) {
        best = m;
      }
    }
    if (best < 0) break;
    quotas[best]++;
    left--;
  }
  const out: number[] = [];
  let offset = 0;
  for (let m = 0; m < sizes.length; m++) {
    for (const i of sampleIndices(sizes[m], quotas[m])) out.push(offset + i);
    offset += sizes[m];
  }
  return out;
}

/**
 * Generate up to maxGridPoints configurations in v3 order or by seeded sampling.
 */
export function generateGrid<M extends PipelineConfig["allocationMethod"]>(
  sweep: PlateauSweepConfig & { methods: M[] },
): (RebalanceBacktestConfig & { allocationMethod: M })[];
export function generateGrid(
  sweep: PlateauSweepConfig,
): RebalanceBacktestConfig[] {
  return planGrid(sweep).configs;
}

/** The full grid size and the configurations that will actually be run. */
function planGrid(sweep: PlateauSweepConfig): {
  total: number;
  configs: RebalanceBacktestConfig[];
} {
  const axes = methodAxes(sweep);
  const sizes = axes.map(
    (a) => a.lookbacks.length * innerSize(sweep, a.halfLifes.length),
  );
  const total = sizes.reduce((s, n) => s + n, 0);
  if (!Number.isSafeInteger(total))
    throw new RangeError("Grid exceeds safe integer range");
  const cap = Math.max(
    0,
    Math.floor(sweep.maxGridPoints ?? DEFAULT_MAX_GRID_POINTS),
  );
  const indices =
    sweep.gridMode === "sample"
      ? sampleByMethod(sizes, cap)
      : Array.from({ length: Math.min(total, cap) }, (_, i) => i);
  return {
    total,
    configs: indices.map((i) => gridConfigAt(sweep, axes, i)),
  };
}

function gridParams(
  config: RebalanceBacktestConfig,
): Record<string, string | number | boolean> {
  return {
    method: config.allocationMethod,
    lookback: config.lookbackDays,
    frequency: config.rebalanceFrequency,
    maxWeight: config.maxWeight,
    driftThreshold: config.driftThreshold,
    ewmaHalfLife: config.ewmaHalfLife,
    txCost: config.transactionCostBps,
  };
}

/**
 * Run plateau sweep: backtest every grid point and compute robustness.
 */
export function runPlateauSweep(
  sweep: PlateauSweepConfig,
  strategyReturns: number[][],
  backtestReturns: number[][] = [],
): Required<PlateauAnalysis> {
  const { total, configs } = planGrid(sweep);
  const grid: GridPoint[] = [];
  const failures: GridFailure[] = [];

  for (const config of configs) {
    const params = gridParams(config);
    try {
      const result = runRebalanceBacktest(
        config,
        strategyReturns,
        backtestReturns,
      );
      if (!Number.isFinite(result.sharpe)) {
        failures.push({
          params,
          error: `non-finite Sharpe (${result.sharpe})`,
        });
        continue;
      }
      grid.push({
        params,
        sharpe: result.sharpe,
        maxDD: result.maxDrawdown,
        calmar: result.calmar,
        totalReturn: result.totalReturn,
      });
    } catch (err) {
      // e.g. a non-positive-definite covariance or an HRP clustering failure
      failures.push({
        params,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  const coverage = {
    failures,
    totalGridPoints: total,
    sampled: configs.length < total,
  };

  // Empty grid — every combo failed
  if (grid.length === 0) {
    return {
      ...coverage,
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

  const ddLimit = sweep.maxDrawdownLimit ?? -0.25;
  const viable = grid.filter((g) => g.maxDD > ddLimit);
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
    ...coverage,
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
