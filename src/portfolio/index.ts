// Matrix utilities
export {
  matCreate,
  matIdentity,
  matDiag,
  matGetDiag,
  matTrace,
  matTranspose,
  matScale,
  matAdd,
  matMultiply,
  cholesky,
  choleskySolve,
  matInverse,
} from "./matrix";

// Covariance estimation
export type { CovarianceResult } from "./covariance";
export { sampleCovMatrix, shrinkCovMatrix, ewmaCovMatrix } from "./covariance";

// Allocation methods
export { equalWeight, inverseVolatility, riskParity, hrp } from "./allocation";

// Current-holdings risk
export type { MCRResult } from "./holdings";
export {
  holdingsReturns,
  marginalContributionToRisk,
  hhi,
  effectiveHoldings,
  turnover,
  churn,
} from "./holdings";

// Trust haircut (standalone analysis — not used by pipeline)
export type {
  TrustBand,
  TrustHaircutResult,
  TrustBandPreset,
} from "./trustHaircut";
export {
  TRUST_BAND_PRESETS,
  interpolateBands,
  computeTrustMultiplier,
} from "./trustHaircut";

// Correlation reducer (standalone analysis — not used by pipeline)
export type {
  PairCorrelationResult,
  CorrelationReducerResult,
  CorrelationTierSet,
} from "./correlationReducer";
export { computeCorrelationMultipliers } from "./correlationReducer";

// Pipeline
export type {
  PipelineConfig,
  PipelineResult,
  PipelineData,
} from "./rebalancePipeline";
export {
  renormalize,
  computeRebalanceWeights,
  DEFAULT_PIPELINE_CONFIG,
} from "./rebalancePipeline";

// Walk-forward backtest
export type {
  RebalanceBacktestConfig,
  RebalanceBacktestResult,
  CurveMetrics,
  PipelineDetail,
  PipelineStepSnapshot,
  RebalanceEvent,
} from "./backtest";
export { runRebalanceBacktest } from "./backtest";

// Plateau detection
export type { PlateauSweepConfig, GridPoint, PlateauAnalysis } from "./plateau";
export { generateGrid, runPlateauSweep } from "./plateau";

// Optimizer
export type {
  OptimizationObjective,
  OptimizerConfig,
  OptimizeWeightsResult,
} from "./optimizer";
export { OBJECTIVE_LABELS, optimizeWeights, objectiveScore } from "./optimizer";
