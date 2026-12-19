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

export { HRP_CASH_VOL_THRESHOLD, cashSleeveMask, cashAwareHrp } from "./allocation";
export {
  ewmaWinRate,
  ewmaPayoffRatio,
  winRateRecencyWeights,
} from "./winRateRecency";
export type {
  TiltMode,
  TiltAllocateOptions,
  TiltAllocateResult,
} from "./tiltAllocate";
export { tiltAllocate } from "./tiltAllocate";
export type { SharpeTiltOptions, SharpeTiltResult } from "./sharpeTilt";
export { sharpeTiltWeights } from "./sharpeTilt";
export type { SortinoTiltOptions, SortinoTiltResult } from "./sortinoTilt";
export { sortinoTiltWeights } from "./sortinoTilt";
export type { CalmarTiltOptions, CalmarTiltResult } from "./calmarTilt";
export { calmarTiltWeights } from "./calmarTilt";

export type { GridFailure } from "./plateau";

// Cash overlay
export type {
  CashOverlayProfile,
  CashOverlaySignals,
  CashOverlayOptions,
  CashOverlayResult,
} from "./cashOverlay";
export { cashOverlay, CASH_OVERLAY_PROFILES } from "./cashOverlay";
export type { CounterfactualEquityOptions } from "./counterfactualEquity";
export { counterfactualEquity } from "./counterfactualEquity";
export type {
  CashOverlayBacktestOptions,
  CashOverlayBacktestEntry,
  CashOverlayBacktestResult,
  WorstTriggerOutcome,
} from "./cashOverlayBacktest";
export {
  cashOverlayBacktest,
  runMultiProfileBacktest,
} from "./cashOverlayBacktest";

// Efficient frontier
export type {
  CovarianceMethod,
  RiskAxis,
  PortfolioMetrics,
  FrontierPoint,
  EfficientFrontierResult,
  OptimizeAtTargetRiskOpts,
  GenerateEfficientFrontierOpts,
} from "./frontier";
export { optimizeAtTargetRisk, generateEfficientFrontier } from "./frontier";

// Walk-forward
export type {
  WalkForwardOpts,
  AllocatorContext,
  Allocator,
  WindowResult,
  WalkForwardResult,
} from "./walkForward";
export { runWalkForward } from "./walkForward";

export type { WinRateRecencyOptions } from "./winRateRecency";
