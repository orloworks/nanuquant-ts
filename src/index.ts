/**
 * NanuQuant - Quantitative finance metrics library.
 *
 * A zero-dependency TypeScript port of the NanuQuant Python library.
 *
 * @example
 * ```ts
 * import { sharpe, maxDrawdown, cagr } from 'nanuquant-ts';
 *
 * const returns = [0.01, -0.02, 0.015, -0.01, 0.02];
 * console.log('Sharpe:', sharpe(returns));
 * console.log('Max DD:', maxDrawdown(returns));
 * console.log('CAGR:', cagr(returns, { periodsPerYear: 252 }));
 * ```
 */

// Types
export type {
  FrequencyType,
  RollingWindowType,
  Greeks,
  RollingGreeks,
} from "./types";

export {
  ANNUALIZATION_PERIODS,
  VAR_SIGMA_MAP,
  ROLLING_WINDOW_DAYS,
} from "./types";

// Config
export { MetricsConfig, getConfig, setConfig, resetConfig } from "./config";
export type { MetricsConfigOptions } from "./config";

// Exceptions
export {
  MetricsError,
  EmptySeriesError,
  InsufficientDataError,
  BenchmarkMismatchError,
} from "./exceptions";

// Validation
export {
  validateReturns,
  validateMinLength,
  validateBenchmarkMatch,
  alignPair,
} from "./core/validation";

// Utilities
export {
  mean,
  std,
  sum,
  cumProd,
  cumMax,
  quantile,
  safeDivide,
  getAnnualizationFactor,
  filter,
  count,
  max,
  min,
} from "./core/utils";

// Returns metrics
export type { RiskFree } from "./core/returns";

export {
  excessReturns,
  leveredReturns,
  comp,
  cagr,
  avgReturn,
  avgWin,
  avgLoss,
  best,
  worst,
  winRate,
  payoffRatio,
  profitFactor,
  consecutiveWins,
  consecutiveLosses,
} from "./core/returns";

// Risk metrics
export type { DrawdownEpisode, DrawdownStats, DrawdownDistribution } from "./core/risk";

export {
  volatility,
  varMetric,
  cvar,
  historicalVar,
  historicalCvar,
  cornishFisherVar,
  entropicVar,
  toDrawdownSeries,
  maxDrawdown,
  ulcerIndex,
  downsideDeviation,
  drawdownDetails,
  maxDrawdownDuration,
  averageRecoveryTime,
  drawdownStats,
  drawdownDistribution,
} from "./core/risk";

// Performance metrics
export {
  sharpe,
  sortino,
  calmar,
  omega,
  gainToPainRatio,
  ulcerPerformanceIndex,
  kellyCriterion,
  tailRatio,
  commonSenseRatio,
  riskReturnRatio,
  recoveryFactor,
  greeks,
  informationRatio,
  rSquared,
  treynorRatio,
  benchmarkCorrelation,
} from "./core/performance";

// Trading metrics
export {
  autocorrPenalty,
  smartSharpe,
  smartSortino,
  adjustedSortino,
  riskOfRuin,
  cpcIndex,
  serenityIndex,
  exposure,
} from "./core/trades";

// Sharpe robustness (Bailey & López de Prado) and significance testing
export type { NeweyWestResult, TailProfile, FragilityBand } from "./core/robustness";

export {
  probabilisticSharpeRatio,
  deflatedSharpeRatio,
  minimumTrackRecordLength,
  expectedMaxSharpe,
  deflatedSharpeHaircut,
  neweyWestTTest,
  benjaminiHochberg,
  tailProfile,
  fragility,
  fragilityBand,
} from "./core/robustness";

// Out-of-sample evaluation: iota, walk-forward and purged k-fold splits
export type { IotaMethod, DistributionShape, OosAggregate, WalkForwardDecay } from "./core/oos";

export {
  iota,
  detectDistribution,
  persistenceRating,
  iotaConfidenceInterval,
  walkForwardWindows,
  purgedKfold,
  oosAggregate,
  walkForwardDecay,
} from "./core/oos";

// Correlation metrics
export {
  correlation,
  covariance,
  downsideCorrelation,
  upsideCorrelation,
  rollingCorrelation,
  drawdownCorrelation,
} from "./core/correlation";

// Distribution metrics
export type { LinearFit } from "./core/distribution";

export {
  skewness,
  kurtosis,
  expectedReturn,
  geometricMean,
  outlierWinRatio,
  outlierLossRatio,
  outliers,
  outliersIqr,
  removeOutliers,
  removeOutliersIqr,
  linearRegression,
  kde,
} from "./core/distribution";

// Rolling metrics
export {
  rollingVolatility,
  rollingSharpe,
  rollingSortino,
  rollingBeta,
  rollingGreeks,
  rollingCagr,
  rollingWinRate,
  worstPeriods,
} from "./core/rolling";
export type { WorstPeriod } from "./core/rolling";

// Timeseries functions
export type {
  HistogramBin,
  SummaryStats,
  PeriodStats,
  DistributionResult,
  MonthlyReturnsMatrix,
  PeriodReturn,
  PeriodStatsResult,
  TrailingReturns,
} from "./core/timeseries";

export {
  cumulativeReturns,
  equityCurve,
  logReturns,
  simpleReturns,
  histogram,
  summaryStats,
  yearlyReturns,
  monthlyReturns,
  weeklyReturns,
  quarterlyReturns,
  distribution,
  periodReturns,
  monthlyReturnsMatrix,
  periodStats,
  trailingReturns,
} from "./core/timeseries";

// Stats
export { normPdf, normCdf, normPpf, normPpfAccurate } from "./stats/normal";

// Resampling: block bootstraps, Reality Check, SPA, Romano-Wolf, Monte Carlo
export type {
  ResampleMethod,
  OptimalBlockLength,
  MeanDifferenceResult,
  SliceBootstrapResult,
  PathPermutationResult,
  MultipleTestOptions,
  RealityCheckResult,
  SpaResult,
  RomanoWolfResult,
  MonteCarloResult,
  MonteCarloCalibration,
} from "./core/resampling";
export {
  optimalBlockLength,
  bootstrapMeanDifference,
  sliceGrowthBootstrap,
  pathPermutationDrawdown,
  realityCheck,
  spaTest,
  romanoWolf,
  monteCarlo,
  monteCarloCalibration,
} from "./core/resampling";

// Portfolio optimization
export {
  // Matrix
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
  // Covariance
  sampleCovMatrix,
  shrinkCovMatrix,
  ewmaCovMatrix,
  // Allocation
  equalWeight,
  inverseVolatility,
  riskParity,
  hrp,
  // Current-holdings risk
  holdingsReturns,
  marginalContributionToRisk,
  // Concentration and turnover
  hhi,
  effectiveHoldings,
  turnover,
  churn,
  // Trust haircut (standalone analysis)
  TRUST_BAND_PRESETS,
  interpolateBands,
  computeTrustMultiplier,
  // Correlation reducer (standalone analysis)
  computeCorrelationMultipliers,
  // Pipeline
  renormalize,
  computeRebalanceWeights,
  DEFAULT_PIPELINE_CONFIG,
  // Backtest
  runRebalanceBacktest,
  // Plateau
  generateGrid,
  runPlateauSweep,
  // Optimizer
  OBJECTIVE_LABELS,
  optimizeWeights,
  objectiveScore,
} from "./portfolio";

export type {
  CovarianceResult,
  MCRResult,
  TrustBand,
  TrustHaircutResult,
  TrustBandPreset,
  PairCorrelationResult,
  CorrelationReducerResult,
  CorrelationTierSet,
  PipelineConfig,
  PipelineResult,
  PipelineData,
  RebalanceBacktestConfig,
  RebalanceBacktestResult,
  CurveMetrics,
  PipelineDetail,
  PipelineStepSnapshot,
  PlateauSweepConfig,
  GridPoint,
  PlateauAnalysis,
  OptimizationObjective,
  OptimizerConfig,
  OptimizeWeightsResult,
} from "./portfolio";

// Transfer-adjusted returns (TWR/MWR)
export type { TwrEntry } from "./returns/twr";
export type { MwrCashFlow, MwrOptions } from "./returns/mwr";
export { twr } from "./returns/twr";
export { mwr } from "./returns/mwr";
export { modifiedDietz, simpleDietz, annualize } from "./returns/dietz";

// Technical indicators on price series
export {
  currentPrice,
  sma,
  ema,
  rsi,
  cumulativeReturn,
  windowMaxDrawdown,
  currentDrawdown,
  stdDevReturn,
  movingAverageReturn,
  trendClarity,
  bollingerBands,
  macd,
  ppo,
  aroon,
  momentum13612w,
  momentum13612u,
  sma12Momentum,
} from "./indicators";
