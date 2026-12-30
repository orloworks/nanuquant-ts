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
  currentDrawdownFromReturns,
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
  winsorize,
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
export * from "./portfolio";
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

// Cash-overlay signals
export type { SharpeDecayOptions, SharpeDecayResult } from "./core/sharpe";
export { sharpeDecay } from "./core/sharpe";
export type {
  BreadthCollapseOptions,
  BreadthCollapseResult,
} from "./core/breadth";
export { breadthCollapse } from "./core/breadth";
export type {
  DrawdownBrakeOptions,
  DrawdownBrakeResult,
} from "./core/drawdown";
export { drawdownBrake } from "./core/drawdown";

export { isMissing } from "./core/validation";
export { correlationOrNull, correlationExcess, correlationExcessSeries } from "./core/correlation";
export { rollingMaxDrawdown, rollingCalmar, rollingPayoffRatio, rollingExpectancy } from "./core/rolling";
export { twrWithDiagnostics } from "./returns/twr";
export type { TwrResult, TwrDiagnostic, SkippedPeriod, SkipReason } from "./returns/twr";

export type { CalendarOptions } from "./core/timeseries";

// Seasonal decomposition, volatility series, and event windows
export { seasonallyAdjusted, trend, eventStudy } from "./core/datedAnalysis";
export type {
  SeasonalFrequency,
  SeasonalModel,
  SeasonalOptions,
  EventStudyOptions,
  EventStudyRow,
  CalendarEventStudyRow,
} from "./core/datedAnalysis";
export { exponentialVolatility, exponentialSpreadVolatility } from "./core/exponentialVolatility";
export type { ExponentialVolatilityOptions } from "./core/exponentialVolatility";

export { fomcCalendar, earningsCalendar, fetchEventCalendar } from "./core/eventCalendars";
export type {
  CalendarEvent,
  CalendarRange,
  EarningsCalendarOptions,
  FetchEventCalendarOptions,
  EventCalendar,
} from "./core/eventCalendars";

export { horizonRisk } from './core/horizon';
export type { HorizonRisk, HorizonRiskOptions } from './core/horizon';
export { pathSensitivity } from './core/paths';
export type { PathEpisode, PathMetrics, PathSensitivity, PathSummary } from './core/paths';

export { reverseStressTest } from './core/stress';
export type { ReverseStressOptions, ReverseStressResult, StressOffset } from './core/stress';
export { sharpeDecision, oosSharpeDecisions } from './core/decisions';
export type { SharpeDecision, SharpeDecisionOptions, OosSharpeDecisions } from './core/decisions';
export { counterexampleSearch } from './core/search';
export type { CounterexampleOptions, CounterexampleResult } from './core/search';

export { strategyFragilityReport } from './core/fragilityReport';
export type {
  FragilityScenario, PositionSummary, StrategyFragilityOptions, StrategyFragilityReport,
  StrategyPositions, TradingActivity,
} from './core/fragilityReport';

export { strategyReplay } from './core/strategyReplay';
export type {
  ExecutionScenario, ReplayBar, ReplayComparison, ReplayRun, ReplayState, StrategyReplay, StrategyReplayOptions,
} from './core/strategyReplay';
