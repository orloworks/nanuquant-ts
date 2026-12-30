# NanuQuant API Reference

Complete API reference for all exported functions, types, and classes.

## Table of Contents

- [Configuration](#configuration)
- [Types](#types)
- [Exceptions](#exceptions)
- [Validation](#validation)
- [Utilities](#utilities)
- [Returns Metrics](#returns-metrics)
- [Risk Metrics](#risk-metrics)
- [Performance Metrics](#performance-metrics)
- [Trading Metrics](#trading-metrics)
- [Sharpe Robustness](#sharpe-robustness)
- [Strategy-aware replay](#strategy-aware-replay)
- [Strategy Fragility Report](#strategy-fragility-report)
- [Tail Profile and Fragility](#tail-profile-and-fragility)
- [Out-of-Sample Evaluation](#out-of-sample-evaluation)
- [Resampling](#resampling)
- [Correlation Metrics](#correlation-metrics)
- [Distribution Metrics](#distribution-metrics)
- [Rolling Metrics](#rolling-metrics)
- [Timeseries Functions](#timeseries-functions)
- [Seasonal Adjustment, Exponential Volatility, and Event Studies](#seasonal-adjustment-exponential-volatility-and-event-studies)
  - [Event Calendars](#event-calendars)
- [Indicators](#indicators)
- [Stats Functions](#stats-functions)
- [Transfer-Adjusted Returns](#transfer-adjusted-returns)
- [Portfolio Optimization](#portfolio-optimization)

---

## Configuration

### MetricsConfig

```typescript
class MetricsConfig {
  readonly riskFreeRate: number;    // Default: 0.0
  readonly periodsPerYear: number;  // Default: 252
  readonly mar: number;             // Default: 0.0 (Minimum Acceptable Return)
  readonly ddof: number;            // Default: 1 (degrees of freedom)

  constructor(options?: MetricsConfigOptions)
}
```

### getConfig

```typescript
function getConfig(): MetricsConfig
```
Returns the current global configuration.

### setConfig

```typescript
function setConfig(config: MetricsConfig): void
```
Sets the global configuration.

### resetConfig

```typescript
function resetConfig(): void
```
Resets configuration to defaults.

---

## Types

### FrequencyType

```typescript
type FrequencyType = 'D' | 'W' | 'M' | 'H' | 'min' | 's'
```
- `D` - Daily (252 periods/year)
- `W` - Weekly (52 periods/year)
- `M` - Monthly (12 periods/year)
- `H` - Hourly (1638 periods/year)
- `min` - Minute (98280 periods/year)
- `s` - Second (5,896,800 periods/year)

### RollingWindowType

```typescript
type RollingWindowType = '1M' | '3M' | '6M' | '1Y' | '2Y' | '3Y' | '5Y'
```

### Greeks

```typescript
interface Greeks {
  alpha: number;
  beta: number;
}
```

### RollingGreeks

```typescript
interface RollingGreeks {
  alpha: number[];
  beta: number[];
}
```

### Constants

```typescript
const ANNUALIZATION_PERIODS: Record<FrequencyType, number>
const VAR_SIGMA_MAP: Record<number, number>  // {0.9: 1.282, 0.95: 1.645, 0.99: 2.326}
const ROLLING_WINDOW_DAYS: Record<RollingWindowType, number>
```

---

## Exceptions

### MetricsError

Base exception class for all nanuquant errors.

### EmptySeriesError

```typescript
class EmptySeriesError extends MetricsError
```
Raised when returns series is empty.

### InsufficientDataError

```typescript
class InsufficientDataError extends MetricsError {
  readonly required: number;
  readonly actual: number;
  readonly metric: string;
}
```
Raised when not enough data for calculation.

### BenchmarkMismatchError

```typescript
class BenchmarkMismatchError extends MetricsError {
  readonly strategyLen: number;
  readonly benchmarkLen: number;
}
```
Raised when strategy and benchmark lengths differ.

---

## Validation

### validateReturns

```typescript
function validateReturns(
  data: number[],
  options?: { allowEmpty?: boolean; dropNaN?: boolean }
): number[]
```
Validates returns array. Drops NaN by default. Throws `EmptySeriesError` if empty and `allowEmpty` is false.

### validateMinLength

```typescript
function validateMinLength(
  data: number[],
  minLength: number,
  metric?: string
): void
```
Throws `InsufficientDataError` if data length < minLength.

### validateBenchmarkMatch

```typescript
function validateBenchmarkMatch(
  strategy: number[],
  benchmark: number[]
): void
```
Throws `BenchmarkMismatchError` if lengths don't match.

### alignPair

```typescript
function alignPair(
  first: number[],
  second: number[],
  options?: { allowEmpty?: boolean }
): [number[], number[]]
```
Checks the lengths match, then keeps only the rows where both values are present (non-NaN). All paired metrics (benchmark and correlation functions) use it. Throws `EmptySeriesError` if no row has both values, unless `allowEmpty` is true.

---

## Utilities

### mean

```typescript
function mean(arr: number[]): number
```
Arithmetic mean. Returns 0 for empty array.

### std

```typescript
function std(arr: number[], ddof?: number): number
```
Standard deviation. Default ddof=1 (sample std).

### sum

```typescript
function sum(arr: number[]): number
```
Sum of array elements.

### cumProd

```typescript
function cumProd(arr: number[]): number[]
```
Cumulative product of (1 + returns).

### cumMax

```typescript
function cumMax(arr: number[]): number[]
```
Running maximum.

### quantile

```typescript
function quantile(arr: number[], q: number): number
```
Quantile using linear interpolation. q in [0, 1].

### safeDivide

```typescript
function safeDivide(
  numerator: number,
  denominator: number,
  defaultValue?: number
): number
```
Safe division returning defaultValue (0) when denominator is zero.

### getAnnualizationFactor

```typescript
function getAnnualizationFactor(
  periodsPerYear?: number,
  frequency?: FrequencyType
): number
```
Returns annualization factor.

### filter

```typescript
function filter(arr: number[], predicate: (x: number) => boolean): number[]
```
Filters array elements based on a predicate function.

### count

```typescript
function count(arr: number[], predicate: (x: number) => boolean): number
```
Counts the number of elements in an array that satisfy a predicate.

### min / max

```typescript
function min(arr: number[]): number
function max(arr: number[]): number
```
Returns the minimum or maximum value in an array.

---

## Returns Metrics

### excessReturns

```typescript
type RiskFree = number | number[];

function excessReturns(
  returns: number[],
  riskFree?: RiskFree,                 // Default: 0
  options?: { periodsPerYear?: number } // Default: config (252)
): number[]
```
Returns minus a risk-free rate, position by position. A `number` is an annualized rate, subtracted as `rate / periodsPerYear`. A `number[]` is the per-period return of a cash proxy (daily BIL or SGOV returns, say), the same length as `returns`, subtracted day by day. A period where either value is NaN comes out NaN. Throws `MetricsError` on a length mismatch.

`sharpe`, `sortino`, `omega`, `rollingSharpe` and `rollingSortino` accept the same `RiskFree` in `riskFreeRate`. Point metrics drop a period with a missing risk-free value; rolling metrics make its windows NaN. Metrics that apply the rate once to an annual figure (`treynorRatio`, `ulcerPerformanceIndex`) take a rate only; pass them `excessReturns(r, series)` with rate 0 instead.

### leveredReturns

```typescript
function leveredReturns(
  returns: number[],
  leverage: number | number[],   // >= 0; a series must match returns in length
  financingRate?: RiskFree,      // Default: 0
  periodsPerYear?: number        // Default: config (252), for a scalar rate
): number[]
```
Returns of holding the series at `leverage` times, borrowing (or, below 1, lending) the difference at `financingRate`: `L r - (L - 1) f`. The rate works as in `excessReturns`: a number is annual and de-annualised by `periodsPerYear`; a series is a per-period cash proxy return (gaps forward-filled, leading gaps back-filled). The first period at or below -1 is ruin: it reads -1 and every later non-NaN period 0. NaN returns, or NaN entries in a leverage series, give NaN. A negative or infinite leverage, a NaN scalar leverage, or a leverage series of the wrong length throws `MetricsError`.

```typescript
leveredReturns([0.01, -0.02], 2);            // [0.02, -0.04]
leveredReturns(spy, 2, bilDailyReturns);     // 2x SPY financed at the T-bill rate
```

### comp

```typescript
function comp(returns: number[]): number
```
Total compounded return. `comp([0.10, 0.05, -0.02])` → 0.1319

### cagr

```typescript
function cagr(
  returns: number[],
  options?: { periodsPerYear?: number }
): number
```
Compound Annual Growth Rate.

### avgReturn

```typescript
function avgReturn(returns: number[], options?: { excludeZeros?: boolean }): number
```
Arithmetic mean return. Zero returns (periods with no position) are excluded by default; pass `excludeZeros: false` to include them.

### avgWin

```typescript
function avgWin(returns: number[]): number
```
Average of positive returns.

### avgLoss

```typescript
function avgLoss(returns: number[]): number
```
Average of negative returns (returns negative value).

### best

```typescript
function best(returns: number[]): number
```
Maximum single-period return.

### worst

```typescript
function worst(returns: number[]): number
```
Minimum single-period return.

### winRate

```typescript
function winRate(returns: number[], options?: { excludeZeros?: boolean }): number
```
Fraction of positive returns (0 to 1). By default the denominator counts non-zero returns only; pass `excludeZeros: false` to count every period.

### payoffRatio

```typescript
function payoffRatio(returns: number[]): number
```
Average win / |average loss|.

### profitFactor

```typescript
function profitFactor(returns: number[]): number
```
Sum of wins / |sum of losses|.

### consecutiveWins

```typescript
function consecutiveWins(returns: number[], options?: { zeros?: 'break' | 'skip' }): number
```
Maximum consecutive positive periods. A zero return ends the streak (`zeros: 'break'`, the default); `zeros: 'skip'` drops zero returns first so a flat period neither ends nor extends it. Any other value throws `MetricsError`.

### consecutiveLosses

```typescript
function consecutiveLosses(returns: number[], options?: { zeros?: 'break' | 'skip' }): number
```
Maximum consecutive negative periods; `zeros` as in `consecutiveWins`.

---

## Risk Metrics

### volatility

```typescript
function volatility(
  returns: number[],
  options?: { periodsPerYear?: number; annualize?: boolean }
): number
```
Annualized (default) or raw volatility.

### varMetric

```typescript
function varMetric(
  returns: number[],
  options?: { sigma?: number; confidence?: number }
): number
```
Parametric Value at Risk. Returns negative number.

### cvar

```typescript
function cvar(
  returns: number[],
  options?: { sigma?: number; confidence?: number; strict?: boolean }
): number
```
Conditional VaR (Expected Shortfall): the mean of returns at or below the parametric VaR. `strict: true` averages only returns strictly below it, and returns the VaR itself when none are.

### toDrawdownSeries

```typescript
function toDrawdownSeries(returns: number[]): number[]
```
Converts returns to a drawdown series (all values <= 0), measured from a starting capital of 1.0, so a first-period loss is a drawdown. Positional: NaN where the input is NaN. Once wealth reaches zero or below (ruin) the drawdown is -1 for the rest of the series.

### maxDrawdown

```typescript
function maxDrawdown(returns: number[]): number
```
Maximum drawdown as negative number (e.g., -0.30 = 30% drawdown), measured from starting capital 1.0.

### ulcerIndex

```typescript
function ulcerIndex(returns: number[]): number
```
Drawdown severity measure (always positive).

### downsideDeviation

```typescript
function downsideDeviation(
  returns: number[],
  options?: { mar?: number; periodsPerYear?: number; annualize?: boolean }
): number
```
Semi-deviation below MAR.

### historicalVar

```typescript
function historicalVar(
  returns: number[],
  options?: { confidence?: number }
): number
```
Value at Risk using empirical quantile method. Returns negative number.

### historicalCvar

```typescript
function historicalCvar(
  returns: number[],
  options?: { confidence?: number }
): number
```
Conditional VaR using historical tail average. Returns negative number.

### cornishFisherVar

```typescript
function cornishFisherVar(
  returns: number[],
  options?: { confidence?: number }
): number
```
VaR adjusted for skewness and excess kurtosis via Cornish-Fisher expansion.

### entropicVar

```typescript
function entropicVar(
  returns: number[],
  options?: { confidence?: number }
): number
```
Entropic VaR (Ahmadi-Javid 2012): `inf_{z>0} (1/z)·ln(E[exp(z·L)] / (1 - confidence))` with `L = -returns`. A coherent risk measure, at least as conservative as CVaR. Returns a negative number (`-EVaR`), so EVaR <= CVaR <= VaR. Needs at least 10 returns (`InsufficientDataError`) and `0 < confidence < 1` (`MetricsError`). When `1 - confidence` is at most the share of observations at the worst loss, it returns that loss. Matches Python `nanuquant.institutional.entropic_var` (0.4.1+).

### DrawdownEpisode

```typescript
interface DrawdownEpisode {
  peakIndex: number;          // -1 when the peak is the starting capital
  troughIndex: number;
  recoveryIndex: number;      // -1 if unrecovered
  depth: number;              // negative
  drawdownDuration: number;   // peak to trough, in periods
  recoveryDuration: number;   // trough to recovery, -1 if unrecovered
  totalDuration: number;      // peak to recovery, -1 if unrecovered
}
```

### drawdownDetails

```typescript
function drawdownDetails(returns: number[]): DrawdownEpisode[]
```
Decomposes returns into individual drawdown episodes with peak/trough/recovery tracking. Indices are positions in the input; durations count observed (non-NaN) periods only.

### maxDrawdownDuration

```typescript
function maxDrawdownDuration(returns: number[], options?: { includeOpen?: boolean }): number
```
Duration in periods of the deepest drawdown episode. An unrecovered episode returns -1 by default. Pass `includeOpen: true` to count observed periods since its peak.

`currentDrawdownFromReturns(returns)` gives the last observed drawdown as a nonpositive decimal, or 0 without data. The existing `currentDrawdown(prices)` indicator still returns an array of positive drawdown magnitudes.

### averageRecoveryTime

```typescript
function averageRecoveryTime(returns: number[]): number
```
Average recovery duration across recovered episodes.

### drawdownStats

```typescript
function drawdownStats(returns: number[]): DrawdownStats

interface DrawdownStats {
  maxDd: number;          // deepest episode (<= 0), 0 when there is none
  maxDdDays: number;      // its duration (the first one on a tie)
  longestDdDays: number;  // longest duration of any episode
  avgDd: number;          // mean depth, the open episode included
  avgDdDays: number;      // mean duration, the open episode included
  currentDd: number;      // final wealth / running peak - 1
  currentDdDays: number;  // duration of the open episode, 0 when there is none
  episodes: number;       // episode count, the open one included
  timeUnderwater: number; // share of periods with a drawdown < 0, 0 when empty
  avgUnderwater: number;  // mean drawdown over all periods (<= 0), 0 when empty
}
```
Summarises every drawdown episode. An episode starts at a peak in wealth (starting capital 1.0 included) and ends on the first period whose wealth is strictly above that peak, so returning exactly to the peak does not end it. Its duration counts the periods after the peak and before the recovery: flat periods at the peak before the fall count, the recovery period does not, and an open episode counts every period after its peak. Durations are periods, not calendar days. Wealth at or below zero is ruin (-1). NaN returns are dropped. `timeUnderwater` counts only periods strictly under the running peak, so it is not the episode durations over `n` (a duration also counts periods flat at the peak); `avgUnderwater` averages the drawdown over every period, those at a peak counting as 0.

### drawdownDistribution

```typescript
function drawdownDistribution(
  returns: number[],
  options?: { minDepth?: number; bins?: number }
): DrawdownDistribution

interface DrawdownDistribution {
  episodes: number;            // kept episodes
  unrecovered: number;         // of them still open at the end (0 or 1)
  depth: SummaryStats;         // episode depths (<= 0)
  timeToValley: SummaryStats;  // peak to deepest point (drawdownDuration), every kept episode
  recoveryTime: SummaryStats;  // deepest point to recovery (recoveryDuration), recovered only
  duration: SummaryStats;      // peak to recovery (totalDuration), recovered only
}
```
`summaryStats` of the episodes of `drawdownDetails`: an episode starts when the drawdown falls below 0 and ends on the first period it is back to >= 0, the starting capital counts as a peak and ruin never recovers. Durations count observed (non-NaN) periods. `minDepth` (default 0, keeps all; must be between 0 and 1, else `MetricsError`) keeps episodes with `depth <= -minDepth`, with 1e-12 of slack so a -10% fall passes `minDepth: 0.1`. `bins` is passed to every `summaryStats` call. With no episodes, the four summaries have count 0.

---

## Performance Metrics

### sharpe

```typescript
function sharpe(
  returns: number[],
  options?: { riskFreeRate?: RiskFree; periodsPerYear?: number }
): number
```
Sharpe ratio = mean excess return / sample std of excess returns. See [excessReturns](#excessreturns) for `RiskFree`.

### sortino

```typescript
function sortino(
  returns: number[],
  options?: { riskFreeRate?: RiskFree; periodsPerYear?: number; ddof?: number }
): number
```
Sortino ratio = mean excess return / downside deviation, `sqrt(sum(min(r, 0)^2) / (n - ddof))`. `ddof` defaults to 0 (QuantStats); `ddof: 1` uses the sample divisor. 0 when `n <= ddof`.

### calmar

```typescript
function calmar(
  returns: number[],
  options?: { periodsPerYear?: number }
): number
```
Calmar ratio = CAGR / |max drawdown|.

### omega

```typescript
function omega(
  returns: number[],
  options?: { threshold?: number; riskFreeRate?: RiskFree; periodsPerYear?: number }
): number
```
Omega ratio = probability-weighted gains / losses.

### gainToPainRatio

```typescript
function gainToPainRatio(returns: number[]): number
```
Sum of all returns / |sum of losses|.

### ulcerPerformanceIndex

```typescript
function ulcerPerformanceIndex(
  returns: number[],
  options?: { riskFreeRate?: number }
): number
```
UPI = (total return - rf) / Ulcer Index.

### kellyCriterion

```typescript
function kellyCriterion(returns: number[]): number
```
Optimal bet sizing fraction, QuantStats formula: `(payoff * winRate - (1 - winRate)) / payoff`, using `winRate` and `payoffRatio` (zeros excluded). Returns the win rate when there are no losses, `-Infinity` when there are no wins, and 0 when every return is 0.

### tailRatio

```typescript
function tailRatio(returns: number[]): number
```
`abs(95th percentile)` / `abs(5th percentile)`.

### commonSenseRatio

```typescript
function commonSenseRatio(returns: number[]): number
```
Profit factor × tail ratio.

### riskReturnRatio

```typescript
function riskReturnRatio(returns: number[]): number
```
Mean return / std (not annualized).

### recoveryFactor

```typescript
function recoveryFactor(returns: number[]): number
```
`abs(Sum of returns)` / `abs(max drawdown)`.

### greeks

```typescript
function greeks(
  returns: number[],
  benchmark: number[],
  options?: { periodsPerYear?: number; alphaMethod?: 'mean' | 'cagr' }
): Greeks
```
Returns { alpha, beta } relative to benchmark. `alphaMethod: 'mean'` (default) annualizes the mean residual return; `'cagr'` gives `cagr(returns) - beta * cagr(benchmark)`. Any other value throws `MetricsError`.

Paired metrics (`greeks`, `informationRatio`, `rSquared`, `treynorRatio`, `benchmarkCorrelation`, and the correlation functions below) use only the rows where both series are present (see `alignPair`).

### informationRatio

```typescript
function informationRatio(
  returns: number[],
  benchmark: number[],
  options?: { annualize?: boolean; periodsPerYear?: number }
): number
```
Active return / tracking error, per period. `annualize: true` multiplies by `sqrt(periodsPerYear)` (default from config).

### rSquared

```typescript
function rSquared(
  returns: number[],
  benchmark: number[]
): number
```
Coefficient of determination (0 to 1).

### treynorRatio

```typescript
function treynorRatio(
  returns: number[],
  benchmark: number[],
  options?: { riskFreeRate?: number; periodsPerYear?: number }
): number
```
Excess return / beta.

### benchmarkCorrelation

```typescript
function benchmarkCorrelation(
  returns: number[],
  benchmark: number[]
): number
```
Pearson correlation with benchmark (-1 to 1).

---

## Trading Metrics

The ratios here take `riskFreeRate` as an annual rate only. For a per-period risk-free series, pass `excessReturns(returns, rf)` and leave the rate at 0; a series throws `TypeError`.

### autocorrPenalty

```typescript
function autocorrPenalty(returns: number[]): number
```
`sqrt(1 + 2 * sum_{k=1}^{n-1} ((n - k) / n) * |rho1|^k)`, with `rho1` the lag-1 autocorrelation. 1 for fewer than 3 returns.

### smartSharpe / smartSortino

```typescript
function smartSharpe(returns: number[], options?: { riskFreeRate?: number; periodsPerYear?: number }): number
function smartSortino(returns: number[], options?: { riskFreeRate?: number; periodsPerYear?: number }): number
```
`sharpe` or `sortino` divided by `autocorrPenalty`. 0 for fewer than 3 returns.

### adjustedSortino

```typescript
function adjustedSortino(returns: number[], options?: { riskFreeRate?: number; periodsPerYear?: number }): number
```
`sortino / sqrt(2)`, comparable with the Sharpe ratio.

### riskOfRuin

```typescript
function riskOfRuin(returns: number[]): number
```
`((1 - W) / (1 + W))^n` with `W` the win rate and `n` the number of periods. 1 with no wins.

### cpcIndex

```typescript
function cpcIndex(returns: number[]): number
```
`profitFactor * winRate * payoffRatio`.

### serenityIndex

```typescript
function serenityIndex(returns: number[], options?: { cvarMethod?: 'parametric' | 'empirical' }): number
```
`sum(returns) / (ulcerIndex * pitfall)`, with `pitfall = -CVaR(drawdowns) / std(returns)`. `'parametric'` (default) takes the parametric CVaR of the drawdown series; `'empirical'` takes the mean of the `floor(0.05 m) + 1` lowest values of the drawdown series with a leading 0 for inception (`m` values in all).

### exposure

```typescript
function exposure(returns: number[]): number
```
Share of periods with a non-zero return.

---

## Sharpe Robustness

Bailey & López de Prado. `SR` is the per-period Sharpe ratio (population std); annualized benchmarks are divided by `sqrt(periodsPerYear)`. `g3` is the skewness and `g4` the raw kurtosis. All need at least 3 returns.

### probabilisticSharpeRatio

```typescript
function probabilisticSharpeRatio(returns: number[], options?: { benchmarkSharpe?: number; periodsPerYear?: number }): number
```
`Phi((SR - SR*) * sqrt(n - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2))`.

### expectedMaxSharpe

```typescript
function expectedMaxSharpe(nTrials: number, sharpeStd: number): number
```
`sharpeStd * ((1 - gamma) * PhiInv(1 - 1/N) + gamma * PhiInv(1 - 1/(N e)))`, gamma the Euler-Mascheroni constant. 0 for one trial.

### deflatedSharpeRatio

```typescript
function deflatedSharpeRatio(returns: number[], options: { nTrials: number; sharpeStd: number; periodsPerYear?: number }): number
```
`probabilisticSharpeRatio` against `expectedMaxSharpe(nTrials, sharpeStd)` (`sharpeStd` annualized).

### deflatedSharpeHaircut

```typescript
function deflatedSharpeHaircut(rawSharpe: number, nTrials: number, sharpeStd: number): number
```
`rawSharpe - expectedMaxSharpe(nTrials, sharpeStd)`.

### minimumTrackRecordLength

```typescript
function minimumTrackRecordLength(
  returns: number[],
  options: { confidence?: number; benchmarkSharpe?: number; unit: 'obs' | 'years'; periodsPerYear?: number }
): number
```
`ceil(1 + (1 - g3 * SR + (g4 - 1) / 4 * SR^2) * (PhiInv(confidence) / (SR - SR*))^2)` observations, or that divided by `periodsPerYear` for `'years'`. Infinity when SR does not exceed the benchmark.

### neweyWestTTest

```typescript
interface NeweyWestResult { tStat: number; pValue: number; lags: number }
function neweyWestTTest(returns: number[], options?: { lags?: number }): NeweyWestResult
```
t-test that the mean return is above 0, with a Newey-West (Bartlett kernel) standard error that allows for autocorrelation. Missing values are dropped. `lags` defaults to `floor(4 * (n / 100)^(2/9))` and is clamped to `[0, n - 1]`; a non-integer throws `MetricsError`. `pValue` is one-tailed, `Phi(-|t|)`. Fewer than 2 values gives NaN; a flat series gives `t = 0, p = 1`. To test against a benchmark, pass `returns - benchmark`.

### benjaminiHochberg

```typescript
function benjaminiHochberg(pValues: number[]): number[]
```
Benjamini-Hochberg adjusted p-values (false discovery rate), in input order, capped at 1. A NaN stays NaN at its position and is left out of the family. A p-value outside `[0, 1]` throws `MetricsError`.

---

## Strategy-aware replay

Use `strategyReplay` when a trading algorithm responds to fills, exposure,
equity or its own prior decisions. For observed net returns or precomputed
targets, see the [Strategy Fragility Report](#strategy-fragility-report).

```ts
import { strategyReplay, type ReplayState } from 'nanuquant-ts';

function makeStrategy() {
  let stopped = false;
  return (state: ReplayState) => {
    stopped ||= state.drawdown <= -0.04;
    return stopped ? [0, 0] : [0.5, -0.5];
  };
}

const moves = [
  [-0.06, 0.04], [0.08, -0.04], [0.02, -0.02], [-0.01, 0.03], [0.04, 0.02],
];
const result = strategyReplay(moves, makeStrategy, {
  horizons: [1, 2], initialEquity: 1000, trace: true,
  scenarios: [
    { name: 'late', delayBars: 1 },
    { name: 'thin', fillFraction: 0.5, extraCostBps: 2 },
  ],
});
const late = result.scenarios[0];
console.log(late.fixed.totalReturn, late.replayed.risk.totalReturn, late.firstChangedBar);
```

The baseline loses 5% in the first bar and stops. The delayed strategy misses
that loss, stays active and changes its first decision at index 1. Keep
mutable strategy state in the factory. Each run gets a fresh synchronous
callback.

### Bar timing and units

1. Supply rectangular simple returns as `[bar][asset]` in chronological
   order. Horizons count bars. Defaults are 95% confidence, unit equity,
   zero fees and zero borrow. The baseline starts flat.
2. Before trading, the callback sees its `bar`, `equity`, `peakEquity`,
   signed `drawdown`, drifted `weights` and `previous` (initially `null`).
   The last completed bar includes `previous.assetReturns`. Keep external
   features aligned to the decision time.
3. Return signed target weights in asset order. A zero vector requests
   liquidation. Returning `null` sends no order and leaves earlier decisions
   in the queue. The default scenario delays each target one bar. Pass
   `scenarios: []` for the baseline alone.
4. After the decision, execute any target due now against current NAV. Each
   leg fills `fillFraction` of the required change from its drifted holding.
   Use a scalar in [0, 1] or a matching matrix indexed by **execution bar**
   and asset. The remainder expires. Apply `costBps + extraCostBps` to
   realized absolute trades and `shortBorrowBpsPerBar` to short exposure.
   Then apply the market move and update the account. Idle cash earns zero.
   No forced exit or orders beyond the sample are executed.

### Reading a run

Each scenario compares the original submissions under changed execution
(`fixed`) with the strategy's new decisions (`replayed`). `firstChangedBar`
and `changedDecisions` count changed submissions, including a change between
no order and a target. `feedbackReturnDelta` is rerun minus fixed compounded
return. A hypothetical ruin stops that path at `risk.ruinBar` and leaves its
full-path statistics and the delta unavailable. Baseline insolvency raises
an error because later control decisions would be missing.

Baseline and rerun paths expose `positions`, `netReturns`, `tradedNotional`,
`totalTradedNotional` and `risk`. Set `trace: true` to retain all `bars`.
Each record distinguishes today's submission (`target`) from `dueTarget`
and its decision index (`sourceBar`). Signed `fills`, post-fill `held`,
execution cost and borrow cost are fractions of opening NAV. Equity is the
closing account value. The previous completed record is available to the
strategy even with tracing off.

## Strategy Fragility Report

`strategyFragilityReport(strategy, options)` accepts either a net account
return per bar or signed weights and asset returns. It returns a
`StrategyFragilityReport`. Use one frequency and chronological, aligned bars.
Intraday bars stay intraday. Keep flat and zero-return bars. Missing values,
nonfinite inputs and an insolvent baseline raise errors.

### Net returns with measured turnover

```ts
import { strategyFragilityReport } from 'nanuquant-ts';

const realized = strategyFragilityReport([0.002, -0.001, 0.002, 0, -0.002], {
  horizons: [1, 2], tradedNotional: [2, 3, 1, 4, 0], extraCostBps: 2,
});
console.log(realized.trading?.breakEvenExtraBps, realized.trading?.atExtraCost.totalReturn);
```

Supply decimal net returns after all existing costs. Each `tradedNotional`
entry is the sum of absolute fills divided by opening NAV. Count a $50,000
buy and $50,000 sale on $100,000 equity as 1.0 even when the bar ends flat.
Omitted turnover leaves `trading` null. Net returns leave `positions` and
`delayed` null.

For `runRebalanceBacktest`, convert its pre-cost returns and end-of-day
half-turnover events before calling. Align the absolute day indices to
the measured window and scale close trades to opening equity.

```ts
import type { RebalanceBacktestResult } from 'nanuquant-ts';

function fromBacktest(bt: RebalanceBacktestResult) {
  const net = bt.portfolioReturns.slice();
  const tradedNotional = net.map(() => 0);
  for (const event of bt.rebalanceEvents) {
    const i = event.day - bt.warmUpDays;
    if (i < 0) continue;
    const beforeCost = 1 + net[i];
    tradedNotional[i] = 2 * event.turnover * beforeCost;
    net[i] = beforeCost * (1 - event.cost) - 1;
  }
  return strategyFragilityReport(net, { horizons: [1], tradedNotional });
}
```

### Signed targets that rebalance every bar

```ts
const report = strategyFragilityReport({
  weights: [[1, -1], [-1, 1], [0, 0], [0.5, -0.5]],
  assetReturns: [[0.02, 0.01], [0.015, 0.01], [-0.03, 0.02], [0.01, -0.01]],
  costBps: 5, shortBorrowBpsPerBar: 0.1,
}, {
  horizons: [1, 3], confidence: 0.95, removeBest: 1,
  stressReturns: [-0.08, 0.01, -0.05, 0.02], lossBudget: 0.04,
});
console.log(report.positions, report.baseline.totalReturn, report.delayed?.totalReturn);
```

Both matrices are **[bar][asset]** in identical asset order. Row `t` holds
signed fractions of opening NAV effective for return `t`. Shift close-based
signals to the first executable bar. Weights stay unnormalized, so +1/−1
gives gross exposure 2 and net exposure 0. Use realized fills for round
trips inside a bar.

- The book starts flat, pays for entry and has no forced exit. Rebalance
  against the previous risky holdings marked to market and divided by
  current NAV. Fees apply to absolute trades across all assets. Short
  carry applies to each bar's positive short exposure. Idle cash earns zero.
- `netReturns` holds the supplied or modeled baseline. `positions` counts
  active bars, simultaneous long/short bars and direct per-asset flips.
  Signed long and short contributions less fees and borrow reconcile to
  the sum of bar returns. `baseline.totalReturn` compounds the returns.
- `delayed` starts flat then holds the previous bar's targets, recomputing
  trades, fees and borrow. The final target falls outside the sample. This
  keeps signals and market prices fixed.
- `trading.atExtraCost` subtracts `extraCostBps / 10000` times each bar's
  fixed turnover (default 1 bp). `breakEvenExtraBps` estimates the added cost
  that erases compounded profit. It is zero for an unprofitable path with
  turnover and null for zero turnover.
- `bestBars` ranks up to `removeBest` positive bars (default 1), earliest
  first on ties. `withoutBest` sets those net returns to zero in place.
  Each scenario reports drawdown, longest underwater run and overlapping
  horizon losses with expected shortfall. Indices start at zero. A
  hypothetical loss of 100% or more sets `ruinBar` and leaves full-path
  statistics unavailable.
- Supply both `stressReturns` and `lossBudget` to get `reverseStress` at
  every horizon. Use another net strategy path at the same frequency.
  Each interval describes hypothetical mixture weights reaching the ES budget.
- On daily data, opt into `dailySearchBudget: 5` for a separate P&L
  reordering test. It delays the first recovery of a longest underwater
  stretch when the full budget fits and otherwise uses the largest gain.
  It requires a finite default daily profile. Check `dailySearch.status` and
  `comparison` for longer spells that preserve all 24 headline metrics.

## Tail Profile and Fragility

### tailProfile

```typescript
interface TailProfile {
  tailScore: number; tailConcentration: number; excessKurtosis: number;
  baseWinRate: number; strippedWinRate: number; wrDelta: number;
}
function tailProfile(returns: number[], benchmark?: number[], options?: { quantile?: number }): TailProfile
```
How much of the win rate and of the gains comes from the most extreme days. A win is a return above the benchmark (above 0 without one); with a benchmark only rows where both are present count. `strippedWinRate` is the win rate over days with `|r|` below its `quantile` (default 0.95), falling back to `baseWinRate` when fewer than 5 remain; `wrDelta = max(base - stripped, 0)`. `tailConcentration` is the share of the total gain from the gain days at or above the `quantile` rank of the gains (0 with fewer than two gain days). `excessKurtosis` is the population excess kurtosis (0 for a flat series). `tailScore = min(0.5 * tailConcentration + 0.5 * min(wrDelta / 0.15, 1), 1)`. Fewer than 5 rows gives all NaN. Throws `BenchmarkMismatchError` on a length mismatch.

### fragility / fragilityBand

```typescript
function fragility(winRates: number[], counts: number[]): number
type FragilityBand = 'robust' | 'stable' | 'moderate' | 'fragile' | 'very fragile'
function fragilityBand(score: number): FragilityBand | null
```
`fragility` is the count-weighted coefficient of variation of win rates across a parameter grid, `min(1, sd / |mean|)`. Cells with a NaN win rate or a count <= 0 are skipped; NaN when none remain or the mean is 0. `fragilityBand` reads a score (or a `tailScore`): below 0.15 robust, 0.35 stable, 0.55 moderate, 0.75 fragile, else very fragile; null for NaN.

---

## Out-of-Sample Evaluation

### iota

```typescript
function iota(
  isValues: number[], oosValue: number, nOos: number,
  options?: { method?: 'auto' | 'standard' | 'robust' | 'percentile'; lowerIsBetter?: boolean }
): number
```
How many in-sample spreads the out-of-sample metric sits from the in-sample median, times `w = min(1, sqrt(nOos / 252))`. `'standard'` divides by the std (ddof=1), `'robust'` by `(q75 - q25) / 1.35`; `'percentile'` is `w * PhiInv(p)` with `p` the OOS value's percentile rank (`z = -10` or `+10` at the ends). `'auto'` (default) needs 10 finite values and picks robust when `detectDistribution` flags skew or fat tails. `lowerIsBetter` negates the score. NaN with fewer than 2 finite values, a spread below 1e-6 or a NaN `oosValue`; an infinite `oosValue` scores `±2`. Throws `MetricsError` for an unknown method or a negative `nOos`.

### detectDistribution

```typescript
interface DistributionShape { skew: number; excessKurtosis: number; isSkewed: boolean; fatTails: boolean; method: 'standard' | 'robust' }
function detectDistribution(values: number[]): DistributionShape
```
Bias-corrected skew and excess kurtosis; `isSkewed = |skew| > 1`, `fatTails = excessKurtosis > 3`. Fewer than 10 finite values, or no spread, gives NaN moments and `'standard'`.

### persistenceRating

```typescript
function persistenceRating(iota: number): number
```
`100 * exp(iota / 2)` rounded half up and clamped to [1, 500]; 100 for a non-finite iota.

### iotaConfidenceInterval

```typescript
function iotaConfidenceInterval(iota: number, nOos: number, effectiveN: number, z?: number): [number, number]
```
`iota ± z * se` with `se = w * sqrt(1 + (1.25 / sqrt(n))^2 + (iota / w)^2 / (2 (n - 1)))`, `n = max(2, effectiveN)`, `z` default 1.96. NaN pair for a non-finite iota or `nOos = 0`.

### walkForwardWindows

```typescript
function walkForwardWindows(
  n: number,
  options: { train: number; test: number; step?: number; embargo?: number; mode?: 'rolling' | 'expanding' }
): [number, number, number, number][]
```
`[trainStart, trainEnd, testStart, testEnd]` index windows, ends exclusive. Each test block starts `embargo` (default 0) periods after its train block; windows advance by `step` (default `test`). `'expanding'` anchors train at 0. Invalid counts or mode throw `MetricsError`.

### purgedKfold

```typescript
function purgedKfold(n: number, nSplits: number, options?: { embargo?: number }): [number[], number[]][]
```
Contiguous k-fold `[trainIdx, testIdx]` pairs. Fold `f` tests `[floor(f n / k), floor((f + 1) n / k))`; train is every other index except `embargo` periods on each side of the test block. Folds with an empty test or train are skipped.

### oosAggregate

```typescript
interface OosAggregate {
  sharpeP10: number; sharpeP50: number; sharpeP90: number; sharpeIqr: number; sharpeStripped: number;
  consistency: number; returnP10: number; returnP50: number; maxDdP90: number;
}
function oosAggregate(windowSharpes: number[], windowReturns?: number[], windowMaxDd?: number[]): OosAggregate
```
Linear percentiles over the finite values. `sharpeStripped` is the median after dropping the best window; `consistency` the share of all windows with Sharpe > 0.

### walkForwardDecay

```typescript
interface WalkForwardDecay { meanDecay: number; medianDecay: number; pctNegative: number; slope: number; rSquared: number }
function walkForwardDecay(trainMetric: number[], testMetric: number[]): WalkForwardDecay
```
Mean and median of the finite `test - train`, the fraction below 0, and the OLS slope and r² of test on train (NaN with fewer than 3 finite pairs or no spread in train). Throws `MetricsError` on a length mismatch.

---

## Resampling

Seeded block bootstraps, multiple-testing corrections and Monte Carlo. Draws come from xoshiro128** (Blackman & Vigna), one stream per resample or path seeded with `splitmix64(seed, b)`, so the same seed gives the same draws, indices and p-values as Python nanuquant. A `seed` is a safe integer or a bigint (seeds of 2^53 and above must be bigints), reduced mod 2^64; the default is 42. A `blockLength` of `null` or `undefined` picks one automatically. `method` is `'stationary'` (default, mean block length), `'circular'` (fixed block length) or `'iid'`. Without a `blockLength`, the stationary and circular methods use `optimalBlockLength`, which needs at least 11 values. Every p-value is `(1 + exceedances) / (B + 1)`, so it is never 0.

```typescript
type ResampleMethod = 'stationary' | 'circular' | 'iid';
```

### optimalBlockLength

```typescript
interface OptimalBlockLength { stationary: number; circular: number }
function optimalBlockLength(returns: number[]): OptimalBlockLength
```
Politis & White (2004) block length with the Patton, Politis & White (2009) correction, capped at `ceil(min(3 sqrt(n), n / 3))`. It can be below 1 for a series with no autocorrelation; the resampling functions clamp it to `[1, n]`. A constant series gets 1. NaN values are dropped; fewer than 11 values throws `InsufficientDataError`, an infinite value `MetricsError`.

### bootstrapMeanDifference

```typescript
interface MeanDifferenceResult {
  pValue: number; meanDifference: number; annualizedDifference: number;
  ciLower: number; ciUpper: number; n: number; blockLength: number;
}
function bootstrapMeanDifference(
  strategy: number[],
  baseline: number[],
  options?: { nResamples?: number; method?: ResampleMethod; blockLength?: number;
              confidence?: number; seed?: number | bigint; periodsPerYear?: number }
): MeanDifferenceResult
```
Paired block bootstrap test of `H0: mean(strategy - baseline) <= 0`. Resampled means are centred on the observed mean to impose the null; the interval is the percentile interval (linear interpolation) of the uncentred resampled means. Defaults: 2000 resamples, confidence 0.95, 252 periods/year. Rows where either series is NaN are dropped.

### sliceGrowthBootstrap

```typescript
interface SliceBootstrapResult { pValue: number; growth: number; ciLower: number; ciUpper: number; nResamples: number }
function sliceGrowthBootstrap(
  growths: number[],
  lengths: number[],
  options?: { nResamples?: number; confidence?: number; seed?: number | bigint }
): SliceBootstrapResult
```
Bootstrap over walk-forward slices: `growths` are each slice's annualised growth (above -1), `lengths` its whole number of periods. The statistic is the length-weighted mean log growth; `growth` is its `expm1`. Slices are drawn with replacement, the p-value tests `H0: chained growth <= 0`. Defaults: 2000 resamples, confidence 0.95. Needs at least 2 slices.

### Offline scenario exploration

The [source experiment](experiments/README.md) replays a saved batch of
model proposals under the same candidate and displacement limits as bounded
search. It records the original series, fingerprint, orders, explanations
and verified daily and holding-period changes. It runs outside the package.

### counterexampleSearch

Find a later placement of one return that preserves all 24 daily metrics
within replay tolerance and strictly increases the longest underwater spell.

```typescript
import { counterexampleSearch, pathSensitivity } from 'nanuquant-ts';

const returns = [
  ...Array(12).fill([-0.001, 0.0011]).flat(),
  -0.03, 0.032,
  ...Array(113).fill([0.0011, -0.001]).flat(),
];
const result = counterexampleSearch(returns, { horizons: [10], maxCandidates: 200 });
console.log(result.move, result.complete); // [25, 225] false
console.log(result.eligible, result.attempts, result.accepted); // 226 200 200
if (result.order) {
  const replay = pathSensitivity(returns, result.order, { horizons: [10] });
  console.log(replay.after.longestUnderwater, replay.changedMetrics); // 201 []
}
```

`counterexampleSearch(returns: number[], options: CounterexampleOptions): CounterexampleResult`

Supply a positive safe integer `maxCandidates`, distinct valid `horizons`
and returns meeting the [replay requirements](#pathsensitivity). By default
the search selects the earliest largest positive return. An explicit
`moveIndex` selects any zero-based source. Try each later final index in
ascending order while keeping all other observations in relative order.
The earliest destination wins ties. The horizons and optional `confidence`
(default 0.95) describe the winner only.

The result records `moveIndex`, `maxCandidates`, the number of `eligible`
destinations, `attempts` and `accepted`. The accepted count includes every
matching profile, even when the spell is shorter or tied. `complete` means
every later destination for the selected source was tried.

- `found` returns the best improvement tried, even with partial coverage.
  Inspect `move` (source, destination), `order` and the full replay in `comparison`.
- `budget_exhausted` means no improvement yet and more destinations remain.
- `no_match` means no improvement across all later destinations for this
  source, including when the source was already last.

Without a winner, `move`, `order` and `comparison` are `null`.

### sharpeDecision

Compare annualized Sharpe directly to a finite threshold. The default rule
requires strictly positive Sharpe. For example, a single positive return
and 251 zeros have Sharpe exactly 1.

```ts
import { sharpeDecision, oosSharpeDecisions } from 'nanuquant-ts';

const unit = [...Array(251).fill(0), 1 / 32];
const strict = sharpeDecision(unit, { threshold: 1 });
const inclusive = sharpeDecision(unit, { threshold: 1, comparison: 'gte' });
console.log(strict.relation, strict.passed, inclusive.passed); // 0 false true
```

`sharpeDecision(returns: number[], options?: SharpeDecisionOptions): SharpeDecision`
requires two or more finite returns. Gaps and infinities are errors. The
options are `threshold` (default 0) and `comparison` (default `'gt'`).

| Field | Meaning |
| --- | --- |
| `relation` | −1 below the threshold, 0 equal, 1 above |
| `passed` | `'gt'` accepts 1. `'gte'` accepts 0 and 1. |
| `reason` | `'zero_variance'` for a constant series, with `relation` and `passed` both `null`. Otherwise `null`. |
| `observations`, `threshold`, `comparison` | Sample size and requested rule |
| `riskFreeRate`, `periodsPerYear`, `ddof` | Fixed values 0, 252 and 1, independent of global settings |
| `method` | `exact_sum` at zero, `exact_moments` at other thresholds, `constant` at zero variance. Blood packages can also return `blood_sum`. |

The calculation uses the exact binary64 inputs. At zero it needs only the
sign of their sum. At other thresholds it compares signs and then squared
magnitudes with integer arithmetic, reversing the order for two negatives.
All returned fields are JSON-compatible. The existing `sharpe` metric and
reports keep their current behavior.

### oosSharpeDecisions

`oosSharpeDecisions(windows: readonly number[][], options?: SharpeDecisionOptions): OosSharpeDecisions`
applies the same rule to a nonempty list of out-of-sample return windows.
The result contains `decisions` in input order, `total`, `passedCount`,
`undefinedCount` and `consistency = passedCount / total`. Constant windows
remain in the denominator. A malformed window raises an error.

```ts
const balanced = Array(22).fill([-0.01, -0.01, -0.01, 0.01, 0.01, 0.01]).flat();
const windows = [balanced, unit, unit.map(x => -x), [0, 0]];
const counts = oosSharpeDecisions(windows);
console.log(counts.passedCount, counts.undefinedCount, counts.consistency); // 1 1 0.25
console.log(oosSharpeDecisions(windows, { comparison: 'gte' }).passedCount); // 2
```

`oosAggregate` still summarizes precomputed ratios. Use raw windows when a
rounding difference could change the pass count.

### reverseStressTest

Find every mixture of two return histories whose expected shortfall (ES)
meets or exceeds a loss budget.

```ts
import { reverseStressTest } from 'nanuquant-ts';

const result = reverseStressTest([-0.04], [-0.10, ...Array(24).fill(0)], {
  horizon: 1, lossBudget: 0.085, confidence: 0.95,
});
console.log(result.interval?.map(w => (100 * w).toFixed(2))); // ['93.75', '99.31']
```

On their own, the histories have ES of 4% and about 8%. The worst 5%
of a mixture can include the 10% shock and some 4% losses. Only the
interior interval shown above reaches 8.5%.

`reverseStressTest(baseline: number[], stress: number[], options: ReverseStressOptions): ReverseStressResult`
forms [holding-period windows](#horizonrisk) separately in each chronological
return history. Each needs a complete window. Supply a positive integer
`horizon`, a finite nonnegative `lossBudget` and optionally `confidence`
strictly between 0 and 1 (default 0.95). The stress windows share mass
`w` equally and baseline windows share `1 - w` equally. This is a hypothetical
mix of scenarios. It does not estimate how often a crisis occurs.

| Result field | Meaning |
| --- | --- |
| `horizon`, `lossBudget`, `confidence` | Inputs in observations and decimal fractions |
| `baselineWindows`, `stressWindows`, `baselineSkipped`, `stressSkipped` | Complete and skipped overlapping windows in each history |
| `baselineEs`, `stressEs` | ES of each history alone, positive for losses |
| `interval`, `firstWeight` | Inclusive bounds and lower bound. Both are `null` if no weight qualifies. `[0, 1]` covers all weights. |
| `offsets`, `offsetRange` | Optional `StressOffset` rows and min/max of their available first weights. The range is `null` if there are none. |

Enable `offsets: true` to measure sensitivity to the alignment of
non-overlapping windows. Row `i` uses original starts `i, i + horizon, …`
in both histories, preserving gaps. Check each row's counts alongside
its estimates. When either group has no complete window, the row has
`reason: 'no_complete_windows'` and null estimates. A valid row with no
qualifying weights has `reason: null`.

The interval calculation compares exact ratios for the binary64 window
losses, confidence and budget. It rounds the bounds for output. The
separate ES summaries use the standard holding-period calculation.
Rounded ES values alone can be ambiguous at a boundary.

### horizonRisk

Estimate empirical expected shortfall for overlapping holding periods.

```typescript
import { horizonRisk } from 'nanuquant-ts';

const [two, daily] = horizonRisk([0.01, NaN, -0.25, 0.125, -0.125], {
  horizons: [2, 1], confidence: 0.95,
});
console.log(two.validWindows, two.skippedWindows); // 2 2
console.log(two.worstStart, two.worstEnd);         // 2 4
console.log(two.expectedShortfall);               // 0.15625
```

`horizonRisk(returns: number[], options: HorizonRiskOptions): HorizonRisk[]`
preserves the order of distinct positive integer horizons. Confidence defaults
to 0.95 and must lie strictly between 0 and 1. Windows containing NaN are
skipped in place. A return of −1 means total loss. Infinities, values below
−1 and unrepresentable products raise `MetricsError`. Any requested horizon
without a valid window raises `InsufficientDataError`.

| Fields | Meaning |
| --- | --- |
| `horizon`, `confidence` | Holding period in observations and tail confidence |
| `validWindows`, `skippedWindows` | Complete windows and windows crossing gaps |
| `expectedShortfall`, `cutoffLoss` | Mean tail loss and least severe included loss |
| `tailMass`, `tailCount` | Probability `1 - confidence` and equivalent number of windows, including fractional weight |
| `worstLoss`, `worstStart`, `worstEnd` | Largest loss and earliest zero-based half-open bounds in the supplied array |

Use `-r` for one period and `1 - product(1 + r)` otherwise. Gains have negative
loss. At 95% confidence, 243 valid windows contribute 12 full losses plus 15%
of the next loss. Ties share the required fraction proportionally. Overlapping
windows can contain the same shock. Existing daily CVaR functions are unchanged.

### pathSensitivity

Replay one hypothetical ordering of the same observations. Move a rebound
from position 25 to final position 225 and compare recovery times.

```typescript
import { pathSensitivity } from 'nanuquant-ts';

const returns = [
  ...Array(12).fill([-0.001, 0.0011]).flat(),
  -0.03, 0.032,
  ...Array(113).fill([0.0011, -0.001]).flat(),
];
const order = returns.map((_, i) => i);
const [rebound] = order.splice(25, 1);
order.splice(225, 0, rebound);
const result = pathSensitivity(returns, order, { horizons: [10] });
console.log(result.before.horizons[0].expectedShortfall); // ~0.00189580
console.log(result.after.horizons[0].expectedShortfall);  // ~0.02340942
console.log(result.changedMetrics);                   // []
console.log(result.before.deepest?.recoveryPeriods);  // 1
console.log(result.after.deepest?.recoveryPeriods);   // 201
```

`pathSensitivity(returns: number[], order: readonly number[], options?: HorizonRiskOptions): PathSensitivity`
takes a complete zero-based permutation. Position `j` takes
`returns[order[j]]`. Neither array changes. Supply at least four finite simple
returns above −1, without gaps. Use 252 periods per year, zero risk-free rate
and sample deviation. The profile uses 95% VaR confidence. Incompatible
settings, unresolvable wealth or nonfinite metrics raise `MetricsError`.
An all-gain series, for instance, has infinite profit factor. You can use
`drawdownDetails` for its episodes.

Each of `before` and `after` contains 24 daily `metrics`, `longestUnderwater`
and `deepest`. The latter is a `PathEpisode` when a drawdown exists. It has
signed `depth`, `peakIndex`, `troughIndex`, `recoveryIndex`, `recoveryPeriods`
and `open`. Choose the earliest deepest trough and the last preceding peak.
Indices belong to the respective path. A null peak index represents starting
wealth of 1. Count observations from the trough to the first recovery at or
above the peak. An open episode has null recovery index and duration.
The longest strictly underwater run includes any unfinished run.

Each summary has a `horizons` array, empty unless requested. Optional
`confidence` applies only to those rows. Bounds belong to the respective path.

`deltas` holds each daily after-minus-before difference. `changedMetrics` lists
fields in profile order where the absolute difference exceeds
`1e-12 + 1e-9 * Math.abs(before)`. This is a scenario comparison with no
probability assigned to the new ordering.

### pathPermutationDrawdown

```typescript
interface PathPermutationResult { pValue: number; maxDrawdown: number; nPermutations: number }
function pathPermutationDrawdown(
  growths: number[],
  lengths: number[],
  options?: { nPermutations?: number; seed?: number | bigint; periodsPerYear?: number }
): PathPermutationResult
```
Was the realised slice order unusually smooth? Shuffles the slice order (Fisher-Yates) and counts reorderings whose equity path draws down no deeper than the realised one. `maxDrawdown` is the realised path's, from a peak that starts at 1.0. Defaults: 1000 permutations, 252 periods/year.

### realityCheck, spaTest, romanoWolf

```typescript
interface MultipleTestOptions { nResamples?: number; blockLength?: number; seed?: number | bigint }
interface RealityCheckResult { pValue: number; statistic: number; nResamples: number; blockLength: number }
interface SpaResult { pValue: number; pLower: number; pUpper: number; statistic: number; nResamples: number; blockLength: number }
interface RomanoWolfResult { pValues: number[]; statistics: number[]; nResamples: number; blockLength: number }

function realityCheck(excessMatrix: number[][], options?: MultipleTestOptions): RealityCheckResult
function spaTest(excessMatrix: number[][], options?: MultipleTestOptions): SpaResult
function romanoWolf(excessMatrix: number[][], options?: MultipleTestOptions): RomanoWolfResult
```
Does any of several candidates beat a common benchmark? `excessMatrix` has one row per candidate: its per-period excess return over the benchmark, all on the same periods (periods where any row is NaN are dropped; at least 3 remain). One stationary bootstrap index set per resample is shared by every candidate, so their correlation survives. Default 1000 resamples; the default block length is the mean of each candidate's `optimalBlockLength`.

- `realityCheck`: White (2000). Statistic `max_k sqrt(n) mean_k`, not studentised and not floored at zero.
- `spaTest`: Hansen (2005). Studentised by the stationary-bootstrap long-run standard deviation `omega_k` and floored at zero. `pValue` is the consistent p-value (the one to report); `pLower` re-centres only candidates with a positive mean, `pUpper` every candidate. `pLower <= pValue <= pUpper`. Adding poor candidates leaves `pValue` nearly unchanged where `pUpper` and the Reality Check inflate.
- `romanoWolf`: Romano-Wolf stepdown adjusted p-values, in input order, with the same `omega_k`. Rejecting every candidate with `p <= alpha` controls the familywise error rate at `alpha`.

`spaTest` and `romanoWolf` throw `MetricsError` when a candidate's excess returns are constant.

### monteCarlo

```typescript
interface MonteCarloResult {
  finalReturns: number[];
  maxDrawdowns: number[];
  maxDrawdownDurations: number[];
  returnToVol: number[];
  bands: Record<string, number[]>;
  paths: number[][] | null;
  blockLength: number;
}
function monteCarlo(
  returns: number[],
  options?: { nSims?: number; horizon?: number; method?: ResampleMethod; blockLength?: number;
              seed?: number | bigint; percentiles?: number[]; periodsPerYear?: number; returnPaths?: boolean }
): MonteCarloResult
```
Bootstrap paths from historical returns. Each path compounds `wealth = cumprod(max(1 + r, 0))`, so -100% or worse is ruin and the path stays at -1. Drawdowns are measured from a peak that starts at 1.0; `returnToVol` is annualised compound return over annualised sample volatility (0 when the volatility is 0). `bands` holds `day` (0 to `horizon`) and one column per percentile, named like `p5` or `p2.5`, of the cumulative return across paths. Defaults: 10000 paths, horizon = number of returns, percentiles `[5, 25, 50, 75, 95]`, 252 periods/year; `paths` only with `returnPaths: true`. 10000 x 252 paths take about 0.3 s.

### monteCarloCalibration

```typescript
interface MonteCarloCalibration {
  windows: [number, number, number, number][];
  realized: number[];
  simulatedMedian: number[];
  pit: number[];
  blockLengths: number[];
  coverage50: number;
  coverage90: number;
  meanPit: number;
  ksStatistic: number;
}
function monteCarloCalibration(
  returns: number[],
  options: { train: number; test: number; step?: number; embargo?: number; mode?: 'rolling' | 'expanding';
             nSims?: number; method?: ResampleMethod; blockLength?: number; seed?: number | bigint }
): MonteCarloCalibration
```
Are the Monte Carlo bands honest? For each `walkForwardWindows` window, runs `monteCarlo` on the train slice with a horizon of the test length (seed `splitmix64(seed, w)` for window `w`) and places the realised test return, `prod(max(1 + r, 0)) - 1`, among the simulated final returns: `pit` is its mid-rank, `(below + 0.5 * equal) / nSims`. Calibrated simulations give PIT values near Uniform(0, 1): `meanPit` near 0.5, `coverage50` (realised inside simulated p25 to p75) near 0.5, `coverage90` (inside p5 to p95) near 0.9, and a small `ksStatistic` (Kolmogorov-Smirnov distance from uniform). A low mean PIT means the simulation was too optimistic; low coverage means the bands are too narrow. No p-value: overlapping windows make the PIT values dependent. NaN returns are dropped before windowing. Default 2000 paths per window. Throws `InsufficientDataError` when no window fits.

---

## Correlation Metrics

### correlation

```typescript
function correlation(x: number[], y: number[]): number
```
Pearson correlation coefficient (-1 to 1).

### covariance

```typescript
function covariance(x: number[], y: number[], ddof?: number): number
```
Sample covariance. Default ddof=1.

### downsideCorrelation

```typescript
function downsideCorrelation(
  returns1: number[],
  returns2: number[],
  options?: { threshold?: number }
): number
```
Correlation during periods when returns1 < threshold.

### upsideCorrelation

```typescript
function upsideCorrelation(
  returns1: number[],
  returns2: number[],
  options?: { threshold?: number }
): number
```
Correlation during periods when returns1 > threshold.

### rollingCorrelation

```typescript
function rollingCorrelation(
  x: number[],
  y: number[],
  windowSize?: number  // Default: 126
): number[]
```
Pearson correlation of each trailing window, positional like the [rolling metrics](#rolling-metrics): NaN for the first `windowSize - 1` values, for any window where either series has a missing value, and where either series is flat over the window. Series of different lengths throw `BenchmarkMismatchError`.

### drawdownCorrelation

```typescript
function drawdownCorrelation(returnsA: number[], returnsB: number[]): number
```
Correlation of the two drawdown series (`toDrawdownSeries` of each, on the rows where both are present): whether the two are under water at the same time and by proportionate amounts, which return correlation can miss. NaN for fewer than 2 rows or when either series is never in drawdown. Series of different lengths throw `BenchmarkMismatchError`.

---

## Distribution Metrics

### skewness

```typescript
function skewness(returns: number[]): number
```
Fisher-Pearson skewness with bias correction. Negative = left tail.

### kurtosis

```typescript
function kurtosis(returns: number[]): number
```
Excess kurtosis with Fisher bias correction. >0 = fat tails.

### expectedReturn

```typescript
function expectedReturn(returns: number[]): number
```
Expected return per period: the geometric mean (same as `geometricMean`).

### geometricMean

```typescript
function geometricMean(returns: number[]): number
```
Geometric mean return per period, computed in log space. Returns -1 after a total loss (a -100% period) and NaN when wealth goes negative.

### outlierWinRatio

```typescript
function outlierWinRatio(
  returns: number[],
  options?: { q?: number }
): number
```
QuantStats definition: the q-quantile of all returns / mean of non-negative returns. Default q=0.99. Returns 0 when there are no non-negative returns.

### outlierLossRatio

```typescript
function outlierLossRatio(
  returns: number[],
  options?: { q?: number }
): number
```
QuantStats definition: the q-quantile of all returns / mean of negative returns. Default q=0.01.

### outliers

```typescript
function outliers(
  returns: number[],
  options?: { q?: number }
): number[]
```
Returns above quantile threshold. Default q=0.95.

### removeOutliers

```typescript
function removeOutliers(
  returns: number[],
  options?: { q?: number }
): number[]
```
Returns with outliers removed. Default q=0.95.

### outliersIqr

```typescript
function outliersIqr(returns: number[]): number[]
function removeOutliersIqr(returns: number[]): number[]
```
`outliersIqr` returns the values outside the Tukey fences `[Q1 - 1.5 IQR, Q3 + 1.5 IQR]` (linear-interpolation quartiles); `removeOutliersIqr` returns the rest. Both keep input order, drop NaN, and give `[]` for empty input.

### linearRegression

```typescript
interface LinearFit { slope: number; intercept: number; rSquared: number }
function linearRegression(values: number[]): LinearFit
```
Least-squares line through `values` against their index `0, 1, ..., n - 1`. Missing values are skipped but keep their index. Fewer than 2 values gives `{ NaN, NaN, 0 }`; a flat series gives `rSquared = 0`.

### kde

```typescript
function kde(returns: number[], options?: { points?: number[]; bandwidth?: 'silverman' | number }): { points: number[]; density: number[] }
```
Gaussian kernel density `sum(phi((x - r_i) / h)) / (n h)`. Silverman's bandwidth (default) is `0.9 min(sd, IQR / 1.34) n^-0.2`, sd alone when the IQR is 0. The default grid is 512 points from `min - 3h` to `max + 3h`, as R's `density()`. Fewer than 2 returns or a flat series gives NaN density. A bandwidth that is not positive, or not `'silverman'`, throws `MetricsError`.

---

## Rolling Metrics

**Note:** Rolling metrics default to the config's `periodsPerYear` (252); pass `periodsPerYear: 365` to match QuantStats. Output is positional and has the input's length: a window containing a missing (NaN) value is NaN, and a series shorter than the window returns all NaN. Benchmark-relative rolling metrics treat a row as missing when either series is missing there.

### rollingVolatility

```typescript
function rollingVolatility(
  returns: number[],
  options?: {
    rollingPeriod?: number;    // Default: 126
    periodsPerYear?: number;   // Default: config (252)
    annualize?: boolean;       // Default: true
  }
): number[]
```

### rollingSharpe

```typescript
function rollingSharpe(
  returns: number[],
  options?: {
    riskFreeRate?: RiskFree;   // Default: 0 (rate or per-period series)
    rollingPeriod?: number;    // Default: 126
    periodsPerYear?: number;   // Default: config (252)
    annualize?: boolean;       // Default: true
  }
): number[]
```

### rollingSortino

```typescript
function rollingSortino(
  returns: number[],
  options?: {
    riskFreeRate?: RiskFree;   // Default: 0 (rate or per-period series)
    rollingPeriod?: number;    // Default: 126
    periodsPerYear?: number;   // Default: config (252)
    annualize?: boolean;       // Default: true
  }
): number[]
```

### rollingBeta

```typescript
function rollingBeta(
  returns: number[],
  benchmark: number[],
  options?: { rollingPeriod?: number }  // Default: 126
): number[]
```

### rollingGreeks

```typescript
function rollingGreeks(
  returns: number[],
  benchmark: number[],
  options?: {
    rollingPeriod?: number;    // Default: 126
    periodsPerYear?: number;   // Default: config (252)
  }
): RollingGreeks
```
Returns { alpha: number[], beta: number[] }.

### rollingCagr

```typescript
function rollingCagr(
  returns: number[],
  options?: {
    rollingPeriod?: number;    // Default: 126
    periodsPerYear?: number;   // Default: config (252)
  }
): number[]
```
`prod(1 + r)^(periodsPerYear / rollingPeriod) - 1` per window; -1 for a window holding a return of -100% or worse.

### rollingWinRate

```typescript
function rollingWinRate(
  returns: number[],
  options?: { rollingPeriod?: number; excludeZeros?: boolean }  // Default: 126
): number[]
```
Share of positive returns per window. Zero counts as a non-win by default. Set `excludeZeros: true` to leave flat periods out of the denominator.

### Rolling risk and expectancy

`rollingMaxDrawdown`, `rollingCalmar`, `rollingPayoffRatio` and `rollingExpectancy` take a returns array and an optional `{ rollingPeriod }` (default 126). Each returns one number per input period. Incomplete windows and windows containing gaps give NaN.

- Drawdown starts from unit capital in each window. Calmar divides annualized return by absolute maximum drawdown. It accepts `periodsPerYear` and `annualize` (default true).
- Payoff is mean win divided by absolute mean loss, or 0 if either side is absent. Expectancy multiplies payoff by the win rate and defaults to `excludeZeros: true`.
- `isMissing(value)` recognizes NaN, null and undefined.

### worstPeriods

```typescript
function worstPeriods(
  returns: number[],
  window: number,
  options?: { k?: number }  // Default: 5
): WorstPeriod[]

interface WorstPeriod {
  start: number;   // first position of the window in the input
  end: number;     // last position (inclusive)
  return: number;  // prod(1 + r) - 1 over the window
}
```
The `k` worst non-overlapping windows of `window` consecutive periods, worst first, e.g. `worstPeriods(returns, 63, { k: 3 })` for the worst quarters of daily returns. Positions are those of the input as given: a window holding a NaN is skipped, and one holding a return of -100% or worse is -1. Windows are taken greedily, worst first (the earlier end on a tie), skipping any that shares a period with one already taken. Fewer than `k` windows when fewer fit; `[]` when the series is shorter than `window`. `window` or `k` that is not a positive integer throws `MetricsError`. For every window's return (e.g. its percentiles), use `rollingCagr(returns, { rollingPeriod: w, periodsPerYear: w })`.

---

## Timeseries Functions

### Types

```typescript
interface HistogramBin {
  binStart: number;
  binEnd: number;
  binCenter: number;
  count: number;
  frequency: number;
  density?: number;
}

interface PeriodStats extends SummaryStats {  // see summaryStats; histogram only with distribution's bins option
  values: number[];
  outliers: number[];
}

interface DistributionResult {
  Daily?: PeriodStats;
  Weekly?: PeriodStats;
  Monthly?: PeriodStats;
  Quarterly?: PeriodStats;
  Yearly?: PeriodStats;
}

interface MonthlyReturnsMatrix {
  months: number[];
  years: number[];
  data: Map<string, number>;  // "year-month" → return
}

interface PeriodReturn {
  period: string;
  return: number;
  startDate?: Date;
  endDate?: Date;
}
```

### cumulativeReturns

```typescript
function cumulativeReturns(returns: number[]): number[]
```
Cumulative compounded returns. Positional: NaN where the input is NaN, and compounding carries on past the gap.

### equityCurve

```typescript
function equityCurve(returns: number[]): number[]
```
Alias for cumulativeReturns.

### logReturns

Both return conversions drop NaN by default. Set `preserveMissing: true` to keep gaps in place.

```typescript
function logReturns(returns: number[], options?: { preserveMissing?: boolean }): number[]
```
Convert simple returns to log returns: ln(1 + r).

### simpleReturns

```typescript
function simpleReturns(logRets: number[], options?: { preserveMissing?: boolean }): number[]
```
Convert log returns to simple returns: exp(r) - 1.

### histogram

```typescript
function histogram(
  returns: number[],
  options?: { bins?: number; density?: boolean; range?: [number, number] }
): HistogramBin[]
```
Generates a histogram for the distribution of returns. Default bins=50. With `range: [lo, hi]` the bins span that range (width `(hi - lo) / bins`, 1 when `hi == lo`), values outside fall into the end bins, non-finite values are skipped and every bin is returned; `bins` must be a positive integer and the range finite with `lo <= hi` (else `MetricsError`).

### summaryStats

```typescript
function summaryStats(values: number[], options?: { bins?: number }): SummaryStats

interface SummaryStats {
  mean: number;
  std: number;          // ddof=1, 0 below 2 values
  min: number;
  max: number;
  count: number;
  median: number;       // linear-interpolation quantiles (numpy's default)
  p5: number;
  p95: number;
  pctPositive: number;  // share of values strictly above 0
  skew: number;         // skewness(values); 0 below 3 values and when all values are equal
  kurtosis: number;     // excess kurtosis(values); 0 below 4 values and when all values are equal
  histogram?: HistogramBin[];  // only with bins: histogram(values, { bins }), [] with no values
}
```
Summary of a sample, NaN values dropped. With no values, `count` is 0 and every other number is 0. `bins` must be a positive integer (else `MetricsError`). `distribution` computes each period's stats with it.

**Dated functions** (`yearlyReturns`, `monthlyReturns`, `weeklyReturns`, `quarterlyReturns`, `distribution`, `periodReturns`, `monthlyReturnsMatrix`, `periodStats`, `trailingReturns`) throw if `returns` and `dates` differ in length, drop NaN returns together with their dates, and sort by date before grouping, so unsorted input gives the same result as sorted input. Each date falls in the period of its UTC calendar day: `new Date('2024-01-31')` is in January in every time zone.

The yearly, quarterly, monthly and weekly grouping functions, `distribution`, `monthlyReturnsMatrix` and `periodReturns` also accept `utc: false` to use the host’s local calendar. The default remains UTC.

### yearlyReturns

```typescript
function yearlyReturns(
  returns: number[],
  dates: Date[],
  options?: { compounded?: boolean }
): Map<string, number>
```
Map of year → yearly return. Default compounded=true.

### monthlyReturns

```typescript
function monthlyReturns(
  returns: number[],
  dates: Date[],
  options?: { compounded?: boolean }
): Map<string, number>
```
Map of "year-month" → monthly return.

### weeklyReturns

```typescript
function weeklyReturns(
  returns: number[],
  dates: Date[],
  options?: { compounded?: boolean }
): Map<string, number>
```
Map of "isoYear-week" → weekly return. Weeks are ISO weeks, keyed by ISO week-year (so 2024-12-30 falls in "2025-1").

### quarterlyReturns

```typescript
function quarterlyReturns(
  returns: number[],
  dates: Date[],
  options?: { compounded?: boolean }
): Map<string, number>
```
Map of "year-Q#" → quarterly return.

### distribution

```typescript
function distribution(
  returns: number[],
  dates: Date[],
  options?: { compounded?: boolean; bins?: number }
): DistributionResult
```
Statistics for Daily, Weekly, Monthly, Quarterly, Yearly (see `PeriodStats`). `skew` and `kurtosis` are the library's `skewness` and `kurtosis` (0 below 3 and 4 values, and for a period whose values are all equal). With `bins`, each period also carries `histogram`: `histogram(values, { bins })`; `bins` must be a positive integer (else `MetricsError`). To compare two series on the same bins, histogram both period value arrays over a shared `range`.

### periodReturns

```typescript
function periodReturns(
  returns: number[],
  dates: Date[],
  options?: { referenceDate?: Date; compounded?: boolean }
): { YTD: number; MTD: number; WTD: number; QTD: number }
```
Period-to-date returns.

### monthlyReturnsMatrix

```typescript
function monthlyReturnsMatrix(
  returns: number[],
  dates: Date[],
  options?: { compounded?: boolean }
): MonthlyReturnsMatrix
```
Matrix with months as rows, years as columns.

### periodStats

```typescript
function periodStats(returns: number[], dates: Date[]): PeriodStatsResult

interface PeriodStatsResult {
  expectedMonth: number;  expectedYear: number;   // geometric mean, prod(1 + r)^(1/n) - 1
  bestMonth: number;      worstMonth: number;
  bestYear: number;       worstYear: number;
  avgUpMonth: number;     avgDownMonth: number;   // mean of the rising / falling months
  monthWinRate: number;   // rising months / months with a non-zero return
  quarterWinRate: number; // rising quarters / all quarters
  yearWinRate: number;    // rising years / all years
  monthSkew: number;      // bias-corrected; NaN below 3 months or with no dispersion
  monthKurtosis: number;  // bias-corrected excess; NaN below 4 months or with no dispersion
}
```
Summarises calendar-month, quarter and year returns. Each return is compounded into the month, quarter and year of its date; partial first and last periods are kept. Statistics over no periods are 0.

### trailingReturns

```typescript
function trailingReturns(
  returns: number[],
  dates: Date[],
  options?: { asOf?: Date }
): TrailingReturns  // { mtd, ytd, m3, m6, y1, y3, y5, y10 }
```
Compounded returns over trailing calendar windows ending on the last date `end`. Each window compounds the returns dated strictly after its base date: mtd, the last day of the previous month; ytd, December 31 of the previous year; m3 / m6, `end` minus 3 / 6 months; y1 / y3 / y5 / y10, `end` minus 1 / 3 / 5 / 10 years. Shifting clamps to the month's last day (May 31 minus 3 months is Feb 29 in a leap year; Feb 29 minus 1 year is Feb 28). `y3`, `y5` and `y10` are annualised, `(1 + r)^(1/years) - 1`, and NaN when wealth ends below zero. A fixed window (m3 to y10) is NaN when the history starts after its base date; mtd and ytd are never NaN. All are NaN with no returns. `asOf` keeps only returns dated on or before that day.

---

## Indicators

Technical indicators on **prices** (not returns). A NaN, zero or negative price counts as missing. Output has the input's length, with NaN wherever a value is undefined; windowed indicators are NaN for any window touching a missing price. `period` must be a positive integer (else `MetricsError`). `percent: true` scales returns and drawdowns by 100. Indicator drawdowns are positive fractions below the high (unlike `toDrawdownSeries`, which is negative).

```typescript
function currentPrice(prices: number[]): number[]
function sma(prices: number[], period: number): number[]
function ema(prices: number[], period: number, options?: { adjust?: boolean; seed?: 'first' | 'sma' }): number[]  // adjust default false (recursive form); seed 'sma' starts from the mean of the first period prices
function rsi(prices: number[], period: number, options?: { seed?: 'zero' | 'first_change' | 'sma' }): number[]  // Wilder smoothing, 0-100; 'sma' gives the first value at bar period
function cumulativeReturn(prices: number[], period: number, options?: { percent?: boolean }): number[]
function windowMaxDrawdown(prices: number[], period: number, options?: { percent?: boolean }): number[]
function currentDrawdown(prices: number[], period?: number, options?: { percent?: boolean }): number[]  // no period = from all-time high
function stdDevReturn(prices: number[], period: number, options?: { percent?: boolean; annualize?: boolean; periodsPerYear?: number }): number[]
function movingAverageReturn(prices: number[], period: number, options?: { percent?: boolean }): number[]
function trendClarity(prices: number[], period: number): number[]  // R^2 of a line through the window, 0-1; period >= 3; NaN for a flat window
function bollingerBands(prices: number[], period?: number, k?: number): { middle: number[]; upper: number[]; lower: number[] }  // SMA ± k population std; defaults 20, 2
function macd(prices: number[], fast?: number, slow?: number, signal?: number): { line: number[]; signal: number[]; histogram: number[] }  // SMA-seeded EMAs; defaults 12, 26, 9
function ppo(prices: number[], fast?: number, slow?: number, signal?: number): { line: number[]; signal: number[]; histogram: number[] }   // line = (EMA_fast - EMA_slow) / EMA_slow * 100
function aroon(high: number[], low: number[], period?: number): { up: number[]; down: number[]; oscillator: number[] }  // last period + 1 bars; ties go to the latest bar; default 25
function momentum13612w(prices: number[], dates: Date[], options?: { percent?: boolean }): number[]  // 12 r1 + 4 r3 + 2 r6 + r12
function momentum13612u(prices: number[], dates: Date[], options?: { percent?: boolean }): number[]  // mean of r1, r3, r6, r12
function sma12Momentum(prices: number[], dates: Date[], options?: { percent?: boolean }): number[]   // 13 P0 / sum_{m=0..12} P_m - 1
```

For the momentum indicators `r_m = P_0 / P_m - 1`, where `P_m` is the price on the latest date on or before `m` calendar months earlier, by UTC calendar day with the time of day ignored (Mar 31 minus one month is Feb 28/29); NaN while the history is too short. `dates` must be sorted `Date` objects of the prices' length; a null or invalid date throws `MetricsError`, a non-`Date` throws `TypeError`.

## Stats Functions

### normPdf

```typescript
function normPdf(x: number): number
```
Standard normal PDF.

### normCdf

```typescript
function normCdf(x: number): number
```
Standard normal CDF via Cody's rational Chebyshev erfc (absolute error ~2×10^-16, full relative accuracy in the lower tail).

### normPpf

```typescript
function normPpf(p: number, mean?: number, std?: number): number
```
Normal quantile function (inverse CDF). Accuracy ~4.5×10^-4.

### normPpfAccurate

```typescript
function normPpfAccurate(p: number, mean?: number, std?: number): number
```
High-accuracy normal quantile: Acklam's algorithm refined by one Halley step on `normCdf` (matches scipy to ~1e-15).

---

## Transfer-Adjusted Returns

### twr

```typescript
interface TwrEntry {
  value: number;            // end-of-period account value
  transferAmount?: number;  // flow in that period: + deposit, - withdrawal
}

function twr(entries: TwrEntry[]): number
```
Time-Weighted Return: `prod_t (V_t - F_t) / V_{t-1} - 1`, so deposits and withdrawals do not count as performance. A missing (NaN or infinite) value is bridged: the sub-period runs from the last valid value to the next one, and the flows in between count against it. A missing transfer (undefined or NaN) is 0; an infinite transfer throws `MetricsError`. Returns 0 for fewer than 2 entries or a first value that is not positive and finite; -1 when the account is wiped out (a later period with no capital adds nothing); NaN for a negative value or flows that do not fit the values (a negative growth factor).

### twrWithDiagnostics

`twrWithDiagnostics(entries)` returns `{ value, diagnostics }`. Inspect `diagnostics.quality` (`exact`, `degraded` or `insufficient`), `validPeriods`, `totalPeriods` and `skippedPeriods`. Each skip records its index, reason, denominator, value and transfer. This estimate skips invalid periods and nonpositive flow-adjusted ending values. It can differ from `twr` on gaps, invalid flows or a total loss.

### mwr

```typescript
interface MwrCashFlow {
  date: Date;
  amount: number;  // negative = money in (investment), positive = money out (withdrawal, final value)
}

interface MwrOptions {
  maxIterations?: number;  // Default: 100
  tolerance?: number;      // Default: 1e-10, on the rate relative to 1 + |r|
}

function mwr(cashFlows: MwrCashFlow[], options?: MwrOptions): number
```
Money-Weighted Return: the annualised internal rate of return, with years of 365.25 days measured from the first flow. Flows on the same instant are merged. Every root is found: the NPV is scanned on a fixed rate grid, and intervals that could hide a pair of roots are split at the roots of the NPV's derivatives (Descartes' rule of signs and Rolle's theorem), then each sign change is solved by safeguarded Newton-Raphson. With several IRRs the one nearest 10% is returned. With none it falls back to the Modified Dietz return over the span, annualised (-1 for a total loss, NaN when nothing was invested). Returns 0 for fewer than 2 flows, or when the flows cancel on every date; for flows all on one date, `received / invested - 1`. A non-finite amount throws `MetricsError`, an invalid date `TypeError`.

### modifiedDietz / simpleDietz

```typescript
function modifiedDietz(
  startValue: number,
  endValue: number,
  flows: number[],      // + deposit, - withdrawal
  flowDays: number[],   // day of each flow from the period start, in [0, periodDays]
  periodDays: number    // > 0
): number
function simpleDietz(startValue: number, endValue: number, flows: number[]): number
```
Modified Dietz: `(EMV - BMV - sum F) / (BMV + sum w_i F_i)` with `w_i = (periodDays - flowDays_i) / periodDays`, the share of the period each flow was invested. Simple Dietz weights every flow 0.5. NaN when the average capital is not positive. Non-finite values, mismatched lengths, `periodDays <= 0` or a flow day outside `[0, periodDays]` throw `MetricsError`.

```typescript
modifiedDietz(1000, 1250, [100, -50], [10, 20], 30); // 0.1904...
simpleDietz(1000, 1250, [100, -50]);                // 0.1951...
```

### annualize

```typescript
function annualize(totalReturn: number, days: number, daysPerYear?: number /* 365.25 */): number
```
`(1 + R)^(daysPerYear / days) - 1`, computed as `expm1(log1p(R) * daysPerYear / days)`. A total return at or below -1 gives -1. Non-positive `days` or `daysPerYear` throws `MetricsError`.

---

## Portfolio Optimization

### Matrix Operations

```typescript
function matCreate(rows: number, cols: number, fill?: number): number[][]
function matIdentity(n: number): number[][]
function matDiag(values: number[]): number[][]
function matGetDiag(m: number[][]): number[]
function matTrace(m: number[][]): number
function matTranspose(m: number[][]): number[][]
function matScale(m: number[][], scalar: number): number[][]
function matAdd(a: number[][], b: number[][]): number[][]
function matMultiply(a: number[][], b: number[][]): number[][]
function cholesky(m: number[][]): number[][]
function choleskySolve(L: number[][], b: number[]): number[]
function matInverse(m: number[][]): number[][]
```
Lightweight matrix utilities. Cholesky includes auto-ridge for numerical stability. Designed for n <= 20.

### Covariance Estimation

```typescript
interface CovarianceResult {
  matrix: number[][];             // per period
  correlationMatrix: number[][];  // a zero-volatility asset: 0 off-diagonal, 1 on it
  volatilities: number[];         // annualised, sqrt(cov_ii * periodsPerYear)
  shrinkageIntensity: number;     // 0 for EWMA
}

function sampleCovMatrix(returnSeries: number[][]): number[][]
function shrinkCovMatrix(
  returnSeries: number[][],
  target?: 'diagonal' | 'constant_correlation',  // Default: 'diagonal'
  periodsPerYear?: number,  // 252
  ddof?: 0 | 1  // 1
): CovarianceResult
function ewmaCovMatrix(returnSeries: number[][], halfLife?: number /* 63 */, periodsPerYear?: number /* 252 */): CovarianceResult
```
`returnSeries[i]` holds asset i's returns, all the same length. A period where any asset is NaN is dropped for every asset (never zero-filled); fewer than 2 complete periods, or series of different lengths, throw `MetricsError`.
- `sampleCovMatrix` - sample covariance, ddof 1.
- `shrinkCovMatrix` - Ledoit-Wolf shrinkage `delta F + (1 - delta) S` toward the diagonal of sample variances, or toward the constant-correlation target (sample variances, every correlation set to the average), with `delta = clip((pi - rho) / (gamma T), 0, 1)` from the papers' 1/T moments (Ledoit & Wolf 2003, 2004; the constant-correlation `rho` includes the Appendix B theta terms). By default the matrix is scaled by T/(T-1), so its diagonal is the ddof-1 variance. A target equal to the sample up to rounding (`gamma <= 1e-20 ||S||^2`, e.g. constant correlation with two assets) gives `delta = 1`. Pass `ddof: 0` as the fourth argument (e.g. `shrinkCovMatrix(rows, "constant_correlation", 252, 0)`) to use the unscaled population estimate. An unknown target throws `MetricsError`.
- `ewmaCovMatrix` - exponentially weighted, zero mean (RiskMetrics): weights `lambda^(T-1-t)`, `lambda = exp(-ln 2 / halfLife)`. A `halfLife` that is not positive throws `MetricsError`.

### Allocation Methods

```typescript
function equalWeight(n: number): number[]
function inverseVolatility(volatilities: number[]): number[]
function riskParity(covMatrix: number[][], maxIter?: number, tol?: number, warnings?: string[]): number[]
function hrp(returnSeries: number[][], precomputedCov?: number[][]): number[]
```
- `equalWeight` - 1/N allocation; empty for `n = 0`, `MetricsError` for `n < 0`
- `inverseVolatility` - Weight inversely proportional to volatility; an asset with zero, negative, NaN or infinite volatility gets 0; equal weights when no asset has a positive finite one
- `riskParity` - Iterative fixed-point solve for equal risk contribution on a covariance matrix (defaults `maxIter = 100`, `tol = 1e-8`); a note is pushed to `warnings` when it does not converge
- `hrp` - Hierarchical Risk Parity using Ward linkage clustering, from one return series per asset; pass `precomputedCov` to reuse a covariance matrix

### Cash-aware HRP and tilts

`cashAwareHrp(rows, covariance?, periodsPerYear = 252, cashVolThreshold = 0.01)` weights clusters by inverse variance after removing sleeves below the annualized volatility threshold. If all sleeves qualify as cash, weights are equal. Use `cashSleeveMask(covariance, periodsPerYear, threshold?)` to inspect the mask. The default cutoff is `HRP_CASH_VOL_THRESHOLD`.

One- and two-argument `hrp` calls retain v3 weighting. Supplying a third or fourth argument selects cash-aware HRP, as does setting `periodsPerYear` or `cashVolThreshold` for the pipeline's HRP method. All four new allocation methods use cash-aware HRP as their baseline.

- `ewmaWinRate(returns, halfLife)` and `ewmaPayoffRatio(returns, halfLife)` feed `winRateRecencyWeights(rows, { baseline, halfLife, tiltStrength, temperature })`.
- `sharpeTiltWeights`, `sortinoTiltWeights` and `calmarTiltWeights` accept rows and options with `baseline`, optional `mode`, `backtestReturns`, `minLiveHistory`, `periodsPerYear`, `tiltStrength`, `temperature` and `cashSleeves`. They return weights, fallback and exclusion flags, and a degeneracy indicator.
- `tiltAllocate(scores, { baseline, tiltStrength, ...options })` blends baseline weights with softmax weights from custom scores. Strength 0 keeps the baseline, and 1 selects the full tilt.

### Rebalance Pipeline

```typescript
interface PipelineConfig {
  allocationMethod: 'equal_weight' | 'inverse_volatility' | 'risk_parity' | 'hrp' | 'custom'
    | 'win_rate_recency' | 'sharpe_tilt' | 'sortino_tilt' | 'calmar_tilt';
  covarianceDdof?: 0 | 1;
  tiltMode?: 'live' | 'delta' | 'ratio';
  tiltStrength?: number; tiltTemperature?: number; tiltLookbackDays?: number;
  winRateHalfLife?: number; winRateTiltStrength?: number; winRateTemperature?: number;
  minLiveHistory?: number; periodsPerYear?: number; cashVolThreshold?: number;
  covarianceMethod: 'sample' | 'ledoit_wolf' | 'ewma';
  ewmaHalfLife: number;
  minWeight: number;
  maxWeight: number;
  driftThreshold: number;
}
// DEFAULT_PIPELINE_CONFIG: inverse_volatility, ledoit_wolf, half-life 63, weights in [0.02, 0.6], drift 0.05

interface PipelineData {
  returnSeries: number[][];  // returnSeries[i]: strategy i's returns over the lookback window
  currentWeights: number[];  // for the drift gate
  backtestReturns?: number[][];
  targetWeights?: number[];  // for 'custom'
}

interface PipelineResult {
  baseWeights: number[];
  finalWeights: number[];
  shouldRebalance: boolean;
  maxDrift: number;
  warnings: string[];
}

function computeRebalanceWeights(config: PipelineConfig, data: PipelineData): PipelineResult
function renormalize(weights: number[]): number[]
```
3-step pipeline: (1) Allocate base weights, (2) Constrain to min/max bounds, (3) Gate rebalance by drift threshold.

### Backtest

```typescript
interface RebalanceBacktestConfig extends PipelineConfig {
  lookbackDays: number;
  rebalanceFrequency: 'weekly' | 'monthly' | 'quarterly' | 'semiannual' | 'annual';
  transactionCostBps: number;
  initialCapital: number;
  backtestReturns?: number[][];
  targetWeights?: number[];  // for 'custom'
}

interface RebalanceBacktestResult {
  portfolioCurve: number[];
  portfolioReturns: number[];
  sharpe: number;
  calmar: number;
  maxDrawdown: number;
  totalReturn: number;
  annualizedReturn: number;
  volatility: number;
  rebalanceCount: number;
  totalTurnover: number;
  totalCost: number;
  weightHistory: { day: number; weights: number[] }[];
  rebalanceEvents: RebalanceEvent[];
  buyAndHoldCurve: number[];
  buyAndHoldMetrics: CurveMetrics;
  lastPipelineDetail: PipelineDetail | null;
  warnings: string[];
  warmUpDays: number;  // days excluded from the curve; weightHistory and rebalanceEvents use absolute days
}

function runRebalanceBacktest(
  config: RebalanceBacktestConfig,
  strategyReturns: number[][],  // strategyReturns[i][t]: strategy i, day t
  backtestReturns?: number[][]
): RebalanceBacktestResult
```
Walk-forward rebalance backtester. No look-ahead bias. Tracks transaction costs, rebalance events, and provides buy-and-hold baseline.

Use `tiltMode: "live"` (default) for scores from observed returns. For `"delta"` or `"ratio"`, pass a baseline matrix with the same strategies and dates as the third argument. The pipeline compares each score with its baseline by subtraction or division. Inspect `usedAbsoluteFallback` for short histories and `excludedByBacktestSign` for near-zero or negative ratio denominators.

### Efficient frontier and walk-forward testing

```typescript
const frontier = generateEfficientFrontier(rows, optimizer, {
  riskAxis: "volatility", nPoints: 25, minWeight: 0, maxWeight: 1,
});
const target = optimizeAtTargetRisk(rows, optimizer, 0.15);
const oos = runWalkForward(rows, ({ trainReturns }) => cashAwareHrp(trainReturns), {
  trainDays: 252, testDays: 21,
});
```

`rows` has one return series per asset. `optimizer` is an `OptimizerConfig`. The frontier uses complete periods and buy-and-hold returns. Only annualized volatility is supported as a risk axis. Target volatility is a penalty in the objective, so inspect achieved volatility in the metrics. The frontier also reports the minimum-volatility, maximum-return and maximum-Sharpe indices and an equal-weight reference.

`runWalkForward` passes each training slice to the allocator and holds its weights over the next test slice. It returns window metrics, stitched test returns and equity, in-sample and out-of-sample metrics, and overfitting flags. `minTrainDays` defaults to 252. `stepDays` defaults to `testDays`. Shorter steps repeat overlapping observations in the stitched series.

### Cash overlay and signals

`correlationOrNull(x, y)` returns null for insufficient paired data or zero variance. `correlationExcess(rows, options)` measures how far mean pairwise EWMA correlation exceeds its trailing median. `correlationExcessSeries` computes the signal at each index using only earlier periods. Options are `window`, `lambda` and `baselineDays`.

```typescript
const signals = {
  correlationExcess: correlationExcess(rows).value,
  sharpeDecay: sharpeDecay(bookReturns).value,
  breadthCollapse: breadthCollapse(rows).value,
  drawdownBrake: drawdownBrake(equity).value,
};
const decision = cashOverlay(signals, { profile: "moderate", maxCash: 0.85 });
const schedule = [{ dayIndex: 0, weights: startingWeights }];
const replay = cashOverlayBacktest(rows, startingWeights, schedule, "moderate");
const profiles = runMultiProfileBacktest(rows, startingWeights, schedule);
```

`cashOverlay` returns the cash fraction, trigger and composite signal. `CASH_OVERLAY_PROFILES` defines conservative, moderate and aggressive multipliers. Replay compares equity with and without the overlay and reports drag, drawdown, trigger counts and time in cash. The schedule determines holdings. The second argument is retained for compatibility and is ignored, so include a day-zero entry to start invested.

`counterfactualEquity(rows, history, { dates })` reconstructs fully invested equity from dated `{ date, weights }` entries. Without dates, entry index determines activation day.

### Optimizer

```typescript
type OptimizationObjective =
  | 'max_return' | 'max_sharpe' | 'min_drawdown' | 'min_volatility' | 'max_calmar'
  | 'max_smart_sharpe' | 'max_smart_sortino' | 'max_serenity'
  | 'min_avg_drawdown' | 'min_ulcer' | 'min_drawdown_days';

const OBJECTIVE_LABELS: Record<OptimizationObjective, string>;
function objectiveScore(objective: OptimizationObjective, portfolioReturns: number[]): number

interface OptimizerConfig {
  maxIterations: number;  // default 500
  tolerance: number;      // default 1e-8
  initialStep: number;    // default 0.05
  restarts: number;       // default 4
  seed?: number;          // deterministic restarts
}

interface OptimizeWeightsResult {
  weights: number[];
  objectiveValue: number;
  converged: boolean;
  iterations: number;
  nanCount: number;
}

function optimizeWeights(
  objectiveFn: (weights: number[]) => number, // lower is better
  n: number,
  constraints: { minWeight: number; maxWeight: number },
  config?: Partial<OptimizerConfig>,
): OptimizeWeightsResult
```
Nelder-Mead simplex optimizer with softmax weight transform. Zero external dependencies, deterministic PRNG seeding.

`objectiveScore` turns a portfolio's returns into a lower-is-better score, so that `optimizeWeights(w => objectiveScore(obj, portfolioReturnsFor(w)), n, bounds)` optimises any objective. `max_*` objectives negate the metric (`cagr`, `sharpe`, `calmar`, `smartSharpe`, `smartSortino`, `serenityIndex`); `min_drawdown` and `min_avg_drawdown` use the depth of `maxDrawdown` and of `drawdownStats().avgDd`; `min_volatility`, `min_ulcer` and `min_drawdown_days` use `volatility`, `ulcerIndex` and `drawdownStats().longestDdDays` as they are. Metric defaults apply (risk-free 0, 252 periods per year). The score is never NaN: a NaN metric scores `1e12`, and every score is clamped to `[-1e12, 1e12]` (an infinite serenity index, with no drawdown and a positive return, scores `-1e12`). A ratio objective is only as stable as its metric near zero volatility: a constant series whose std is exactly 0 has a Sharpe of 0, but one with float residue (std ~1e-17) has a huge Sharpe and scores near the best, so `max_sharpe`, `max_calmar`, `max_smart_sharpe` and `max_smart_sortino` can favour a near-cash portfolio; set `minWeight` or use a `min_*` objective when cash is an option. `min_drawdown_days` is an integer count, so the optimiser sees plateaus.

### Plateau Sweep

```typescript
interface PlateauSweepConfig {
  methods: PipelineConfig['allocationMethod'][];
  lookbacks: number[];
  frequencies: RebalanceBacktestConfig['rebalanceFrequency'][];
  maxWeights: number[];
  driftThresholds: number[];
  ewmaHalfLifes: number[];         // risk parity, HRP and tilts
  transactionCosts?: number[];     // bps, default [5]
  maxGridPoints?: number;          // default 2000
  gridMode?: 'legacy' | 'sample';
  covarianceDdof?: 0 | 1;
  tiltMode?: 'live' | 'delta' | 'ratio';
  cashVolThreshold?: number; periodsPerYear?: number;
  maxDrawdownLimit?: number;
  covarianceMethod?: PipelineConfig['covarianceMethod']; // default 'ledoit_wolf'
  minWeight?: number;              // default 0.02
  initialCapital?: number;         // default 100000
}

interface GridPoint {
  params: Record<string, string | number | boolean>;
  sharpe: number;
  maxDD: number;
  calmar: number;
  totalReturn: number;
}

interface PlateauAnalysis {
  failures?: GridFailure[];
  totalGridPoints?: number;
  sampled?: boolean;
  grid: GridPoint[];
  bestPoint: GridPoint;
  robustnessScore: number;
  plateauWidth: number;
  smoothness: number;
  worstCaseRatio: number;
  baselineBeatRate: number;
  sensitivityByDimension: Record<string, number>;
}

function generateGrid(sweep: PlateauSweepConfig): RebalanceBacktestConfig[]
function runPlateauSweep(sweep: PlateauSweepConfig, strategyReturns: number[][], backtestReturns?: number[][]): Required<PlateauAnalysis>
```
Parameter grid search across allocation methods. Picks the best Sharpe among points with a max drawdown better than -25% (all points if none qualify), computes robustness metrics (plateau width, smoothness, worst-case ratio).

Set `maxDrawdownLimit` to change the cutoff. The default grid keeps v3 ordering and truncation. Set `gridMode: "sample"` for reproducible sampling across methods and to vary half-lives only for EWMA covariance. Results include `totalGridPoints`, `sampled` and `failures` with the parameters and reason for each failed point.

### Trust Haircut

```typescript
type TrustBandPreset = 'lenient' | 'default' | 'strict';

interface TrustHaircutResult {
  liveReturn: number;       // compounded
  backtestReturn: number;   // compounded
  deviation: number;        // |liveReturn - backtestReturn|
  trustMultiplier: number;  // 0 to 1
}

function computeTrustMultiplier(
  liveReturns: number[],
  backtestReturns: number[],
  preset?: TrustBandPreset  // default 'default'
): TrustHaircutResult

function interpolateBands(deviation: number, bands: TrustBand[]): number
```
Computes trust multiplier from live vs backtest return deviation. Uses absolute deviation (both over/underperformance reduce trust). 30-day minimum for activation.

### Correlation Reducer

```typescript
type CorrelationTierSet = 'lenient' | 'default' | 'strict';

interface CorrelationReducerResult {
  pairs: PairCorrelationResult[];
  corrMultipliers: number[];       // per-strategy, floor 0.10
}

function computeCorrelationMultipliers(
  returnSeries: number[][],
  tierSet?: CorrelationTierSet,    // default 'default'
  rollingWindow?: number           // default 63
): CorrelationReducerResult
```
Pairwise correlation analysis with penalty tiers. Computes static/downside correlation, rolling trends, and produces per-strategy multipliers with 0.10 floor.

### Concentration and Turnover

```typescript
function hhi(weights: number[]): number                 // sum(w^2); 0 for no weights; NaN propagates
function effectiveHoldings(weights: number[]): number   // 1 / hhi; NaN when hhi is 0
function turnover(newWeights: number[], oldWeights: number[]): number  // 0.5 * sum(|new - old|)
```
Weights are used as given (not renormalised; shorts count by their square). `turnover` throws `MetricsError` when the vectors differ in length.

### churn

```typescript
function churn(weights: number[][], assetReturns: number[][]): number[]
```
One-way turnover per period between the target weights and the weights the previous period's targets drifted to, cash included. Rows are periods, columns assets; `weights[t]` are the weights held over period `t + 1` and `assetReturns[t]` the returns of period `t`. Period `t` is `0.5 * (sum_i |w_t,i - d_t,i| + |c_t - c^d_t|)` with drifted weights `d_t,i = w_{t-1,i} (1 + r_t,i) / (1 + sum_j w_{t-1,j} r_t,j)` and cash `1 - sum(w)`. Period 0 is 0 (NaN if its weights are missing); a period whose own or previous weights, or returns, are not all finite, or whose portfolio value falls to 0 or below, is NaN. Shapes that differ throw `MetricsError`.

## Seasonal adjustment, exponential volatility, and event studies

These functions are available in both NanuQuant libraries.

| TypeScript | Python | Calculation |
|---|---|---|
| `seasonallyAdjusted` | `seasonally_adjusted` | Removes the repeating seasonal component |
| `trend` | `trend` | Centered moving-average trend |
| `winsorize` | `winsorize` | Clips at the sample mean ± a multiple of the sample standard deviation |
| `exponentialVolatility` | `exponential_volatility` | Annualized sample volatility of simple price returns, in percent |
| `exponentialSpreadVolatility` | `exponential_spread_volatility` | Annualized sample volatility of consecutive spread changes, in the original spread units |
| `eventStudy` | `event_study` | Abnormal returns and their cumulative sum in observation windows around events |

```ts
seasonallyAdjusted(monthlySales, { dates: monthDates, frequency: 'year', method: 'multiplicative' });
trend(monthlySales, { period: 12 });
winsorize(returns, 2.5);
exponentialVolatility(prices, { beta: 0.75, periodsPerYear: 252 });
exponentialSpreadVolatility(spreads);
eventStudy(returns, dates, announcementDates, { benchmark: benchmarkReturns, before: 5, after: 10 });
```

- **Seasonal decomposition** uses a centered moving average with half-weighted endpoints for even periods. It requires finite data and at least two full cycles. The multiplicative model requires positive values. Both functions return `NaN` at the edges and use future observations. Supply a period of at least two observations or pass dates and a cycle frequency. Dates must be strictly increasing on the UTC calendar. Inference supports daily and weekday data (weekly cycles of 7 and 5), weekly observations (month/quarter/year cycles of 4/13/52), monthly observations (quarter/year cycles of 3/12), and quarterly observations (year cycles of 4). Daily grids use 30/91/365 for month/quarter/year cycles. Daily gaps of up to seven days between observations are forward-filled for inference. Output positions always follow the original rows.
- **Winsorization** uses the full sample and preserves order, length, and missing positions. Fewer than two observations leave values unchanged.
- **Exponential volatility** defaults to `beta: 0.75` and `periodsPerYear: 252`. Both functions use recursive weights and a sample variance correction. Missing levels leave a gap in the changes, age the weights, and carry the last estimate. Price volatility treats non-positive prices as missing. Two valid changes are required for the first estimate, and `beta: 0` leaves it undefined.
- **Event windows** count observations before and after the nearest in-range UTC date for plain date inputs (14 each by default). Ties use the earlier observation, windows clip at the data boundaries, and duplicate event days are combined. The benchmark is optional and defaults to zero expected return. Results contain `eventDate`, `matchedDate`, `date`, `offset`, `abnormalReturn`, and `cumulativeAbnormalReturn`. The cumulative sum starts at the first row of each window and becomes `NaN` for the rest of that window after any missing return.

### Event calendars

`fomcCalendar()` includes published Federal Reserve policy statements from 2006 onward. Multi-day meetings use the statement date. Historical statements without a published time use same-day alignment. [Federal Reserve historical archive](https://www.federalreserve.gov/monetarypolicy/fomc_historical_year.htm)

`earningsCalendar()` covers the Magnificent Seven from 2010 or their first public releases. Pass `AAPL`, `AMZN`, `GOOGL`, `META`, `MSFT`, `NVDA`, or `TSLA`. `GOOG` resolves to Alphabet's `GOOGL` calendar. Both calendars accept inclusive `start` and `end` bounds. Earnings history matches quarterly filings with their SEC results releases. Issuer releases supply dates where the filing time differs. For other SEC-derived rows, the acceptance time in U.S. Eastern time is used as a proxy for release timing. [SEC EDGAR Submissions API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)

```ts
import { earningsCalendar, eventStudy, fetchEventCalendar, fomcCalendar } from 'nanuquant-ts';

const fed = eventStudy(returns, dates, fomcCalendar(), { before: 2, after: 5 });
const earnings = eventStudy(returns, dates, earningsCalendar({ symbols: ['AAPL', 'NVDA'] }), {
  benchmark: benchmarkReturns,
  before: 2,
  after: 5,
});

const custom = eventStudy(returns, dates, {
  events: [{ date: new Date('2026-11-02'), label: 'Earnings release', symbol: 'AAPL', afterClose: true }],
});
```

Calendar studies use daily close-to-close observations. Encode the market's release day as a UTC calendar date. Day zero is the first observation on or after the release day, or strictly after it for an after-close release. An event outside the observation range or without an eligible observation is skipped. Separate events on the same date keep separate windows. Passing plain dates continues to use nearest-date matching.

Supply one close-to-close return per date, in strictly increasing date order. Align the optional `benchmark` series to the same dates before calling the study. Abnormal return is the input return minus the benchmark return. `cumulativeAbnormalReturn` adds those differences from the first observation in each window. Set `before: 0` to start the cumulative calculation at day zero. A missing input or benchmark return leaves the rest of that window’s cumulative return as `NaN`.

Calendar rows also contain `eventLabel`, `eventSymbol`, `eventAfterClose`, and `eventSourceUrl`. Use an `EventCalendar` with your own records for other tickers or markets.

The bundled calendar works offline. The Python repository publishes the shared snapshot from a workflow scheduled at 11:19 UTC each day. Fetch it once per analysis and pass it to either selector to use the latest published calendar without upgrading the package.

```ts
const snapshot = await fetchEventCalendar();
const latestBigTech = earningsCalendar({ symbols: ['AMZN', 'GOOGL', 'META'], snapshot });
const latestFed = fomcCalendar({ snapshot });
```

The feed tracks confirmed releases. Earnings can arrive with a delay from EDGAR and the refresh schedule. If the fetch fails, `fetchEventCalendar()` raises an error. For a repeatable backtest, use the bundled snapshot or keep the exact snapshot used for the analysis.
