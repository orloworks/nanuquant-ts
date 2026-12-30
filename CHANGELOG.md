# Changelog

## Unreleased

- Added `strategyReplay` for strategies that react to their own equity,
  trades and past market data. Compare reruns with fixed decisions under
  delayed fills, leg-specific partial fills and higher execution costs.
- Added `strategyFragilityReport` for signed, rebalanced strategies and
  realized net returns. Test fill costs, execution delay, winning bars,
  drawdown duration and historical loss budgets across horizons.
- Added a [source-only scenario experiment](experiments/README.md) to replay
  model proposals and compare them with bounded search under shared limits.
- Added `counterexampleSearch` to find longer underwater spells by delaying
  one return within a budget. It checks all 24 daily metrics and returns
  search counts, the winning permutation and a verified replay.
- Added `sharpeDecision` for exact zero-rate Sharpe comparisons and
  `oosSharpeDecisions` for counting passes and undefined windows from returns.
- Added `reverseStressTest(baseline, stress, { horizon: 10, lossBudget: 0.05 })`
  to find all mixture weights where expected shortfall reaches the budget.
  Set `offsets: true` to check non-overlapping windows.
- Added `horizonRisk(returns, { horizons: [1, 5, 10, 21] })` for empirical
  expected shortfall with fractional cutoff weights and original window positions.
  Pass the options to `pathSensitivity` for rows before and after replay.
- Added `pathSensitivity(returns, order)` to compare the 24 daily metrics, deepest
  drawdown and longest underwater run before and after a supplied reordering.

## 3.2.0 - 2026-12-21

- Added seasonal adjustment and trend with additive and multiplicative models,
  explicit periods, and date-based period inference.
- Added row-preserving winsorization and annualized exponential volatility for
  price returns and spread changes.
- Added benchmark-relative event studies with cumulative abnormal returns, custom
  events, and after-close alignment for daily observations.
- Bundled FOMC statements from 2006 and Magnificent Seven earnings from 2010 or
  their first public releases. `fetchEventCalendar` reads the nightly snapshot
  published by the Python repository. Bundled calendars work offline.

## 3.1.0 - 2026-12-19

- Ported the allocation tilts, cash-aware HRP, cash overlay and backtests, volatility frontier, and walk-forward allocator from Trade Conductor. Added deterministic plateau sampling, drawdown limits, and per-point errors.
- Added correlation and risk signals, rolling drawdown, Calmar, payoff and expectancy, return-based current drawdown, and TWR diagnostics.
- Existing v3 calls keep their defaults. Relative tilts can now use a third, aligned baseline matrix in rebalance backtests and plateau sweeps. Local calendar grouping, open drawdown duration, position-preserving return conversions, and population covariance scaling are opt-in.

## 3.0.0 - 2026-12-19

Breaking: removes an argument and config fields that nothing read. Code that did not pass them is unaffected; TypeScript code that passed them now fails to compile, and plain JavaScript callers have them ignored as before.

### Removed
- `MetricsConfig` fields `frequency`, `varConfidence` and `rollingWindow` (deprecated in 2.11.0), from the class and from `MetricsConfigOptions`. No function read them: pass the value to the function (`varMetric(returns, { confidence })`, a rolling function's `window`). `FrequencyType`, `VAR_SIGMA_MAP` and `ROLLING_WINDOW_DAYS` stay.
- The ignored third argument, `backtestReturns`, of `runRebalanceBacktest` and `runPlateauSweep`. Migration: drop it. `runRebalanceBacktest(config, strategyReturns, backtestReturns)` becomes `runRebalanceBacktest(config, strategyReturns)`; the same for `runPlateauSweep(sweep, strategyReturns)`.

### Added
- Exported: `alignPair` (the paired-row alignment the paired metrics use), `outliersIqr` and `removeOutliersIqr` (the values outside, and inside, the Tukey fences `Q1 - 1.5 IQR`, `Q3 + 1.5 IQR`) and the `MetricsConfigOptions` type.

### Fixed
- README and API.md portfolio docs now show the real signatures and types: `riskParity`, `hrp`, `computeRebalanceWeights`, `PipelineConfig`/`PipelineData`/`PipelineResult`, `RebalanceBacktestConfig`/`Result`, `OptimizerConfig`, `PlateauSweepConfig`/`PlateauAnalysis`/`GridPoint`, `computeTrustMultiplier` and `computeCorrelationMultipliers`.

## 2.11.0 - 2026-12-18

Matches Python nanuquant 0.15.0: the same windows, draws and PIT values.

### Added
- `monteCarloCalibration(returns, { train, test, step, embargo, mode, nSims = 2000, method, blockLength, seed = 42 })`: walk-forward calibration of `monteCarlo`. Each window simulates on its train slice with a horizon of the test length and reports where the realised test return falls among the simulated final returns: `pit` (mid-rank), `realized`, `simulatedMedian` and `blockLengths` per window, plus `coverage50` and `coverage90` (share of windows inside the simulated p25 to p75 and p5 to p95), `meanPit` and `ksStatistic` (Kolmogorov-Smirnov distance of the PIT values from uniform). Window `w` draws with seed `splitmix64(seed, w)`. Throws `InsufficientDataError` when no window fits. Type `MonteCarloCalibration`.

### Deprecated
- `MetricsConfig` fields `frequency`, `varConfidence` and `rollingWindow`: no function reads them. Pass the value to the function instead (`varMetric(returns, { confidence })`, a rolling function's `window`).

## 2.10.0 - 2026-12-18

All of these match Python nanuquant 0.14.0 (rtol 1e-8).

### Added
- `summaryStats(values, { bins })`: `mean`, `std` (ddof=1, 0 below 2 values), `min`, `max`, `count`, `median`, `p5`, `p95` (linear interpolation), `pctPositive` (share strictly above 0), `skew` and `kurtosis` (the library's `skewness` and `kurtosis`; 0 below 3 / 4 values and when all values are equal), NaN values dropped. With `bins`, also `histogram(values, { bins })` ([] with no values). No values: count 0 and every other number 0. A `bins` that is not a positive integer throws `MetricsError`. Type `SummaryStats`; `PeriodStats` now extends it, and `distribution` computes each period's stats with `summaryStats` (output unchanged).
- `drawdownDistribution(returns, { minDepth = 0, bins })`: `episodes`, `unrecovered`, and `summaryStats` of the drawdown episodes' `depth`, `timeToValley` (peak to deepest point; every episode), `recoveryTime` (deepest point to recovery) and `duration` (peak to recovery; both recovered episodes only). Episodes are those of `drawdownDetails` and durations count observed periods. `minDepth` keeps episodes with `depth <= -minDepth` (1e-12 slack for float rounding) and must be between 0 and 1, else `MetricsError`. Type `DrawdownDistribution`.

## 2.9.0 - 2026-12-18

All of these match Python nanuquant 0.13.0 (rtol 1e-8).

### Added
- `drawdownStats` returns `timeUnderwater`, the share of periods whose wealth is strictly under its running peak, and `avgUnderwater`, the mean drawdown over all periods (periods at a peak count as 0). Both 0 for an empty series. `timeUnderwater` is not the episode durations over `n`: a duration also counts periods flat at the peak.
- `distribution` reports, for every period, `median`, `p5`, `p95` (linear-interpolation quantiles, numpy's default), `pctPositive` (returns strictly above 0 over all periods) and `skew` / `kurtosis` (the library's `skewness` and `kurtosis`; 0 for a period whose values are all equal). The new `bins` option adds a `histogram` per period, `histogram(values, { bins })`; without it the output has no `histogram` key. A `bins` that is not a positive integer throws `MetricsError`.
- `worstPeriods(returns, window, { k = 5 })`: the `k` worst non-overlapping windows of `window` consecutive periods, as `{ start, end, return }[]` (inclusive positions, `prod(1 + r) - 1`), worst first. Windows holding a NaN are skipped and a window with a return of -100% or worse is -1. Picked greedily: worst first, the earlier window on a tie, skipping any that overlaps one already taken.

## 2.8.0

All of these match Python nanuquant 0.12.1 (rtol 1e-8; on SPY, QQQ, BIL and SGOV daily returns the largest difference is 1.3e-14).

### Added
- `modifiedDietz(startValue, endValue, flows, flowDays, periodDays)` and `simpleDietz(startValue, endValue, flows)`: Dietz returns, NaN when the average capital is not positive. `annualize(totalReturn, days, daysPerYear = 365.25)`.
- `leveredReturns(returns, leverage, financingRate = 0, periodsPerYear?)`: `L r - (L - 1) f`, with leverage a number or a series and the financing rate taken like `riskFreeRate` (annual number or per-period cash proxy series). Ruin reads -1, then 0.
- `churn(weights, assetReturns)`: one-way turnover per period against the weights the previous targets drifted to, cash leg included.
- `drawdownCorrelation(a, b)`: correlation of the two drawdown series.
- Six optimizer objectives, `max_smart_sharpe`, `max_smart_sortino`, `max_serenity`, `min_avg_drawdown`, `min_ulcer` and `min_drawdown_days`, with labels in `OBJECTIVE_LABELS`, and `objectiveScore(objective, portfolioReturns)`: a lower-is-better score for any of the 11 objectives, never NaN (a NaN metric scores 1e12, every score is clamped to ±1e12).

### Changed
- `twr`: a missing (NaN or infinite) value is bridged: the sub-period runs from the last valid value to the next, and the transfers in between count against it (before, both periods next to the gap were skipped, dropping their growth). A NaN transfer counts as none; an infinite transfer throws `MetricsError`. A negative value or a negative growth factor gives NaN, and a wiped-out account gives -1 (before, a period starting at zero or below was skipped).
- `mwr`: finds every IRR (rate-grid scan, with root separation by Descartes' rule of signs and Rolle's theorem, then safeguarded Newton) and returns the one nearest 10%; with none it falls back to the annualised Modified Dietz return instead of the last Newton iterate or NaN. The rate is no longer clamped to [-0.99, 10]: a 99% loss over 365 days is now `0.01^(365.25/365) - 1`, not -0.99. Flows on the same instant are merged, a non-finite amount throws `MetricsError` and an invalid date `TypeError`.
- Covariance estimators drop every period where any asset is missing (complete cases), instead of keeping NaN. Fewer than 2 complete periods or series of different lengths throw `MetricsError`; this reaches `computeRebalanceWeights`, `runRebalanceBacktest` and `hrp`, which now throw on such a window (e.g. `lookbackDays: 1`) instead of returning NaN weights.
- `shrinkCovMatrix` follows Ledoit and Wolf exactly: moments with 1/T, the shrunk matrix scaled by T/(T-1) so its diagonal is the sample variance, and for the constant-correlation target the full `rho` with the Appendix B theta terms. With the diagonal target the matrix moves by about 1e-5 relative; with constant correlation the intensity on four ETFs drops from 0.0096 to 0.0072 and matrix entries move by up to 5.6%. When the target equals the sample (`gamma <= 1e-20 ||S||^2`, e.g. constant correlation with two assets) the intensity is 1, not 0. An unknown target throws `MetricsError`.
- `ewmaCovMatrix` throws `MetricsError` for a `halfLife` that is not positive.
- `equalWeight(n)` throws `MetricsError` for `n < 0`.

## 2.7.0

All of these match Python nanuquant 0.11.0: the same seed gives the same random draws, identical p-values, and statistics to ~1e-15. Two edge cases follow Python 0.12.0 instead: a resample within 1e-12 of the p-value threshold counts as a tie in `bootstrapMeanDifference` and `sliceGrowthBootstrap` (so a statistic that is 0 in exact arithmetic gives the same p-value whichever way it rounds), and a Monte Carlo path of constant returns has a `returnToVol` of 0.

### Added
- A seeded RNG shared with the Python port: xoshiro128** 1.1 (Blackman & Vigna, CC0), each resample or path on its own stream seeded with splitmix64 (Vigna, public domain). Seeds are safe integers or bigints, reduced mod 2^64; the default is 42.
- `optimalBlockLength(returns)`: Politis-White block length (with the Patton-Politis-White correction) for the stationary and circular bootstraps.
- `bootstrapMeanDifference(strategy, baseline, options)`: paired block bootstrap test that the strategy's mean return beats the baseline's, with a percentile interval.
- `sliceGrowthBootstrap(growths, lengths, options)` and `pathPermutationDrawdown(growths, lengths, options)`: walk-forward slice tests of chained growth and of how smooth the realised slice order was.
- `realityCheck`, `spaTest` and `romanoWolf(excessMatrix, options)`: White's Reality Check, Hansen's SPA test (consistent, lower and upper p-values) and Romano-Wolf stepdown adjusted p-values, all on one stationary bootstrap shared across candidates.
- `monteCarlo(returns, options)`: bootstrap Monte Carlo paths with final returns, max drawdowns and their durations, return-to-volatility, and percentile bands.

## 2.6.0

All of these match Python nanuquant 0.10.0 (rtol 1e-8).

### Added
- Indicators on prices. Multi-line indicators return an object of arrays:
  - `bollingerBands(prices, period = 20, k = 2)`: `{ middle, upper, lower }`, the SMA plus and minus `k` population standard deviations.
  - `macd(prices, fast = 12, slow = 26, signal = 9)` and `ppo(...)`: `{ line, signal, histogram }`. The EMAs are SMA-seeded; the PPO line is `(EMA_fast - EMA_slow) / EMA_slow * 100`; the signal is an SMA-seeded EMA of the line. `fast >= slow` throws `MetricsError`.
  - `momentum13612w(prices, dates)` (`12 r1 + 4 r3 + 2 r6 + r12`, Keller & Keuning 2014), `momentum13612u(prices, dates)` (the mean of the four) and `sma12Momentum(prices, dates)` (`13 P_0 / sum_{m=0..12} P_m - 1`), as fractions, or in percent with `{ percent: true }`. `P_m` is the price on the latest date on or before `m` calendar months back, by UTC calendar day, ignoring the time of day (Mar 31 minus one month is Feb 28/29); NaN while the history is too short. `dates` must be sorted `Date` objects of the prices' length: a null or invalid date throws `MetricsError`, a non-`Date` throws `TypeError`.
  - `aroon(high, low, period = 25)`: `{ up, down, oscillator }` over the last `period + 1` bars; on a tie the most recent bar wins.
- `kde(returns, { points, bandwidth })`: Gaussian kernel density, returning `{ points, density }`. Silverman's bandwidth `0.9 min(sd, IQR / 1.34) n^-0.2` falls back to sd when the IQR is 0; a flat series has no bandwidth and gives NaN density. The default grid is 512 points from `min - 3h` to `max + 3h`, as R's `density()`.
- Out-of-sample evaluation:
  - `iota(isValues, oosValue, nOos, { method, lowerIsBetter })`: how many in-sample spreads the OOS metric sits from the in-sample median, weighted by `min(1, sqrt(nOos / 252))`. Methods `'standard'` (std), `'robust'` (IQR / 1.35), `'percentile'` (normal quantile of the percentile rank) and `'auto'`, which needs 10 values and picks robust for skewed or fat-tailed values.
  - `detectDistribution(values)`, `persistenceRating(iota)` (`100 exp(iota / 2)` rounded half up, clamped to [1, 500]) and `iotaConfidenceInterval(iota, nOos, effectiveN, z = 1.96)`.
  - `walkForwardWindows(n, { train, test, step, embargo, mode })`: rolling or expanding `[trainStart, trainEnd, testStart, testEnd]` windows, end-exclusive.
  - `purgedKfold(n, nSplits, { embargo })`: contiguous folds as `[trainIdx, testIdx]` pairs, with `embargo` periods purged on both sides of each test block (a symmetric form of López de Prado's purge and embargo).
  - `oosAggregate(windowSharpes, windowReturns?, windowMaxDd?)`: Sharpe percentiles, IQR, the median without the best window, the share of positive windows, and return and drawdown percentiles.
  - `walkForwardDecay(trainMetric, testMetric)`: mean and median `test - train`, the share that decayed, and the slope and r² of test on train.
- `tailProfile(returns, benchmark?, { quantile = 0.95 })` and the `TailProfile` type: how much of the win rate and of the gains comes from the most extreme days, with a combined `tailScore`.
- `fragility(winRates, counts)`: count-weighted coefficient of variation of win rates across a parameter grid, capped at 1, NaN when the mean is 0; `fragilityBand(score)` reads it (and `tailScore`) as `'robust'`, `'stable'`, `'moderate'`, `'fragile'` or `'very fragile'`, null for NaN.

### Changed
- `ema(prices, period, { seed: 'sma' })` seeds the EMA with the mean of the first `period` prices instead of the first price. Not valid with `adjust: true`. The default (`'first'`) is unchanged.
- `rsi(prices, period, { seed: 'sma' })` seeds Wilder's averages with the plain mean of the first `period` changes; the first value is at price `period` (Wilder 1978, as TA-Lib), and a window with no losses reads 100. The default (`'zero'`) is unchanged.
- `histogram(returns, { range: [lo, hi] })` spans the bins over a fixed range; values outside fall into the end bins, non-finite values are skipped, and every bin is returned even when empty. `bins` must be a positive integer and the range finite with `lo <= hi` (else `MetricsError`). The default is unchanged.

### Removed
- `tests/portfolio/rebalance-validation.test.ts`, a credentials-gated test against an external API that never ran in CI.

## 2.5.0

All of these match Python nanuquant 0.9.1 (rtol 1e-8, most to ~1e-14).

### Added
- `neweyWestTTest(returns, { lags })` and the `NeweyWestResult` type: one-tailed t-test that the mean return is above 0, with a Newey-West (Bartlett) standard error. Lags default to `floor(4 * (n / 100)^(2/9))`, clamped to `[0, n - 1]`; missing values are dropped; a flat series gives `t = 0, p = 1`.
- `benjaminiHochberg(pValues)`: false-discovery-rate adjusted p-values in input order. A NaN stays NaN at its position and leaves the family; a value outside `[0, 1]` throws `MetricsError`.
- `hhi(weights)`, `effectiveHoldings(weights)` (`1 / hhi`) and `turnover(newWeights, oldWeights)` (`0.5 * sum |new - old|`). Weights are not renormalised.
- `rollingCagr(returns, { rollingPeriod, periodsPerYear })` and `rollingWinRate(returns, { rollingPeriod })`, positional like the other rolling metrics (window default 126). A window holding a return of -100% or worse has a CAGR of -1; a zero return is not a win.
- `linearRegression(values)` and the `LinearFit` type: least-squares line against the index, skipping missing values but keeping their positions.
- `trendClarity(prices, period)` indicator: R² of a straight line through each window (period at least 3), NaN for a flat window.
- Opt-in options; defaults are unchanged:
  - `sortino(returns, { ddof })`: `ddof: 1` divides the downside sum of squares by `n - 1`.
  - `cvar(returns, { strict })`: `strict: true` averages only returns strictly below the VaR, falling back to the VaR when none are.
  - `consecutiveWins/consecutiveLosses(returns, { zeros })`: `zeros: 'skip'` drops zero returns so a flat period neither ends nor extends a streak.
  - `informationRatio(returns, benchmark, { annualize, periodsPerYear })`: `annualize: true` multiplies by `sqrt(periodsPerYear)`.
  - `greeks(returns, benchmark, { alphaMethod })`: `alphaMethod: 'cagr'` gives `cagr(returns) - beta * cagr(benchmark)`.

### Changed
- `rollingCorrelation(x, y, windowSize)` follows the rolling conventions and Python's `rolling_correlation`:
  - It is positional: a window where either series has a missing value is NaN. It used to drop those rows first, which shifted later values out of line with their dates.
  - A window where either series is flat is NaN. It used to be 0.
  - `windowSize` is optional and defaults to 126.
  - Series of different lengths still throw `BenchmarkMismatchError`.
  - Output on complete, non-flat data is unchanged.
  - `windowSize` must be a positive integer; 0, negative or fractional sizes throw `MetricsError` (they used to return all NaN). `rollingCagr` and `rollingWinRate` check `rollingPeriod` the same way.
- `cagr` of a wiped-out series (compound return <= -100%) is -1, as in Python. It used to be `-Infinity`, which also made `calmar` and `greeks({ alphaMethod: 'cagr' })` infinite.

## 2.4.1

### Changed
- Faster on long series, same results (bit-identical except `skewness`, ~1e-16). On 10,000 periods the 24 benchmarked metrics are a median 5x faster than before, and 12.6x faster than QuantStats (was 3.8x); on SPY's 8,298 days, 15x (was 5x). `quantile` uses quickselect instead of a full sort (`tailRatio` 8.7x, `commonSenseRatio` 7.6x, also `historicalVar`, `outliers`); `avgWin`, `avgLoss`, `winRate`, `profitFactor`, `omega`, `sortino`, `gainToPainRatio`, `cvar`, `historicalCvar`, `downsideDeviation`, `ulcerIndex`, `skewness` and `kurtosis` use inline loops instead of callback helpers V8 cannot inline (5-14x); `maxDrawdown` no longer builds the drawdown series (7.7x).

## 2.4.0

### Added
- Trading metrics, matching Python nanuquant (rtol 1e-8): `smartSharpe`, `smartSortino` (the ratio divided by `autocorrPenalty`), `adjustedSortino` (`sortino / sqrt(2)`), `autocorrPenalty` (`sqrt(1 + 2 * sum ((n - k) / n) * |rho1|^k)`), `riskOfRuin`, `cpcIndex`, `serenityIndex` and `exposure`. These take `riskFreeRate` as a rate only; for a risk-free series pass `excessReturns(returns, rf)` with rate 0, and a series throws `TypeError`.
- `serenityIndex(returns, { cvarMethod: 'empirical' })`: the drawdown CVaR is the mean of the `floor(0.05 m) + 1` lowest values of the drawdown series with a leading 0 for inception, instead of the parametric CVaR (the default, which matches Python).
- Sharpe robustness (Bailey & López de Prado): `probabilisticSharpeRatio`, `deflatedSharpeRatio(returns, { nTrials, sharpeStd })`, `minimumTrackRecordLength(returns, { confidence, benchmarkSharpe, unit: 'obs' | 'years' })`, `expectedMaxSharpe(nTrials, sharpeStd)` and `deflatedSharpeHaircut(rawSharpe, nTrials, sharpeStd)`. PSR and MinTRL match Python nanuquant; `expectedMaxSharpe` follows `sharpeStd * ((1 - gamma) * PhiInv(1 - 1/N) + gamma * PhiInv(1 - 1/(N e)))` and is tested against scipy.
- `drawdownStats(returns)`: deepest, longest, average and current drawdown, their durations in periods, and the episode count. An episode ends on the first period that sets a strictly new peak. Matches Python nanuquant's `drawdown_stats`.
- `periodStats(returns, dates)`: expected (geometric), best and worst month and year, average up and down month, monthly / quarterly / yearly win rates (flat months are left out of the monthly one), and bias-corrected monthly skewness and kurtosis. Matches Python nanuquant's `period_stats`.
- `trailingReturns(returns, dates, { asOf })`: MTD, YTD, 3M, 6M, 1Y, 3Y, 5Y and 10Y compounded returns; 3Y and longer are annualised, a window the history does not cover is NaN, and window starts are clamped to the month end. Matches Python nanuquant's `trailing_returns`.
- `quarterlyReturns` and `weeklyReturns` (ISO weeks) are now tested against Python nanuquant's `quarterly_returns` and `weekly_returns`.

### Changed
- `normCdf` uses Cody's rational Chebyshev erfc instead of the Abramowitz & Stegun approximation: absolute error ~2e-16 against scipy (was ~1e-7), with full relative accuracy in the lower tail. `normPpfAccurate` adds one Halley step and matches scipy's `norm.ppf` to ~1e-15. `varMetric`, `cvar` and `cornishFisherVar` now match Python to the last bit (they were ~1e-9 apart); their values move by up to ~1e-9 relative.
- Dated functions (`yearlyReturns`, `monthlyReturns`, `weeklyReturns`, `quarterlyReturns`, `distribution`, `periodReturns`, `monthlyReturnsMatrix`) bucket each date by its UTC calendar day instead of the local one, so `new Date('2024-01-31')` is in January in every time zone. Dates built at local midnight east of UTC (`new Date(2024, 0, 31)` in Tokyo) now fall on the previous day; build them with `Date.UTC` or an ISO date string.

## 2.3.0

### Added
- `holdingsReturns(returnSeries, weights)`: the returns today's holdings would have earned over the assets' history (historical simulation, constant weights). Pass it to `historicalVar`, `cvar`, `volatility` or any other return metric to measure the current book rather than the strategy's past. Weights are position value / NAV, signed and not renormalised (leverage and cash count); periods where a held asset is NaN are dropped, zero-weight assets never drop a period. Matches Python nanuquant's `holdings_returns` (rtol 1e-10).
- `marginalContributionToRisk(returnSeries, weights)` and the `MCRResult` type: Euler risk decomposition (marginal and percentage contribution per asset, portfolio volatility), ported from Python nanuquant's `marginal_contribution_to_risk` (rtol 1e-8).

## 2.2.1

### Changed
- A missing (NaN) value in a risk-free series now takes the prior period's value, and leading gaps take the first available one, instead of dropping the period (point metrics) or making its windows NaN (rolling metrics). A cash proxy that skips a day shouldn't cost you a return. A risk-free series with no values at all throws `MetricsError`.

## 2.2.0

### Added
- Risk-free as a series. `sharpe`, `sortino`, `omega`, `rollingSharpe` and `rollingSortino` accept `riskFreeRate` as an annual rate (as before) or as per-period risk-free returns aligned with the returns, such as daily BIL or SGOV returns, subtracted period by period. A period with a missing risk-free value is dropped by point metrics and makes its windows NaN in rolling metrics.
- `excessReturns(returns, riskFree)` and the `RiskFree` type.

### Changed
- `sharpe` and `rollingSharpe` divide by the standard deviation of excess returns rather than raw returns. The two are equal for a constant rate (QuantStats does the same), so existing results are unchanged (to the last bit or two of rounding); the difference only matters for a varying series.

## 2.1.1

### Performance
- Hot paths use plain loops instead of `Array.prototype.map`/`filter`/`reduce`, which V8 runs several times slower on large number arrays, and `quantile` sorts a `Float64Array`. On 8,298 daily SPY returns `sharpe` is ~9x faster, `comp` and input validation ~5x, `tailRatio` ~3x. Results are bit-identical to 2.1.0 (checked on SPY, QQQ and BND).

### Added
- `bench/bench.mjs`: times the library on a returns file; Python nanuquant's `benchmarks/run_benchmarks.py --ts-repo` uses it for a three-way comparison with QuantStats.

## 2.1.0

### Added
- `entropicVar`: Entropic Value at Risk, a coherent risk measure that bounds CVaR. Signed like the other VaR functions and matches Python nanuquant's `entropic_var` to ~1e-12.

## 2.0.1

### Fixed
- `skewness` and `kurtosis` normalised by the sample standard deviation instead of the population moments, so they were off by up to ~7% from Python nanuquant, pandas and QuantStats. They now match exactly, and `cornishFisherVar` (which uses them) now matches Python to ~1e-9.

## 2.0.0

Brings the port in line with Python nanuquant's correctness fixes. Several results change; see Breaking.

### Breaking
- Drawdowns are measured from starting capital 1.0: a loss in the first period is a drawdown. Once wealth hits zero or below, the drawdown stays at -1. `toDrawdownSeries` is positional (NaN where the input is NaN).
- `drawdownDetails`: `peakIndex` is -1 when the episode falls from the starting capital. Durations count observed periods only.
- Rolling metrics default to the config's `periodsPerYear` (252, was 365); pass `periodsPerYear: 365` to match QuantStats. They are positional: a window with a missing value is NaN, and a series shorter than the window returns all NaN (was empty/partial).
- `winRate` and `avgReturn` exclude zero returns by default (`excludeZeros: false` restores the old behaviour).
- `kellyCriterion` uses the QuantStats formula from `winRate` and `payoffRatio`: -Infinity with no wins, the win rate with no losses, 0 when every return is 0.
- `expectedReturn` is the geometric mean. `geometricMean` is computed in log space: -1 after a total loss, NaN when wealth goes negative.
- `outlierWinRatio` / `outlierLossRatio` use the QuantStats definition (a quantile of all returns over the mean up/down return); the loss default is q=0.01.
- Paired metrics (`greeks`, `informationRatio`, `rSquared`, `treynorRatio`, `benchmarkCorrelation`, `correlation`, `covariance`, up/downside correlation, `rollingCorrelation`) use only rows where both series are present.
- Dated tables (`yearlyReturns`, `monthlyReturns`, `weeklyReturns`, `quarterlyReturns`, `distribution`, `periodReturns`, `monthlyReturnsMatrix`) drop missing returns with their dates and sort by date. They throw if returns and dates differ in length. Weeks use ISO week-years.
- `cumulativeReturns` is positional: NaN at missing positions, and compounding continues past them.

### Added
- Price indicators: `currentPrice`, `sma`, `ema`, `rsi`, `cumulativeReturn`, `windowMaxDrawdown`, `currentDrawdown`, `stdDevReturn`, `movingAverageReturn`.
- `alignPair` validation helper.

## 1.0.0

Initial public release.

### Core Metrics
- Return metrics: `comp`, `cagr`, `avgReturn`, `winRate`, `payoffRatio`, `profitFactor`, `consecutiveWins`, `consecutiveLosses`
- Risk metrics: `volatility`, `varMetric`, `cvar`, `historicalVar`, `historicalCvar`, `cornishFisherVar`, `maxDrawdown`, `drawdownDetails`, `maxDrawdownDuration`, `averageRecoveryTime`, `toDrawdownSeries`, `ulcerIndex`, `downsideDeviation`
- Performance ratios: `sharpe`, `sortino`, `calmar`, `omega`, `greeks`, `informationRatio`, `treynorRatio`, `kellyCriterion`, `tailRatio`, `commonSenseRatio`, `recoveryFactor`
- Correlation: `correlation`, `covariance`, `downsideCorrelation`, `upsideCorrelation`, `rollingCorrelation`
- Distribution: `skewness`, `kurtosis`, `geometricMean`, `outliers`, `removeOutliers`
- Rolling: `rollingVolatility`, `rollingSharpe`, `rollingSortino`, `rollingBeta`, `rollingGreeks`
- Timeseries: `cumulativeReturns`, `yearlyReturns`, `monthlyReturns`, `histogram`, `periodReturns`, `monthlyReturnsMatrix`

### Portfolio Optimization
- Matrix operations with Cholesky decomposition
- Covariance estimation: sample, Ledoit-Wolf shrinkage, EWMA
- Allocation methods: equal weight, inverse volatility, risk parity, HRP
- Nelder-Mead simplex optimizer
- 3-step rebalance pipeline (allocate/constrain/drift-gate)
- Walk-forward rebalance backtester with transaction costs
- Plateau sweep for parameter robustness
- Trust haircut and correlation reducer

### Transfer-Adjusted Returns
- Time-Weighted Return (TWR)
- Money-Weighted Return (MWR/IRR)

### Stats
- Normal distribution functions (PDF, CDF, PPF) implemented without dependencies
