# nanuquant-ts

[![npm version](https://img.shields.io/npm/v/nanuquant-ts.svg)](https://www.npmjs.com/package/nanuquant-ts)
[![license](https://img.shields.io/npm/l/nanuquant-ts.svg)](./LICENSE)
[![CI](https://github.com/orloworks/nanuquant-ts/actions/workflows/ci.yml/badge.svg)](https://github.com/orloworks/nanuquant-ts/actions/workflows/ci.yml)

Zero-dependency TypeScript library for quantitative finance. Covers return metrics, risk analysis, portfolio optimization, and backtesting.

TypeScript port of [**nanuquant**](https://github.com/orloworks/nanuquant) (Python, [PyPI](https://pypi.org/project/nanuquant/)). Both libraries produce identical numerical output within tight tolerance.

Runs wherever modern JavaScript runs: Node 18+, Bun, Deno, browsers, and Cloudflare Workers and other V8 isolates. It has no dependencies and uses no Node APIs, so it bundles into a Worker without `nodejs_compat`, and imports tree-shake: a Worker that uses only `sharpe` uploads at 4.5 KiB.

[**NanuQuant Blood**](https://github.com/orloworks/nanuquant-blood#install) computes 24 metrics in one `report24` call using WebAssembly. This optional package uses a pre-alpha compiler. Install [nanuquant-blood-ts on npm](https://www.npmjs.com/package/nanuquant-blood-ts) alongside `nanuquant-ts` with `npm install nanuquant-blood-ts`, then use `import { report24 } from "nanuquant-blood-ts";`.

## Install

```bash
npm install nanuquant-ts
```

## Quick Start

```ts
import { sharpe, maxDrawdown, cagr, volatility } from 'nanuquant-ts';

const returns = [0.01, -0.02, 0.015, -0.01, 0.02];

sharpe(returns);       // Sharpe ratio
maxDrawdown(returns);  // Max drawdown (negative)
cagr(returns);         // Compound annual growth rate
volatility(returns);   // Annualized volatility
```

All returns are decimal fractions: `0.01` = 1%.

> **2.0.0** brings results in line with Python NanuQuant's correctness fixes: drawdowns from starting capital, rolling metrics defaulting to 252 periods with positional NaN, zero-excluding `winRate`/`avgReturn`, the QuantStats Kelly formula, and pairwise alignment for benchmark metrics. It also adds price indicators. See [CHANGELOG.md](CHANGELOG.md) for the full list of breaking changes.

## Features

### Core Metrics
- **Returns**: `comp`, `cagr`, `avgReturn`, `winRate`, `payoffRatio`, `profitFactor`, `consecutiveWins`, `consecutiveLosses`, `leveredReturns`
- **Risk**: `volatility`, `varMetric`, `cvar`, `historicalVar`, `historicalCvar`, `cornishFisherVar`, `entropicVar`, `maxDrawdown`, `drawdownDetails`, `drawdownStats`, `drawdownDistribution`, `ulcerIndex`, `downsideDeviation`
- **Performance**: `sharpe`, `sortino`, `calmar`, `omega`, `greeks`, `informationRatio`, `treynorRatio`, `kellyCriterion`
- **Trading**: `smartSharpe`, `smartSortino`, `adjustedSortino`, `autocorrPenalty`, `riskOfRuin`, `cpcIndex`, `serenityIndex`, `exposure`
- **Sharpe robustness** (Bailey & López de Prado): `probabilisticSharpeRatio`, `deflatedSharpeRatio`, `minimumTrackRecordLength`, `expectedMaxSharpe`, `deflatedSharpeHaircut`
- **Significance**: `neweyWestTTest` (mean return > 0, autocorrelation-robust), `benjaminiHochberg` (false discovery rate)
- **Robustness**: `tailProfile` (how much of the edge sits in the extreme days), `fragility`, `fragilityBand`
- **Out-of-sample**: `iota`, `detectDistribution`, `persistenceRating`, `iotaConfidenceInterval`, `walkForwardWindows`, `purgedKfold`, `oosAggregate`, `walkForwardDecay`
- **[Offline scenario exploration](experiments/README.md)** verifies model
  proposals and compares their results with bounded search.
- **[Strategy-aware replay](API.md#strategy-aware-replay)** runs the trading
  algorithm again after execution changes. Compare its decisions with the
  original ones under the same delay, trading fees and partial fills.
- **[Strategy Fragility Report](API.md#strategy-fragility-report)** tests signed
  targets or realized returns and fills. Use `strategyFragilityReport` to
  estimate break-even costs, replay a one-bar delay and compare tail losses.
- **[Bounded search](API.md#counterexamplesearch)** finds a delayed return
  that lengthens time underwater while preserving the 24 daily metrics
  within tolerance. Replay the winning order to inspect the difference.
- **Exact Sharpe decisions** handle strict and inclusive cutoffs and count
  passing out-of-sample windows. See [sharpeDecision](API.md#sharpedecision).
- **Reverse stress testing** finds the range of historical mixtures that reach
  a loss budget. See [reverseStressTest](API.md#reversestresstest).
- **Holding-period risk** estimates expected shortfall across overlapping windows
  with fractional tail weights. See [horizonRisk](API.md#horizonrisk).
- **Path replay** compares 24 daily metrics and recovery times under a supplied
  permutation. See the [delayed rebound example](API.md#pathsensitivity).
- **Resampling** (seeded, same draws as the Python port): `optimalBlockLength`, `bootstrapMeanDifference`, `sliceGrowthBootstrap`, `pathPermutationDrawdown`, `realityCheck`, `spaTest`, `romanoWolf`, `monteCarlo`, `monteCarloCalibration`
- **Correlation**: `correlation`, `covariance`, `downsideCorrelation`, `upsideCorrelation`, `rollingCorrelation`, `drawdownCorrelation`
- **Distribution**: `skewness`, `kurtosis`, `geometricMean`, `outliers`, `linearRegression`, `kde`
- **Rolling**: `rollingVolatility`, `rollingSharpe`, `rollingSortino`, `rollingBeta`, `rollingGreeks`, `rollingCagr`, `rollingWinRate`, `rollingMaxDrawdown`, `rollingCalmar`, `rollingPayoffRatio`, `rollingExpectancy`, `worstPeriods`
- **Timeseries**: `cumulativeReturns`, `yearlyReturns`, `quarterlyReturns`, `monthlyReturns`, `weeklyReturns`, `histogram`, `summaryStats`, `periodReturns`, `periodStats`, `trailingReturns`
- **Event studies** use custom dates or historical FOMC and Magnificent Seven earnings calendars. [Event calendar API](API.md#event-calendars)
- **Indicators** (on prices): `currentPrice`, `sma`, `ema`, `rsi`, `cumulativeReturn`, `windowMaxDrawdown`, `currentDrawdown`, `stdDevReturn`, `movingAverageReturn`, `trendClarity`, `bollingerBands`, `macd`, `ppo`, `aroon`, `momentum13612w`, `momentum13612u`, `sma12Momentum`

### Portfolio Optimization
- **Efficient frontier** — `generateEfficientFrontier` and `optimizeAtTargetRisk` target annualized volatility.
- **Out-of-sample testing** — `runWalkForward` trains an allocator and stitches buy-and-hold test windows together.
- **Cash overlay** — `cashOverlay`, `cashOverlayBacktest`, `runMultiProfileBacktest` and `counterfactualEquity` compare exposure profiles against a fully invested portfolio.
- **Allocation**: Equal weight, inverse volatility, risk parity, Hierarchical Risk Parity (HRP), cash-aware HRP, and win-rate, Sharpe, Sortino and Calmar tilts
- **Covariance**: Sample, Ledoit-Wolf shrinkage (diagonal or constant-correlation target), EWMA
- **Optimizer**: Nelder-Mead simplex with softmax weight transform; `objectiveScore` for 11 objectives (return, Sharpe, drawdown, volatility, Calmar, smart Sharpe/Sortino, serenity, average drawdown, ulcer, drawdown days)
- **Rebalance Pipeline**: 3-step allocate/constrain/drift-gate pipeline
- **Backtest**: Walk-forward rebalance backtester with transaction costs
- **Plateau Sweep**: Parameter grid search for robustness scoring
- **Trust Haircut**: Live vs backtest deviation scoring
- **Correlation Reducer**: Pairwise correlation penalties
- **Current-holdings risk**: `holdingsReturns` (historical simulation of today's weights), `marginalContributionToRisk` (Euler risk decomposition)
- **Concentration**: `hhi`, `effectiveHoldings`, `turnover`, `churn` (turnover against drifted weights)

### Transfer-Adjusted Returns
- **TWR**: Time-Weighted Return (geometric linking across periods, gaps bridged). Use `twrWithDiagnostics` for a separate skip-based estimate with quality flags.
- **MWR**: Money-Weighted Return (IRR; every root found, nearest 10% chosen)
- **Dietz**: `modifiedDietz`, `simpleDietz`, and `annualize`

## Examples

### Risk Analysis

```ts
import {
  volatility, varMetric, cvar,
  historicalVar, cornishFisherVar, entropicVar,
  drawdownDetails, maxDrawdownDuration
} from 'nanuquant-ts';

const returns = [0.01, -0.03, 0.02, -0.05, 0.015, 0.008, -0.01];

volatility(returns);                          // Annualized vol
varMetric(returns, { confidence: 0.95 });     // Parametric VaR
cvar(returns, { confidence: 0.95 });          // Expected Shortfall
historicalVar(returns, { confidence: 0.95 }); // Empirical VaR
cornishFisherVar(returns);                    // Skew/kurtosis adjusted VaR
entropicVar(returns);                         // Entropic VaR (coherent, beyond CVaR)

const episodes = drawdownDetails(returns);    // Individual drawdown episodes
maxDrawdownDuration(returns);                 // Duration of worst drawdown
```

### Indicators (on prices)

```ts
import { sma, ema, rsi, currentDrawdown } from 'nanuquant-ts';

const prices = [100, 101, 99, 102, 104, 103, 105];

sma(prices, 3);          // NaN for the first 2 values, then 3-period averages
ema(prices, 3);          // Exponential moving average
rsi(prices, 3);          // Wilder RSI, 0 to 100
currentDrawdown(prices); // How far below the running high, as a positive fraction
```

### Earnings and FOMC Event Studies

Compare close-to-close returns around a release with a same-date benchmark. The bundled calendars include FOMC statements from 2006 and Magnificent Seven earnings from 2010 or each issuer’s first public release.

```ts
import { earningsCalendar, eventStudy } from 'nanuquant-ts';

// Synthetic returns for the sessions around Microsoft's January 2026 release.
const dates = ['2026-01-27', '2026-01-28', '2026-01-29'].map((day) => new Date(day));
const returns = [0.002, -0.004, 0.01];
const benchmark = [0.001, -0.002, 0.004];

const rows = eventStudy(returns, dates, earningsCalendar({ symbols: 'MSFT' }), {
  benchmark,
  before: 1,
  after: 0,
});
// The Jan 28 after-close release matches the Jan 29 observation at offset 0.
```

Use `fomcCalendar()` for policy statements. The bundled snapshot works offline. Use `fetchEventCalendar()` to load the nightly snapshot shared by both libraries. [Event calendar API](API.md#event-calendars)

### Portfolio Optimization

```ts
import {
  equalWeight, inverseVolatility, riskParity, hrp, volatility,
  sampleCovMatrix, shrinkCovMatrix,
  computeRebalanceWeights, runRebalanceBacktest, DEFAULT_PIPELINE_CONFIG,
} from 'nanuquant-ts';

// Strategy return series (each inner array = one strategy's daily returns)
const strategies: number[][] = [/* ... */];

// Allocation methods
equalWeight(3);                                          // [0.333, 0.333, 0.333]
inverseVolatility(strategies.map((s) => volatility(s))); // Lower vol -> higher weight
const cov = sampleCovMatrix(strategies);                 // Sample covariance
const { matrix: shrunk } = shrinkCovMatrix(strategies);  // Ledoit-Wolf
riskParity(cov);                                         // Equal risk contribution
hrp(strategies);                                         // Hierarchical risk parity

// Rebalance pipeline: allocate, clamp to [minWeight, maxWeight], drift-gate
const { finalWeights } = computeRebalanceWeights(
  { ...DEFAULT_PIPELINE_CONFIG, allocationMethod: 'risk_parity' },
  { returnSeries: strategies, currentWeights: [0.33, 0.33, 0.34] },
);

// Walk-forward backtest
const backtest = runRebalanceBacktest(
  {
    ...DEFAULT_PIPELINE_CONFIG,
    lookbackDays: 60,
    rebalanceFrequency: 'monthly',
    transactionCostBps: 10,
    initialCapital: 100_000,
  },
  strategies,
);
```

### Risk of Current Holdings

Metrics on a strategy's own returns describe what it held in the past. To measure what it holds now, simulate today's weights over the assets' history and pass the result to any return-based metric:

```ts
import { holdingsReturns, marginalContributionToRisk, historicalVar, cvar } from 'nanuquant-ts';

// assetReturns[i] = asset i's last N daily returns (NaN where missing)
// weights[i] = position value / NAV; signed, not renormalised, the rest is cash
const book = holdingsReturns(assetReturns, weights);

historicalVar(book, { confidence: 0.99 });       // 1-day 99% VaR of the current book
historicalVar(book, { confidence: 0.99 }) * nav; // ...in currency
cvar(book);                                      // any return metric works the same way

marginalContributionToRisk(assetReturns, weights).pcr; // share of risk per position
```

Weights are held constant, which is exact for a one-period horizon. Periods where a held asset is missing are dropped; zero-weight assets never drop a period. Linear positions only (options need a delta).

### Transfer-Adjusted Returns

```ts
import { twr, mwr } from 'nanuquant-ts';

// Time-Weighted Return
const entries = [
  { value: 10000 },
  { value: 11500, transferAmount: 1000 },  // 1000 deposited in this period
  { value: 12000 },
];
twr(entries); // TWR excluding impact of cash flows

// Money-Weighted Return (IRR)
const cashFlows = [
  { date: new Date('2024-01-01'), amount: -10000 },
  { date: new Date('2024-06-01'), amount: -5000 },
  { date: new Date('2024-12-31'), amount: 16000 },
];
mwr(cashFlows); // IRR reflecting timing of flows
```

## Configuration

```ts
import { MetricsConfig, setConfig, resetConfig } from 'nanuquant-ts';

setConfig(new MetricsConfig({
  riskFreeRate: 0.04,    // 4% risk-free rate
  periodsPerYear: 252,   // Trading days
  ddof: 1,               // Sample std deviation
}));

// Per-call overrides always available
sharpe(returns, { riskFreeRate: 0.05, periodsPerYear: 12 });

// Or a risk-free series: the daily returns of a cash proxy (BIL, SGOV), same length as returns.
// A NaN (a day the proxy didn't print) takes the prior day's value.
sharpe(returns, { riskFreeRate: bilDailyReturns });
excessReturns(returns, bilDailyReturns); // the excess series itself

resetConfig(); // Back to defaults
```

## Performance

Median time per call on 8,298 daily SPY returns (Apple M1 Pro; Node 26, Python 3.11 with Polars 1.37). Same input to all three; values agree to 1e-8 or better. nanuquant-ts column as of 2.4.1.

| Metric | nanuquant-ts | nanuquant (Python) | QuantStats |
|--------|-------------:|-------------------:|-----------:|
| sharpe | 0.047 ms | 0.011 ms | 0.326 ms |
| volatility | 0.020 ms | 0.007 ms | 0.308 ms |
| var (95%) | 0.030 ms | 0.032 ms | 0.369 ms |
| max_drawdown | 0.016 ms | 0.208 ms | 0.511 ms |
| calmar | 0.148 ms | 0.238 ms | 0.950 ms |
| kelly_criterion | 0.154 ms | 0.038 ms | 2.002 ms |
| tail_ratio | 0.089 ms | 0.055 ms | 0.615 ms |

Across the 24 benchmarked metrics nanuquant-ts is a median **15x faster than QuantStats** on this series (Python nanuquant 30x), and none is slower than QuantStats. The full three-way tables, per dataset size, are in nanuquant's [docs/benchmarks.md](https://github.com/orloworks/nanuquant/blob/main/docs/benchmarks.md); reproduce them with `benchmarks/run_benchmarks.py --ts-repo <this checkout>` there, which runs [`bench/bench.mjs`](bench/bench.mjs).

## QuantStats compatibility

Not a drop-in API (TypeScript, camelCase, plain arrays), but the numbers line up. On the 500-period test fixture, return, risk, distribution, ratio and benchmark metrics match QuantStats (quantstats-lumi) to machine precision once annualization matches. Differences to know:

- **Annualization**: QuantStats annualizes with 365 periods/year; nanuquant defaults to 252. Pass `periodsPerYear: 365` (or set it in config) for identical Sharpe, Sortino, volatility, alpha and rolling metrics.
- **Drawdowns** start from capital 1.0, so a loss in the first period counts. Same result as QuantStats once a series starts with a non-negative return.
- **Risk-free rate** is converted per period arithmetically (`rf / periods`); QuantStats does it geometrically. Small differences when `riskFreeRate` is non-zero.
- **CAGR / Calmar** use period counts, not calendar days; **Treynor** uses CAGR, not total return.
- **Missing data**: paired metrics use rows where both series are present, rolling windows with a gap are NaN, and ruin (wealth <= 0) pins drawdown at -1.

## Design Principles

- **Zero dependencies** -- Pure TypeScript, no external packages
- **Decimal fractions** -- All returns as decimals (0.01 = 1%), never percentages
- **Validation first** -- All functions validate inputs; point metrics drop NaN, series outputs (rolling, drawdown, cumulative) keep it in place
- **Config-driven** -- Global defaults with per-call overrides
- **Python parity** -- Matches [nanuquant](https://github.com/orloworks/nanuquant) Python output within tight tolerance
- **Stack-safe** -- Iterative algorithms avoid V8 call stack limits on large arrays

## API Reference

See [API.md](./API.md) for the complete API reference.

## Acknowledgments

[**QuantStats**](https://github.com/ranaroussi/quantstats) by Ran Aroussi was the original inspiration. It introduced a clean API for portfolio analytics in Python and popularized many of the metric naming conventions used here. NanuQuant goes further -- full portfolio optimization, walk-forward backtesting, covariance estimation, and advanced risk metrics -- but QuantStats deserves credit for pointing the way. If you need tearsheets, that's still QuantStats' strength.

The resampling functions draw from [xoshiro128**](https://prng.di.unimi.it/) by David Blackman and Sebastiano Vigna (public domain, CC0), seeded per stream with Vigna's splitmix64 (public domain).

## Related Projects

- [**nanuquant**](https://github.com/orloworks/nanuquant) -- The original Python library (Polars-based), `pip install nanuquant`

## License

[MIT](./LICENSE)
