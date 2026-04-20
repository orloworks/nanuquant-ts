# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

NanuQuant is a zero-dependency TypeScript library for quantitative finance metrics. It is a port of the Python NanuQuant library and aims to match its numerical output exactly. All returns are expected as decimal fractions (e.g., 0.01 = 1%).

## Common Commands

```bash
# Install dependencies
npm install

# Run all tests
npm test

# Run a single test file
npx vitest run tests/performance.test.ts

# Run tests matching a pattern
npx vitest run -t "sharpe"

# Run tests in watch mode
npm run test:watch

# Run tests with coverage (90% threshold)
npm run test:coverage

# Type checking
npm run typecheck

# Linting
npm run lint
npm run lint:fix

# Build for distribution
npm run build

# Regenerate Python test fixtures (requires Python with numpy/scipy)
npm run generate-fixtures

# Validate against Python output
VALIDATE_PYTHON=true npm test
```

## Architecture

### Entry Point and Configuration

- `src/index.ts` - Public API; all metrics re-exported here
- `src/types.ts` - Type definitions (`FrequencyType`, `Greeks`, `RollingGreeks`) and constants (`ANNUALIZATION_PERIODS`, `VAR_SIGMA_MAP`, `ROLLING_WINDOW_DAYS`)
- `src/config.ts` - Global `MetricsConfig` class with defaults: `riskFreeRate=0`, `periodsPerYear=252`, `ddof=1`, `varConfidence=0.95`
- `src/exceptions.ts` - Custom errors: `MetricsError`, `EmptySeriesError`, `InsufficientDataError`, `BenchmarkMismatchError`

### Core Metrics (`src/core/`)

| Module | Purpose | Key Functions |
|--------|---------|---------------|
| `returns.ts` | Basic return metrics | `comp`, `cagr`, `avgReturn`, `winRate`, `payoffRatio`, `profitFactor`, `consecutiveWins/Losses` |
| `risk.ts` | Risk metrics | `volatility`, `varMetric`, `cvar`, `historicalVar`, `historicalCvar`, `cornishFisherVar`, `maxDrawdown`, `toDrawdownSeries`, `drawdownDetails`, `maxDrawdownDuration`, `averageRecoveryTime`, `ulcerIndex`, `downsideDeviation` |
| `performance.ts` | Risk-adjusted ratios | `sharpe`, `sortino`, `calmar`, `omega`, `greeks`, `informationRatio`, `treynorRatio`, `kellyCriterion` |
| `correlation.ts` | Correlation functions | `correlation`, `covariance`, `downsideCorrelation`, `upsideCorrelation`, `rollingCorrelation` |
| `distribution.ts` | Distribution metrics | `skewness`, `kurtosis`, `geometricMean`, `outliers`, `removeOutliers` |
| `rolling.ts` | Rolling window calculations | `rollingVolatility`, `rollingSharpe`, `rollingSortino`, `rollingBeta`, `rollingGreeks` |
| `timeseries.ts` | Time series transformations | `cumulativeReturns`, `histogram`, `yearlyReturns`, `monthlyReturns`, `periodReturns`, `distribution` |
| `validation.ts` | Input validation | `validateReturns`, `validateMinLength`, `validateBenchmarkMatch` |
| `utils.ts` | Statistical utilities | `mean`, `std`, `sum`, `cumProd`, `cumMax`, `quantile`, `safeDivide`, `getAnnualizationFactor` |

### Portfolio Optimization (`src/portfolio/`)

| Module | Purpose | Key Functions |
|--------|---------|---------------|
| `matrix.ts` | Linear algebra | `matCreate`, `matMultiply`, `cholesky`, `choleskySolve`, `matInverse` |
| `covariance.ts` | Covariance estimation | `sampleCovMatrix`, `shrinkCovMatrix`, `ewmaCovMatrix` |
| `allocation.ts` | Weight allocation | `equalWeight`, `inverseVolatility`, `riskParity`, `hrp` |
| `optimizer.ts` | Nelder-Mead optimizer | `optimizeWeights` |
| `rebalancePipeline.ts` | 3-step rebalance | `computeRebalanceWeights`, `renormalize` |
| `backtest.ts` | Walk-forward backtest | `runRebalanceBacktest` |
| `plateau.ts` | Robustness sweep | `generateGrid`, `runPlateauSweep` |
| `trustHaircut.ts` | Live vs backtest scoring | `computeTrustMultiplier` |
| `correlationReducer.ts` | Correlation penalties | `computeCorrelationMultipliers` |

### Transfer-Adjusted Returns (`src/returns/`)

| Module | Purpose | Key Functions |
|--------|---------|---------------|
| `twr.ts` | Time-Weighted Return | `twr` (geometric linking across sub-periods) |
| `mwr.ts` | Money-Weighted Return | `mwr` (IRR via Newton-Raphson) |

### Stats (`src/stats/`)

- `normal.ts` - Normal distribution functions implemented without dependencies using Abramowitz & Stegun (CDF) and Acklam's algorithm (PPF with ~10^-9 accuracy)

## Testing

Tests validate against Python-generated fixtures:

- `tests/fixtures/inputs.json` - Shared test inputs (returns, benchmark arrays with 500 values)
- `tests/fixtures/expected/*.json` - Expected outputs from Python NanuQuant
- `tests/fixtures/generate-fixtures.py` - Python script to regenerate expected values
- `tests/helpers.ts` - Tolerance levels and assertion helpers

Tolerance levels in `tests/helpers.ts`:
- `EXACT`: rtol=1e-10 (for exact matches)
- `TIGHT`: rtol=1e-8 (default for most metrics)
- `LOOSE`: rtol=1e-6 (for metrics with known numerical differences)
- `STAT`: rtol=1e-4 (for statistical metrics)
- `STATISTICAL`: rtol=0.1 (for skewness/kurtosis with bias correction differences)

## Key Patterns

1. **Validation first**: All metrics call `validateReturns()` which drops NaN by default and throws `EmptySeriesError` unless `allowEmpty: true`

2. **Config-driven defaults**: Functions read from global config via `getConfig()`. Override per-call with options parameter.

3. **Annualization**:
   - Point metrics (sharpe, sortino, etc.) default to 252 periods/year (trading days)
   - Rolling metrics default to 365 periods/year to match QuantStats behavior
   - Always use `getAnnualizationFactor()` for consistency

4. **Safe division**: Use `safeDivide(num, denom, defaultValue)` to handle division by zero

5. **Benchmark metrics**: Functions taking benchmark arrays require matching lengths, validated by `validateBenchmarkMatch()`

6. **Timeseries with dates**: Functions like `yearlyReturns`, `monthlyReturns` require parallel `Date[]` array

## Important Implementation Notes

- Standard deviation uses sample formula (ddof=1) by default
- VaR uses parametric method with `normPpfAccurate` for the quantile
- Drawdown series values are always <= 0 (negative or zero)
- Rolling metrics return NaN for first `windowSize-1` values
- Skewness/kurtosis use Fisher bias correction formulas
- min/max use iterative loops (not Math.min/max spread) to avoid V8 stack overflow on large arrays
- Portfolio module matrices are number[][] (designed for n <= 20 strategies)
- Cholesky decomposition includes auto-ridge for numerical stability
