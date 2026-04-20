# Changelog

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
