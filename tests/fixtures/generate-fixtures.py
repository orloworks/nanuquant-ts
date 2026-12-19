#!/usr/bin/env python3
"""Generate test fixtures for NanuQuant TypeScript tests.

This script generates deterministic test data using the Python NanuQuant library
and saves the inputs and expected outputs as JSON files for TypeScript tests.

Usage:
    python generate-fixtures.py
"""

import json
import sys
from pathlib import Path
from datetime import date, timedelta

import numpy as np
import polars as pl

# Add parent directory to path for nanuquant import
sys.path.insert(0, str(Path(__file__).parents[3]))

from nanuquant.core import returns, risk, performance, rolling
from nanuquant.core.distribution import skewness, kurtosis, expected_return, geometric_mean, outlier_win_ratio, outlier_loss_ratio
from nanuquant.core.timeseries import cumulative_returns, histogram
from nanuquant.core.periods import monthly_returns


def generate_returns(seed: int = 42, n: int = 1000) -> np.ndarray:
    """Generate deterministic random returns."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0005, 0.02, n)


def generate_benchmark(seed: int = 123, n: int = 1000) -> np.ndarray:
    """Generate deterministic benchmark returns."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0003, 0.015, n)


def generate_dates(n: int = 1000) -> list[str]:
    """Generate a sequence of dates."""
    start = date(2020, 1, 1)
    return [(start + timedelta(days=i)).isoformat() for i in range(n)]


def to_json_safe(value):
    """Convert value to JSON-safe format."""
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    if isinstance(value, np.ndarray):
        return [to_json_safe(v) for v in value]
    if isinstance(value, pl.Series):
        return [to_json_safe(v) for v in value.to_list()]
    if isinstance(value, dict):
        return {k: to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return value


def main():
    output_dir = Path(__file__).parent / "expected"
    output_dir.mkdir(exist_ok=True)

    # Generate test data
    returns_data = generate_returns()
    benchmark_data = generate_benchmark()
    dates = generate_dates()

    # Save input data
    inputs = {
        "returns": returns_data.tolist(),
        "benchmark": benchmark_data.tolist(),
        "dates": dates,
        "seed": 42,
        "n": 1000,
    }

    with open(Path(__file__).parent / "inputs.json", "w") as f:
        json.dump(inputs, f, indent=2)

    # Convert to Polars for Python functions
    returns_series = pl.Series(returns_data)
    benchmark_series = pl.Series(benchmark_data)
    dates_series = pl.Series([date.fromisoformat(d) for d in dates])

    # Generate returns metrics
    returns_expected = {
        "comp": to_json_safe(returns.comp(returns_series)),
        "cagr": to_json_safe(returns.cagr(returns_series, periods_per_year=252)),
        "avgReturn": to_json_safe(returns.avg_return(returns_series)),
        "avgWin": to_json_safe(returns.avg_win(returns_series)),
        "avgLoss": to_json_safe(returns.avg_loss(returns_series)),
        "best": to_json_safe(returns.best(returns_series)),
        "worst": to_json_safe(returns.worst(returns_series)),
        "winRate": to_json_safe(returns.win_rate(returns_series)),
        "payoffRatio": to_json_safe(returns.payoff_ratio(returns_series)),
        "profitFactor": to_json_safe(returns.profit_factor(returns_series)),
        "consecutiveWins": to_json_safe(returns.consecutive_wins(returns_series)),
        "consecutiveLosses": to_json_safe(returns.consecutive_losses(returns_series)),
    }

    with open(output_dir / "returns.json", "w") as f:
        json.dump(returns_expected, f, indent=2)

    # Generate risk metrics
    risk_expected = {
        "volatility": to_json_safe(risk.volatility(returns_series, periods_per_year=252)),
        "volatilityNotAnnualized": to_json_safe(risk.volatility(returns_series, annualize=False)),
        "var95": to_json_safe(risk.var(returns_series, confidence=0.95)),
        "var99": to_json_safe(risk.var(returns_series, confidence=0.99)),
        "cvar95": to_json_safe(risk.cvar(returns_series, confidence=0.95)),
        "cvar99": to_json_safe(risk.cvar(returns_series, confidence=0.99)),
        "maxDrawdown": to_json_safe(risk.max_drawdown(returns_series)),
        "ulcerIndex": to_json_safe(risk.ulcer_index(returns_series)),
        "downsideDeviation": to_json_safe(risk.downside_deviation(returns_series, periods_per_year=252)),
        "drawdownSeries": to_json_safe(risk.to_drawdown_series(returns_series)),
    }

    with open(output_dir / "risk.json", "w") as f:
        json.dump(risk_expected, f, indent=2)

    # Generate performance metrics
    performance_expected = {
        "sharpe": to_json_safe(performance.sharpe(returns_series, periods_per_year=252)),
        "sharpeRf": to_json_safe(performance.sharpe(returns_series, risk_free_rate=0.02, periods_per_year=252)),
        "sortino": to_json_safe(performance.sortino(returns_series, periods_per_year=252)),
        "calmar": to_json_safe(performance.calmar(returns_series, periods_per_year=252)),
        "omega": to_json_safe(performance.omega(returns_series)),
        "gainToPainRatio": to_json_safe(performance.gain_to_pain_ratio(returns_series)),
        "ulcerPerformanceIndex": to_json_safe(performance.ulcer_performance_index(returns_series)),
        "kellyCriterion": to_json_safe(performance.kelly_criterion(returns_series)),
        "tailRatio": to_json_safe(performance.tail_ratio(returns_series)),
        "commonSenseRatio": to_json_safe(performance.common_sense_ratio(returns_series)),
        "riskReturnRatio": to_json_safe(performance.risk_return_ratio(returns_series)),
        "recoveryFactor": to_json_safe(performance.recovery_factor(returns_series)),
        "greeks": {
            "alpha": to_json_safe(performance.greeks(returns_series, benchmark_series)[0]),
            "beta": to_json_safe(performance.greeks(returns_series, benchmark_series)[1]),
        },
        "informationRatio": to_json_safe(performance.information_ratio(returns_series, benchmark_series)),
        "rSquared": to_json_safe(performance.r_squared(returns_series, benchmark_series)),
        "treynorRatio": to_json_safe(performance.treynor_ratio(returns_series, benchmark_series, periods_per_year=252)),
        "benchmarkCorrelation": to_json_safe(performance.benchmark_correlation(returns_series, benchmark_series)),
    }

    with open(output_dir / "performance.json", "w") as f:
        json.dump(performance_expected, f, indent=2)

    # Generate correlation metrics (using numpy for correlation/covariance)
    correlation_expected = {
        "correlation": to_json_safe(np.corrcoef(returns_data, benchmark_data)[0, 1]),
        "covariance": to_json_safe(np.cov(returns_data, benchmark_data, ddof=1)[0, 1]),
    }

    with open(output_dir / "correlation.json", "w") as f:
        json.dump(correlation_expected, f, indent=2)

    # Generate distribution metrics
    distribution_expected = {
        "skewness": to_json_safe(skewness(returns_series)),
        "kurtosis": to_json_safe(kurtosis(returns_series)),
        "expectedReturn": to_json_safe(expected_return(returns_series)),
        "geometricMean": to_json_safe(geometric_mean(returns_series)),
        "outlierWinRatio": to_json_safe(outlier_win_ratio(returns_series)),
        "outlierLossRatio": to_json_safe(outlier_loss_ratio(returns_series)),
    }

    with open(output_dir / "distribution.json", "w") as f:
        json.dump(distribution_expected, f, indent=2)

    # Generate rolling metrics (take last 100 values to keep fixture size reasonable)
    rolling_expected = {
        "rollingVolatility": to_json_safe(rolling.rolling_volatility(returns_series, rolling_period=126)[-100:]),
        "rollingSharpe": to_json_safe(rolling.rolling_sharpe(returns_series, rolling_period=126)[-100:]),
        "rollingSortino": to_json_safe(rolling.rolling_sortino(returns_series, rolling_period=126)[-100:]),
        "rollingBeta": to_json_safe(rolling.rolling_beta(returns_series, benchmark_series, rolling_period=126)[-100:]),
    }

    greeks_result = rolling.rolling_greeks(returns_series, benchmark_series, rolling_period=126)
    rolling_expected["rollingAlpha"] = to_json_safe(greeks_result["rolling_alpha"][-100:])
    rolling_expected["rollingBetaGreeks"] = to_json_safe(greeks_result["rolling_beta"][-100:])

    with open(output_dir / "rolling.json", "w") as f:
        json.dump(rolling_expected, f, indent=2)

    # Generate timeseries metrics
    timeseries_expected = {
        "cumulativeReturns": to_json_safe(cumulative_returns(returns_series)[-100:]),
    }

    # Histogram (use fewer bins for fixture)
    hist_df = histogram(returns_series, bins=20)
    timeseries_expected["histogram"] = {
        "binStart": hist_df["bin_start"].to_list(),
        "binEnd": hist_df["bin_end"].to_list(),
        "binCenter": hist_df["bin_center"].to_list(),
        "count": hist_df["count"].to_list(),
        "frequency": hist_df["frequency"].to_list(),
    }

    with open(output_dir / "timeseries.json", "w") as f:
        json.dump(timeseries_expected, f, indent=2)

    print("✓ Generated test fixtures in", output_dir)
    print(f"  - inputs.json ({len(returns_data)} data points)")
    print(f"  - expected/returns.json ({len(returns_expected)} metrics)")
    print(f"  - expected/risk.json ({len(risk_expected)} metrics)")
    print(f"  - expected/performance.json ({len(performance_expected)} metrics)")
    print(f"  - expected/correlation.json ({len(correlation_expected)} metrics)")
    print(f"  - expected/distribution.json ({len(distribution_expected)} metrics)")
    print(f"  - expected/rolling.json ({len(rolling_expected)} metrics)")
    print(f"  - expected/timeseries.json ({len(timeseries_expected)} metrics)")


def generate_indicators(output_dir: Path) -> None:
    """Write expected/indicators.json from nanuquant.indicators (reads inputs.json)."""
    from nanuquant import indicators as ind

    rets = json.loads((output_dir.parent / "inputs.json").read_text())["returns"]
    market = (100.0 * np.cumprod(1.0 + np.asarray(rets))).tolist()
    nan = float("nan")
    # Leading gap, interior gaps, a zero and a negative print, and a flat window.
    synthetic = [nan, nan, 10.0, 10.5, 10.2, nan, 10.8, 11.0, 0.0, 11.2, 11.2, 11.2, 11.2,
                 11.2, 10.9, -1.0, 10.5, 10.7, nan, nan, 10.1, 10.4, 10.9, 11.5, 11.3]
    series = {"market": market, "synthetic": synthetic}

    # (ts name, python fn, period or None, ts options, python kwargs)
    specs = [("currentPrice", ind.current_price, None, {}, {})]
    for n in (1, 2, 5, 14, 50):
        specs += [
            ("sma", ind.sma, n, {}, {}),
            ("ema", ind.ema, n, {}, {}),
            ("ema", ind.ema, n, {"adjust": True}, {"adjust": True}),
            ("rsi", ind.rsi, n, {}, {}),
            ("rsi", ind.rsi, n, {"seed": "zero"}, {"seed": "zero"}),
            ("rsi", ind.rsi, n, {"seed": "first_change"}, {"seed": "first_change"}),
            ("cumulativeReturn", ind.cumulative_return, n, {}, {}),
            ("cumulativeReturn", ind.cumulative_return, n, {"percent": True}, {"percent": True}),
            ("windowMaxDrawdown", ind.max_drawdown, n, {}, {}),
            ("windowMaxDrawdown", ind.max_drawdown, n, {"percent": True}, {"percent": True}),
            ("currentDrawdown", ind.current_drawdown, n, {}, {}),
            ("currentDrawdown", ind.current_drawdown, n, {"percent": True}, {"percent": True}),
            ("stdDevReturn", ind.std_dev_return, n, {}, {}),
            ("stdDevReturn", ind.std_dev_return, n, {"percent": True}, {"percent": True}),
            ("stdDevReturn", ind.std_dev_return, n, {"annualize": True}, {"annualize": True}),
            ("stdDevReturn", ind.std_dev_return, n,
             {"annualize": True, "periodsPerYear": 365, "percent": True},
             {"annualize": True, "periods_per_year": 365, "percent": True}),
            ("movingAverageReturn", ind.moving_average_return, n, {}, {}),
            ("movingAverageReturn", ind.moving_average_return, n, {"percent": True}, {"percent": True}),
        ]
    specs += [
        ("currentDrawdown", ind.current_drawdown, None, {}, {}),
        ("currentDrawdown", ind.current_drawdown, None, {"percent": True}, {"percent": True}),
    ]

    cases = []
    for name, data in series.items():
        s = pl.Series("x", data, dtype=pl.Float64)
        for ts_name, fn, n, ts_opts, py_kwargs in specs:
            out = fn(s, n, **py_kwargs) if n is not None else fn(s, **py_kwargs)
            cases.append({"fn": ts_name, "series": name, "period": n, "options": ts_opts,
                          "expected": to_json_safe(out)})

    with open(output_dir / "indicators.json", "w") as f:
        json.dump({"series": to_json_safe(series), "cases": cases}, f, indent=2)
    print(f"  - expected/indicators.json ({len(cases)} cases)")


def generate_holdings(output_dir: Path) -> None:
    """Write expected/holdings.json from nanuquant.institutional (reads inputs.json).

    Assets: A = returns, B = benchmark, C = returns rolled by 7 with rows 500-509 missing
    (held: those rows drop), D = benchmark with its first 100 values missing (weight 0:
    no row drops). tests/portfolio/holdings.test.ts rebuilds the same matrix.
    """
    from nanuquant.institutional import holdings_returns, marginal_contribution_to_risk

    inputs = json.loads((output_dir.parent / "inputs.json").read_text())
    a = np.asarray(inputs["returns"])
    b = np.asarray(inputs["benchmark"])
    d = b.copy()
    d[:100] = np.nan
    c = np.roll(a, 7)
    c[500:510] = np.nan
    matrix = pl.DataFrame({"A": a, "B": b, "C": c, "D": d})
    weights = [0.6, -0.2, 0.5, 0.0]
    mcr = marginal_contribution_to_risk(matrix, [0.5, 0.2, 0.2, 0.1])

    expected = {
        "weights": weights,
        "holdingsReturns": to_json_safe(holdings_returns(matrix, weights)),
        "mcrWeights": [0.5, 0.2, 0.2, 0.1],
        "mcr": mcr.mcr,
        "pcr": mcr.pcr,
        "totalRisk": mcr.total_risk,
    }
    with open(output_dir / "holdings.json", "w") as f:
        json.dump(expected, f, indent=2)


def generate_parity(output_dir: Path) -> None:
    """Write expected/normal.json and expected/parity.json (reads inputs.json).

    normal.json: scipy's normal CDF on a 2001-point grid over [-10, 10] and its PPF on
    probabilities from 1e-300 to 1 - 1e-15.
    parity.json: smart ratios, Serenity, CPC, risk of ruin, exposure (nanuquant
    advanced/trades.py), PSR and MinTRL (institutional/robustness.py), and the expected
    maximum Sharpe ratio of Bailey & Lopez de Prado computed here with scipy:
    E[max SR] = s * ((1 - g) * ppf(1 - 1/N) + g * ppf(1 - 1/(N e))), g = Euler-Mascheroni.
    """
    from scipy.stats import norm
    from nanuquant.advanced import trades
    from nanuquant.institutional import robustness
    from nanuquant.core.risk import to_drawdown_series, ulcer_index

    x = np.linspace(-10, 10, 2001)
    p = [1e-300, 1e-100, 1e-20, 1e-12, 1e-9, 1e-6, 1e-4, 1e-3, 0.01, 0.02, 0.02425, 0.025,
         0.05, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.97575,
         0.98, 0.99, 0.999, 1 - 1e-4, 1 - 1e-6, 1 - 1e-9, 1 - 1e-12, 1 - 1e-15]
    with open(output_dir / "normal.json", "w") as f:
        json.dump({"cdfX": x.tolist(), "cdf": norm.cdf(x).tolist(),
                   "ppfP": p, "ppf": norm.ppf(p).tolist()}, f, indent=2)

    rets = json.loads((output_dir.parent / "inputs.json").read_text())["returns"]
    r = pl.Series(rets)
    # Shifted up so the Sharpe ratio is positive and MinTRL is finite.
    drift = pl.Series([v + 0.001 for v in rets])
    short = r[:20]
    flat = pl.Series([0.01, 0.0, -0.02, 0.0, 0.03, 0.0, 0.0, -0.01])

    def emp_serenity(s: pl.Series) -> float:
        # Empirical variant: CVaR = mean of the floor(0.05 m) + 1 lowest values of the
        # drawdown series with a leading 0 for inception (m = its length).
        dd = np.sort(np.concatenate([[0.0], to_drawdown_series(s).to_numpy()]))
        k = len(dd) // 20 + 1
        pitfall = -dd[:k].mean() / s.std()
        return float(s.sum() / (ulcer_index(s) * pitfall))

    gamma = 0.5772156649015329

    def e_max(n: int, s: float) -> float:
        if n == 1:
            return 0.0
        return float(s * ((1 - gamma) * norm.ppf(1 - 1 / n) + gamma * norm.ppf(1 - 1 / (n * np.e))))

    psr = robustness.probabilistic_sharpe_ratio
    mintrl = robustness.minimum_track_record_length
    sharpe_drift = performance.sharpe(drift, periods_per_year=252)
    trials = [(1, 1.0), (2, 1.0), (10, 0.5), (100, 1.0), (1000, 0.5), (1000, 2.0)]

    parity = {
        "smartSharpe": trades.smart_sharpe(r),
        "smartSharpeRf": trades.smart_sharpe(r, risk_free_rate=0.02),
        "smartSharpe52": trades.smart_sharpe(r, periods_per_year=52),
        "smartSortino": trades.smart_sortino(r),
        "smartSortinoRf": trades.smart_sortino(r, risk_free_rate=0.02),
        "adjustedSortino": trades.adjusted_sortino(r),
        "autocorrPenalty": trades._autocorr_penalty(r),
        "autocorrPenaltyShort": trades._autocorr_penalty(short),
        "riskOfRuin": trades.risk_of_ruin(r),
        "riskOfRuinShort": trades.risk_of_ruin(short),
        "cpcIndex": trades.cpc_index(r),
        "cpcIndexShort": trades.cpc_index(short),
        "serenityIndex": trades.serenity_index(r),
        "serenityIndexDrift": trades.serenity_index(drift),
        "serenityIndexEmpirical": emp_serenity(r),
        "serenityIndexEmpiricalDrift": emp_serenity(drift),
        "exposure": trades.exposure(r),
        "exposureFlat": trades.exposure(flat),
        "psr": psr(r).psr,
        "psrDrift": psr(drift).psr,
        "psrDriftBench": psr(drift, benchmark_sr=0.5).psr,
        "psrDrift52": psr(drift, benchmark_sr=0.5, periods_per_year=52).psr,
        "minTrl": mintrl(drift),
        "minTrl99Bench": mintrl(drift, target_sr=0.5, confidence=0.99),
        "minTrlYears": mintrl(drift) / 252,
        "sharpeDrift": sharpe_drift,
        "expectedMaxSharpe": [{"nTrials": n, "sharpeStd": s, "expected": e_max(n, s)} for n, s in trials],
        "deflatedSharpe": [
            {"nTrials": n, "sharpeStd": s, "expected": psr(drift, benchmark_sr=e_max(n, s)).psr}
            for n, s in trials
        ],
        "deflatedSharpeHaircut": [
            {"nTrials": n, "sharpeStd": s, "expected": sharpe_drift - e_max(n, s)} for n, s in trials
        ],
    }
    parity.update(generate_period_parity(output_dir))
    parity.update(generate_q1_parity(output_dir))
    with open(output_dir / "parity.json", "w") as f:
        json.dump(to_json_safe(parity), f, indent=2)
    print(f"  - expected/normal.json, expected/parity.json ({len(parity)} metrics)")


def generate_period_parity(output_dir: Path) -> dict:
    """drawdown_stats, period_stats, trailing_returns and the quarter / ISO-week tables.

    On the fixture returns with their dates; "short" is the first 152 days
    (2020-01-01 to 2020-05-31): shorter than the 6-month and longer windows, and its
    3-month base is clamped from Feb 31 to Feb 29.
    """
    import nanuquant as nq

    inputs = json.loads((output_dir.parent / "inputs.json").read_text())
    r = pl.Series(inputs["returns"])
    d = pl.Series([date.fromisoformat(s) for s in inputs["dates"]])
    short_r, short_d = r[:152], d[:152]
    return {
        "drawdownStats": nq.drawdown_stats(r),
        "drawdownStatsShort": nq.drawdown_stats(short_r),
        "periodStats": nq.period_stats(r, d),
        "periodStatsShort": nq.period_stats(short_r, short_d),
        "trailingReturns": nq.trailing_returns(r, d),
        "trailingReturnsShort": nq.trailing_returns(short_r, short_d),
        "trailingReturnsAsOf": nq.trailing_returns(r, d, as_of=date(2021, 6, 15)),
        "quarterlyReturns": nq.quarterly_returns(r, dates=d).rows(),
        "weeklyReturns": nq.weekly_returns(r, dates=d).rows(),
    }


def generate_q1_parity(output_dir: Path) -> dict:
    """Newey-West, Benjamini-Hochberg, concentration and turnover, rolling CAGR / win rate /
    correlation, linear regression, trend clarity, and the opt-in options (nanuquant 0.9.0).

    "Gappy" series are the fixture returns with rows 100, 500-502 and 750 missing (null),
    and the benchmark with row 300 missing; tests/parity-q1.test.ts rebuilds them as NaN.
    "Zeros" is the returns rounded to 2 decimals, so some periods are exactly 0.
    """
    import nanuquant as nq
    from nanuquant import indicators as ind

    inputs = json.loads((output_dir.parent / "inputs.json").read_text())
    rets, bench = inputs["returns"], inputs["benchmark"]
    r, b = pl.Series(rets), pl.Series(bench)
    gappy = pl.Series([None if i in (100, 500, 501, 502, 750) else v for i, v in enumerate(rets)],
                      dtype=pl.Float64)
    gappy_b = pl.Series([None if i == 300 else v for i, v in enumerate(bench)], dtype=pl.Float64)
    zeros = pl.Series(np.round(rets, 2))
    active = r - b
    price = 100 * (1 + r).cum_prod()
    gappy_price = pl.Series([None if i in (100, 500) else v for i, v in enumerate(price)],
                            dtype=pl.Float64)

    def nw(res) -> dict:
        return {"tStat": res.t_stat, "pValue": res.p_value, "lags": res.lags}

    def fit(res) -> dict:
        return {"slope": res.slope, "intercept": res.intercept, "rSquared": res.r_squared}

    weights = [[0.5, 0.3, 0.2], [0.25] * 4, [0.6, 0.3], [0.7, -0.2, 0.5], [0.1] * 7 + [0.3]]
    trades = [([0.6, 0.4, 0.0], [0.5, 0.3, 0.2]), ([0.2, 0.3, 0.5], [0.5, 0.5, 0.0]),
              ([0.7, -0.2, 0.5], [0.4, 0.1, 0.5])]
    bh = [0.04, float("nan"), 0.001, 0.03, 0.03, 0.5, float("nan"), 0.2, 0.012, 0.9, 0.049]
    alpha_cagr, beta_cagr = nq.greeks(r, b, alpha_method="cagr")
    alpha_cagr_52, _ = nq.greeks(r, b, alpha_method="cagr", periods_per_year=52)

    return {
        "neweyWest": nw(nq.newey_west_t_test(r)),
        "neweyWestLags10": nw(nq.newey_west_t_test(r, lags=10)),
        "neweyWestActive": nw(nq.newey_west_t_test(active)),
        "neweyWestGappy": nw(nq.newey_west_t_test(gappy)),
        "bhInput": bh,
        "benjaminiHochberg": nq.benjamini_hochberg(bh),
        "concentration": [{"weights": w, "hhi": nq.hhi(w),
                           "effectiveHoldings": nq.effective_holdings(w)} for w in weights],
        "turnover": [{"new": n, "old": o, "turnover": nq.turnover(n, o)} for n, o in trades],
        "rollingCagr63": nq.rolling_cagr(r, rolling_period=63),
        "rollingCagr20x52": nq.rolling_cagr(r, rolling_period=20, periods_per_year=52),
        "rollingCagrGappy": nq.rolling_cagr(gappy, rolling_period=21),
        "rollingWinRate63": nq.rolling_win_rate(r, rolling_period=63),
        "rollingWinRateZeros": nq.rolling_win_rate(zeros, rolling_period=10),
        "rollingWinRateGappy": nq.rolling_win_rate(gappy, rolling_period=21),
        "rollingCorrelation63": nq.rolling_correlation(r, b, rolling_period=63),
        "rollingCorrelationDefault": nq.rolling_correlation(r, b),
        "rollingCorrelationGappy": nq.rolling_correlation(gappy, gappy_b, rolling_period=21),
        "linearRegressionReturns": fit(nq.linear_regression(r)),
        "linearRegressionPrice": fit(nq.linear_regression(price)),
        "linearRegressionGappy": fit(nq.linear_regression(gappy_price)),
        "trendClarity21": ind.trend_clarity(price, 21),
        "trendClarity3": ind.trend_clarity(price, 3),
        "trendClarityGappy": ind.trend_clarity(gappy_price, 10),
        "sortinoDdof1": nq.sortino(r, ddof=1),
        "sortinoDdof1Rf": nq.sortino(r, risk_free_rate=0.02, ddof=1),
        "cvarStrict": nq.cvar(r, strict=True),
        "cvarStrict99": nq.cvar(r, confidence=0.99, strict=True),
        "consecutiveWinsZerosBreak": nq.consecutive_wins(zeros),
        "consecutiveWinsZerosSkip": nq.consecutive_wins(zeros, zeros="skip"),
        "consecutiveLossesZerosBreak": nq.consecutive_losses(zeros),
        "consecutiveLossesZerosSkip": nq.consecutive_losses(zeros, zeros="skip"),
        "informationRatioAnnualized": nq.information_ratio(r, b, annualize=True),
        "informationRatioAnnualized52": nq.information_ratio(r, b, annualize=True,
                                                             periods_per_year=52),
        "greeksCagr": {"alpha": alpha_cagr, "beta": beta_cagr},
        "greeksCagr52Alpha": alpha_cagr_52,
    }


if __name__ == "__main__":
    expected_dir = Path(__file__).parent / "expected"
    if "--indicators-only" in sys.argv:
        generate_indicators(expected_dir)
    elif "--holdings-only" in sys.argv:
        generate_holdings(expected_dir)
    elif "--parity-only" in sys.argv:
        generate_parity(expected_dir)
    else:
        main()
        generate_indicators(expected_dir)
        generate_holdings(expected_dir)
        generate_parity(expected_dir)
