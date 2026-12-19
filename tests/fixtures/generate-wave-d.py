#!/usr/bin/env python3
"""Write expected/wave-d.json: cash-flow returns (Dietz, annualize, TWR, MWR), levered
returns, churn, drawdown correlation and the covariance/allocation estimators, from
Python nanuquant.

Run with:
    uv run --no-project --with nanuquant==0.12.1 --with numpy --with polars \
        python tests/fixtures/generate-wave-d.py

Inputs are tests/fixtures/inputs.json plus small hand-made cases; nothing is random.
"""

import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

import nanuquant as nq

NAN = float("nan")
HERE = Path(__file__).parent


def safe(value):
    """JSON-safe copy: NaN -> null, numpy -> float, inf -> string."""
    if isinstance(value, pl.Series):
        return [safe(v) for v in value.to_list()]
    if isinstance(value, np.ndarray):
        return [safe(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if value is None:
        return None
    v = float(value)
    if math.isnan(v):
        return None
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


def iso(d: datetime) -> str:
    return d.isoformat(timespec="milliseconds") + "Z"


def main() -> None:
    inputs = json.loads((HERE / "inputs.json").read_text())
    rets = np.array(inputs["returns"], dtype=np.float64)
    bench = np.array(inputs["benchmark"], dtype=np.float64)

    # ------------------------------------------------------------ Dietz, annualize
    dietz = []
    for start, end, flows, days, period in (
        (1000.0, 1100.0, [], [], 30.0),
        (1000.0, 1250.0, [100.0, -50.0], [10.0, 20.0], 30.0),
        (500.0, 480.0, [200.0, 300.0, -100.0], [0.0, 15.0, 31.0], 31.0),
        (0.0, 110.0, [100.0], [0.0], 365.0),
        (0.0, 0.0, [100.0, -100.0], [0.0, 0.0], 30.0),  # zero average capital -> NaN
        (100.0, 0.0, [-100.0], [30.0], 30.0),
    ):
        dietz.append({
            "start": start, "end": end, "flows": flows, "flowDays": days, "periodDays": period,
            "modified": safe(nq.modified_dietz(start, end, flows, days, period)),
            "simple": safe(nq.simple_dietz(start, end, flows)),
        })
    annual = []
    for total, days, dpy in ((0.1, 365.25, 365.25), (0.05, 30.0, 365.25), (-0.3, 730.0, 365.0),
                             (1e-9, 1.0, 252.0), (-1.0, 100.0, 365.25), (-1.5, 100.0, 365.25)):
        annual.append({"total": total, "days": days, "daysPerYear": dpy,
                       "expected": safe(nq.annualize(total, days, dpy))})

    # ------------------------------------------------------------ TWR
    wealth = 1000.0 * np.cumprod(1 + rets[:60])
    flows = np.zeros(60)
    flows[[5, 17, 33, 48]] = [200.0, -150.0, 75.0, -300.0]
    values = wealth + np.cumsum(flows)
    values_gap = values.copy()
    values_gap[[10, 11, 40]] = NAN
    flows_missing = flows.copy()
    flows_missing[[3, 22]] = NAN
    twr_cases = []
    for label, v, f in (
        ("noTransfers", [100.0, 110.0, 99.0], None),
        ("withTransfers", values.tolist(), flows.tolist()),
        ("gaps", values_gap.tolist(), flows.tolist()),
        ("missingTransfers", values.tolist(), flows_missing.tolist()),
        ("bridgeFlows", [100.0, NAN, 170.0, NAN, NAN, 187.0], [0.0, 30.0, 30.0, -5.0, 5.0, 0.0]),
        ("wipedOut", [100.0, 0.0, 50.0], None),
        ("negativeFactor", [100.0, 50.0], [0.0, 200.0]),
        ("negativeValue", [100.0, -10.0], None),
        ("badStart", [0.0, 100.0], None),
        ("trailingMissing", [100.0, 110.0, NAN], None),
    ):
        twr_cases.append({"label": label, "values": safe(v), "transfers": safe(f),
                          "expected": safe(nq.twr(v, f))})

    # ------------------------------------------------------------ MWR
    start = datetime(2020, 1, 1)
    year = timedelta(days=365.25)
    xs = [1 / 1.02, 1 / 1.025, 1 / 1.16, 1 / 1.17]
    poly = [float(a) for a in -np.poly(xs)[::-1]]
    mwr_cases = []
    for label, amounts, dates in (
        ("oneYear", [-100.0, 115.0], [start, start + year]),
        ("calendar", [-100.0, -50.0, 165.0],
         [datetime(2023, 1, 1), datetime(2023, 7, 1), datetime(2024, 1, 1)]),
        ("nearestRoot", [-100.0, 235.0, -136.5], [start + year * k for k in range(3)]),
        ("twoRootsOneInterval", [-75.666, 174.031, -100.0], [start + year * k for k in range(3)]),
        ("fourRoots", poly, [start + year * k for k in range(5)]),
        ("extremeHigh", [-1.0, 5000.0], [start, start + year]),
        ("extremeLow", [-100.0, 0.001], [start, start + year]),
        ("sameDay", [-100.0, -50.0, 165.0], [start, start, start]),
        ("cancelling", [-100.0, 100.0, 0.0], [start, start, start + year]),
        ("totalLoss", [-100.0, -50.0, 0.0],
         [datetime(2023, 1, 1), datetime(2023, 7, 2), datetime(2024, 1, 1)]),
        ("onlyReceived", [100.0, 50.0], [datetime(2023, 1, 1), datetime(2023, 7, 2)]),
        ("dietzFallback", [-100.0, -20.0, -5.0],
         [datetime(2023, 1, 1), datetime(2023, 7, 2), datetime(2024, 1, 1)]),
        ("unsorted", [165.0, -100.0, -50.0],
         [datetime(2024, 1, 1), datetime(2023, 1, 1), datetime(2023, 7, 1)]),
        ("intraday", [-1000.0, 250.0, -300.0, 1200.0],
         [start, start + timedelta(days=91, hours=6), start + timedelta(days=200, minutes=30),
          start + timedelta(days=700)]),
    ):
        mwr_cases.append({"label": label, "amounts": amounts, "dates": [iso(d) for d in dates],
                          "expected": safe(nq.mwr(amounts, dates))})

    # ------------------------------------------------------------ levered returns
    r = pl.Series(rets[:250])
    lev_series = pl.Series(1.0 + np.abs(bench[:250]) * 50)
    fin = (np.abs(bench[250:500]) * 0.01).tolist()
    fin[0] = fin[1] = fin[77] = None  # leading and interior gaps: back-fill, forward-fill
    fin_series = pl.Series(fin, dtype=pl.Float64)
    levered = []
    for label, lev, fin, ppy in (
        ("scalar", 2.0, 0.0, None),
        ("scalarRate", 3.0, 0.04, None),
        ("scalarRate12", 1.5, 0.05, 12),
        ("seriesLeverage", lev_series, 0.03, None),
        ("seriesRate", 2.0, fin_series, None),
        ("unlevered", 1.0, 0.0, None),
        ("deleveraged", 0.5, 0.02, None),
    ):
        out = nq.levered_returns(r, lev, fin, periods_per_year=ppy)
        levered.append({"label": label,
                        "leverage": safe(lev) if isinstance(lev, pl.Series) else lev,
                        "financingRate": safe(fin) if isinstance(fin, pl.Series) else fin,
                        "periodsPerYear": ppy, "expected": safe(out)})
    ruin_in = [0.01, -0.2, 0.05, NAN, 0.03]
    levered.append({"label": "ruin", "returns": safe(ruin_in), "leverage": 6.0,
                    "financingRate": 0.0, "periodsPerYear": None,
                    "expected": safe(nq.levered_returns(pl.Series(ruin_in), 6.0))})

    # ------------------------------------------------------------ churn
    asset_rets = np.column_stack([rets[:120], bench[:120], rets[120:240], bench[120:240]])
    raw = np.abs(np.column_stack([bench[300:420], rets[300:420], bench[420:540], rets[420:540]]))
    weights = 0.9 * raw / raw.sum(axis=1, keepdims=True)  # 10% cash
    weights[::7] = [0.25, 0.25, 0.25, 0.25]  # fully invested on some periods
    w_nan = weights.copy()
    w_nan[30, 2] = NAN
    r_nan = asset_rets.copy()
    r_nan[55, 1] = NAN
    churn_cases = []
    for label, w, ar in (("full", weights, asset_rets), ("weightGap", w_nan, asset_rets),
                         ("returnGap", weights, r_nan)):
        churn_cases.append({"label": label, "weights": safe(w), "assetReturns": safe(ar),
                            "expected": safe(nq.churn(w, ar))})

    # ------------------------------------------------------------ drawdown correlation
    gap_a = rets[:400].copy()
    gap_a[[5, 90, 300]] = NAN
    ddcorr = {
        "full": safe(nq.drawdown_correlation(pl.Series(rets), pl.Series(bench))),
        "gaps": safe(nq.drawdown_correlation(pl.Series(gap_a), pl.Series(bench[:400]))),
        "self": safe(nq.drawdown_correlation(pl.Series(rets), pl.Series(rets))),
    }

    # ------------------------------------------------------------ covariance and allocation
    mat4 = np.column_stack([rets[:500], bench[:500], rets[500:], 0.3 * rets[:500] + bench[500:]])
    mat4_gap = mat4.copy()
    mat4_gap[[3, 100, 101, 250], [0, 2, 1, 3]] = NAN
    mat_short = mat4[:6]
    mat_flat = np.column_stack([rets[:50], np.full(50, 0.5), bench[:50]])
    mat_two = mat4[:, :2]
    cov_cases = []
    for label, m in (("four", mat4), ("fourGaps", mat4_gap), ("short", mat_short),
                     ("flatAsset", mat_flat), ("twoAssets", mat_two)):
        entry = {"label": label, "matrix": safe(m),
                 "sample": safe(nq.sample_cov_matrix(m))}
        for target in ("diagonal", "constant_correlation"):
            res = nq.shrink_cov_matrix(m, target)
            entry[target] = {"matrix": safe(res.matrix),
                             "correlationMatrix": safe(res.correlation_matrix),
                             "volatilities": safe(res.volatilities),
                             "shrinkageIntensity": res.shrinkage_intensity}
        for hl in (63, 10):
            res = nq.ewma_cov_matrix(m, hl)
            entry[f"ewma{hl}"] = {"matrix": safe(res.matrix),
                                  "correlationMatrix": safe(res.correlation_matrix),
                                  "volatilities": safe(res.volatilities)}
        cov_cases.append(entry)

    inv_vol = []
    for vols in ([0.1, 0.2, 0.4], [0.1, 0.0, 0.2], [0.1, NAN, -0.2, math.inf], [0.0, 0.0], []):
        inv_vol.append({"vols": safe(vols), "expected": safe(nq.inverse_volatility(vols))})

    out = {
        "dietz": dietz, "annualize": annual, "twr": twr_cases, "mwr": mwr_cases,
        "levered": levered, "churn": churn_cases, "drawdownCorrelation": ddcorr,
        "covariance": cov_cases, "inverseVolatility": inv_vol,
        "equalWeight": {str(n): nq.equal_weight(n) for n in (0, 1, 3, 7)},
    }
    path = HERE / "expected" / "wave-d.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
