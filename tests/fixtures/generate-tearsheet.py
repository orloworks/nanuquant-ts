#!/usr/bin/env python3
"""Write expected/tearsheet.json: drawdown_stats' underwater fields, distribution's
per-period stats and histograms, and worst_periods, from Python nanuquant.

Run with:
    uv run --no-project --with nanuquant==0.13.0 --with numpy --with polars \
        python tests/fixtures/generate-tearsheet.py

Inputs are tests/fixtures/inputs.json plus small hand-made cases and a few seeded
coarse-grid series (fixed seeds, so the file is reproducible).
"""

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

import nanuquant as nq

NAN = float("nan")
HERE = Path(__file__).parent
PERIODS = ("Daily", "Weekly", "Monthly", "Quarterly", "Yearly")


def safe(value):
    """JSON-safe copy: NaN/None -> null, numpy -> float."""
    if isinstance(value, pl.Series):
        return [safe(v) for v in value.to_list()]
    if isinstance(value, np.ndarray):
        return [safe(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if value is None:
        return None
    v = float(value)
    return None if math.isnan(v) else v


def series(values) -> pl.Series:
    return pl.Series([None if v is None else float(v) for v in values], dtype=pl.Float64)


def daily_dates(n: int) -> list[str]:
    return [(date(2021, 1, 4) + timedelta(days=i)).isoformat() for i in range(n)]


def dd_case(label: str, values) -> dict:
    s = nq.drawdown_stats(series(values))
    return {"label": label, "returns": safe(values), "expected": {
        "maxDd": s["max_dd"], "maxDdDays": s["max_dd_days"], "longestDdDays": s["longest_dd_days"],
        "avgDd": s["avg_dd"], "avgDdDays": s["avg_dd_days"], "currentDd": s["current_dd"],
        "currentDdDays": s["current_dd_days"], "episodes": s["episodes"],
        "timeUnderwater": s["time_underwater"], "avgUnderwater": s["avg_underwater"],
    }}


def dist_case(label: str, values, dates: list[str], bins=None, compounded=True) -> dict:
    d = pl.Series([date.fromisoformat(x) for x in dates])
    dist = nq.distribution(series(values), dates=d, compounded=compounded, bins=bins)
    periods = {}
    for name in PERIODS:
        p = dist[name]
        entry = {key: safe(p[key]) for key in ("values", "mean", "std", "min", "max",
                                                "median", "p5", "p95", "skew", "kurtosis")}
        entry["count"] = p["count"]
        entry["pctPositive"] = p["pct_positive"]
        if bins is not None:
            h = p["histogram"]
            entry["histogram"] = {"binStart": safe(h["bin_start"]), "binEnd": safe(h["bin_end"]),
                                  "count": h["count"].to_list(), "frequency": safe(h["frequency"])}
        periods[name] = entry
    return {"label": label, "returns": safe(values), "dates": dates, "bins": bins,
            "compounded": compounded, "expected": periods}


def worst_case(label: str, values, window: int, k: int) -> dict:
    df = nq.worst_periods(series(values), window, k)
    return {"label": label, "returns": safe(values), "window": window, "k": k,
            "expected": [{"start": s, "end": e, "return": r} for s, e, r in df.iter_rows()]}


def main() -> None:
    inputs = json.loads((HERE / "inputs.json").read_text())
    rets = inputs["returns"]
    dates = inputs["dates"]

    # ------------------------------------------------------------ drawdown_stats
    drawdown = [
        dd_case("inputs", rets),
        dd_case("inputs first 152", rets[:152]),
        dd_case("hand", [0.10, -0.15, -0.10, 0.05, 0.30, -0.05]),
        dd_case("flat at the peak", [0.10, 0.0, 0.0, -0.10, 0.20]),
        dd_case("exact return to the peak", [0.0, -0.5, 1.0, 0.1]),
        dd_case("ruin", [-1.0, 0.5]),
        dd_case("ruin below -1", [0.1, -1.5, 0.2]),
        dd_case("no drawdown", [0.01, 0.02]),
        dd_case("empty", []),
        dd_case("all missing", [NAN, NAN]),
        dd_case("gappy", [0.1, NAN, -0.1, NAN, 0.2]),
    ]

    # ------------------------------------------------------------ distribution
    dist = [
        dist_case("inputs", rets, dates),
        dist_case("inputs bins 7", rets, dates, bins=7),
        dist_case("inputs simple bins 1", rets, dates, bins=1, compounded=False),
        dist_case("even count", [0.02, 0.0, -0.01, 0.01], daily_dates(4)),
        dist_case("odd count", [0.03, -0.02, 0.01], daily_dates(3)),
        dist_case("constant 0.5", [0.5] * 6, daily_dates(6), bins=4),
        dist_case("constant 0.01", [0.01] * 6, daily_dates(6)),
        dist_case("two values", [0.01, -0.02], daily_dates(2), bins=3),
        dist_case("zeros", [0.0] * 5 + [0.01, -0.01], daily_dates(7)),
    ]

    # ------------------------------------------------------------ worst_periods
    worst = [
        worst_case("inputs 63", rets, 63, 5),
        worst_case("inputs 5", rets, 5, 10),
        worst_case("inputs 1", rets, 1, 3),
        worst_case("inputs 21 every window", rets, 21, 1000),
        worst_case("overlap", [0.0, -0.1, -0.2, 0.05, 0.1, -0.05, 0.0], 2, 3),
        worst_case("ties", [0.0, -0.1, 0.0, -0.1, 0.0], 2, 4),
        worst_case("missing", [-0.1, NAN, -0.2, -0.3, NAN, -0.05], 2, 5),
        worst_case("ruin", [0.1, -1.0, 0.5, 0.2], 2, 5),
        worst_case("ruin twice below -1", [-1.5, -1.5], 2, 5),
        worst_case("window one", [0.02, -0.03, 0.01, -0.01], 1, 2),
        worst_case("short", [0.01, 0.02], 3, 5),
        worst_case("empty", [], 3, 5),
        worst_case("all missing", [NAN, NAN, NAN], 3, 5),
        worst_case("no complete window", [0.01, NAN, 0.02, NAN], 3, 5),
        worst_case("k above available", [0.01, -0.02, 0.03, -0.04, 0.05], 2, 10),
    ]
    for seed in range(30):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(0, 31))
        window = int(rng.integers(2, 6))
        k = int(rng.integers(1, 5))
        values = rng.choice([-0.1, -0.05, 0.0, 0.05, 0.1], n).tolist()
        for i in range(n):
            u = rng.random()
            if u < 0.08:
                values[i] = NAN
            elif u < 0.10:
                values[i] = -1.0
        worst.append(worst_case(f"grid seed {seed}", values, window, k))

    out = {"drawdownStats": drawdown, "distribution": dist, "worstPeriods": worst}
    path = HERE / "expected" / "tearsheet.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
