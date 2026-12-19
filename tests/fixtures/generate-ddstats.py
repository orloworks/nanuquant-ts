#!/usr/bin/env python3
"""Write expected/ddstats.json: summary_stats and drawdown_distribution from Python
nanuquant.

Run with:
    uv run --no-project --with nanuquant==0.14.0 --with numpy --with polars \
        python tests/fixtures/generate-ddstats.py

Inputs are tests/fixtures/inputs.json plus small hand-made cases and a few seeded
series (fixed seeds, so the file is reproducible).
"""

import json
import math
from pathlib import Path

import numpy as np
import polars as pl

import nanuquant as nq

NAN = float("nan")
HERE = Path(__file__).parent
KEYS = {"mean": "mean", "std": "std", "min": "min", "max": "max", "median": "median",
        "p5": "p5", "p95": "p95", "pct_positive": "pctPositive", "skew": "skew",
        "kurtosis": "kurtosis"}
# wealth 1.1 (peak), 0.99, 0.9405, 1.1286 (recovered), 1.1286 (flat), 1.106028,
# 1.1613294 (recovered), 0.81293058, 0.82105989 (open)
THREE = [0.10, -0.10, -0.05, 0.20, 0.0, -0.02, 0.05, -0.30, 0.01]


def safe(value):
    """JSON-safe copy: NaN/None -> null, numpy -> float."""
    if isinstance(value, pl.Series):
        return [safe(v) for v in value.to_list()]
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if value is None:
        return None
    v = float(value)
    return None if math.isnan(v) else v


def series(values) -> pl.Series:
    return pl.Series([None if v is None else float(v) for v in values], dtype=pl.Float64)


def stats_json(s: dict) -> dict:
    out = {ts: safe(s[py]) for py, ts in KEYS.items()}
    out["count"] = s["count"]
    if "histogram" in s:
        h = s["histogram"]
        out["histogram"] = {"binStart": safe(h["bin_start"]), "binEnd": safe(h["bin_end"]),
                            "count": h["count"].to_list(), "frequency": safe(h["frequency"])}
    return out


def summary_case(label: str, values, bins=None) -> dict:
    s = nq.summary_stats(series(values), bins=bins)
    return {"label": label, "values": safe(values), "bins": bins, "expected": stats_json(s)}


def dd_case(label: str, values, min_depth=0.0, bins=None) -> dict:
    d = nq.drawdown_distribution(series(values), min_depth=min_depth, bins=bins)
    return {"label": label, "returns": safe(values), "minDepth": min_depth, "bins": bins,
            "expected": {"episodes": d["episodes"], "unrecovered": d["unrecovered"],
                         "depth": stats_json(d["depth"]),
                         "timeToValley": stats_json(d["time_to_valley"]),
                         "recoveryTime": stats_json(d["recovery_time"]),
                         "duration": stats_json(d["duration"])}}


def main() -> None:
    rets = json.loads((HERE / "inputs.json").read_text())["returns"]

    # ------------------------------------------------------------ summary_stats
    summary = [
        summary_case("inputs", rets),
        summary_case("inputs bins 7", rets, bins=7),
        summary_case("odd count", [0.03, 0.01, 0.02]),
        summary_case("even count with a zero", [0.04, -0.02, 0.0, 0.02], bins=2),
        summary_case("one value", [0.05], bins=3),
        summary_case("all equal", [0.01] * 10, bins=4),
        summary_case("empty", []),
        summary_case("empty bins 5", [], bins=5),
        summary_case("all missing", [NAN, NAN], bins=2),
        summary_case("missing values", [0.01, NAN, NAN, -0.03, 0.02], bins=3),
        summary_case("integers", [1, 2, 3, 7]),
    ]

    # ------------------------------------------------------------ drawdown_distribution
    drawdown = [
        dd_case("inputs", rets),
        dd_case("inputs min depth 0.02", rets, min_depth=0.02),
        dd_case("inputs min depth 0.1", rets, min_depth=0.1),
        dd_case("inputs bins 5", rets, bins=5),
        dd_case("two recovered one open", THREE),
        dd_case("two recovered one open bins 2", THREE, bins=2),
        dd_case("min depth 0.1", THREE, min_depth=0.1),
        dd_case("min depth 0.2", THREE, min_depth=0.2),
        dd_case("min depth 0.5", THREE, min_depth=0.5),
        dd_case("min depth exactly -10%", [-0.1, 0.2], min_depth=0.1),
        dd_case("min depth exactly -50%", [-0.5, 1.0], min_depth=0.5),
        dd_case("gaps", [0.10, -0.15, NAN, -0.10, NAN, 0.10, 0.20]),
        dd_case("ruin", [0.1, -1.0, 0.5, 0.5], min_depth=1.0),
        dd_case("ruin below -1", [0.1, -1.5, 0.2], bins=2),
        dd_case("first-period loss", [-0.1, -0.1, 0.5]),
        dd_case("exact recovery", [0.0, -0.5, 1.0, 0.1]),
        dd_case("flat at the peak", [0.10, 0.0, 0.0, -0.10, 0.20]),
        dd_case("open episode", [0.05, -0.02, -0.03]),
        dd_case("no drawdown", [0.01, 0.0, 0.02], bins=3),
        dd_case("empty", [], bins=3),
        dd_case("all missing", [NAN]),
        dd_case("one recovered one open", [0.1, -0.2, 0.3, -0.05]),
    ]
    for seed in range(6):
        rng = np.random.default_rng(seed)
        values = rng.normal(0.0005, 0.015, 400).tolist()
        for i in rng.choice(400, 15, replace=False):
            values[int(i)] = NAN
        for min_depth in (0.0, 0.02, 0.1):
            drawdown.append(dd_case(f"seed {seed} min depth {min_depth}", values,
                                    min_depth=min_depth, bins=4 if seed % 2 else None))

    out = {"summaryStats": summary, "drawdownDistribution": drawdown}
    path = HERE / "expected" / "ddstats.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
