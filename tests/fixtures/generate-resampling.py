#!/usr/bin/env python3
"""Generate tests/fixtures/expected/resampling.json from Python nanuquant 0.11.0.

The RNG draws and resample indices must match bit for bit; the statistics to float
tolerance. Run from the repo root:

    uv run --no-project --with nanuquant==0.11.0 --with numpy --with polars \
        python tests/fixtures/generate-resampling.py
"""

import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from nanuquant._rng import Xoshiro128, splitmix64
from nanuquant.advanced.resampling import (
    _resample_indices,
    bootstrap_mean_difference,
    monte_carlo,
    optimal_block_length,
    path_permutation_drawdown,
    reality_check,
    romano_wolf,
    slice_growth_bootstrap,
    spa_test,
)

MASK64 = (1 << 64) - 1
OUT = Path(__file__).parent / "expected" / "resampling.json"


def clean(value):
    """JSON-safe: NaN as null, Series and arrays as lists, big ints as strings."""
    if isinstance(value, pl.DataFrame):
        return {name: clean(value[name]) for name in value.columns}
    if isinstance(value, pl.Series | np.ndarray):
        return clean(value.to_list() if isinstance(value, pl.Series) else value.tolist())
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.floating):
        return clean(float(value))
    if isinstance(value, np.integer):
        return int(value)
    return value


def result(res) -> dict:
    return clean(res._asdict())


# Inputs (the Python test suite's, plus random ones stored verbatim).
R = [((i * 37) % 101 - 48) / 4000 for i in range(150)]
B = [((i * 53) % 97 - 46) / 5000 for i in range(150)]
AR = [0.0]
for i in range(1, 300):
    AR.append(0.8 * AR[-1] + ((i * 61) % 89 - 44) / 3000)
CANDIDATES = [R, B, [(r + b) / 2 + 0.0004 for r, b in zip(R, B, strict=True)]]
MULTI = [[v - 0.0006 for v in row] for row in CANDIDATES]
rng = np.random.default_rng(2024)
NORMAL = (rng.normal(0.0, 0.01, (5, 120)) + np.array([[0.004], [0.0], [-0.001], [0.0], [-0.02]])).tolist()
WITH_NAN = [list(row) for row in CANDIDATES]
WITH_NAN[0][3] = float("nan")
WITH_NAN[2][10] = float("nan")
WITH_NAN[1][50] = float("nan")
GROWTHS = [0.12, -0.05, 0.3, 0.08, -0.2, 0.15, 0.02, 0.4, -0.1, 0.06]
LENGTHS = [63, 63, 42, 63, 21, 63, 63, 84, 63, 30]
RUIN = [0.05, -0.02, 0.03, -1.5, 0.04, 0.01, -0.03, 0.02, 0.06, -0.01, 0.02, 0.03]

inputs = {
    "R": R,
    "B": B,
    "AR": AR,
    "CANDIDATES": CANDIDATES,
    "MULTI": MULTI,
    "NORMAL": NORMAL,
    "WITH_NAN": WITH_NAN,
    "GROWTHS": GROWTHS,
    "LENGTHS": LENGTHS,
    "RUIN": RUIN,
}

# --- RNG ---
BOUNDS = [1, 2, 3, 10, 16, 1000, 1000000007, 1073741825, 2**31 + 1, 2**32 - 1]
rng_cases = []
for seed in [0, 1, 42, -1, 2**53 - 1, 2**64 - 1]:
    reduced = seed % (1 << 64)
    g = Xoshiro128(reduced)
    case = {
        "seed": str(seed),
        "splitmix64": [str(splitmix64(reduced, i) & MASK64) for i in range(4)],
        "state": list(g._s),
        "next": [g.next() for _ in range(50)],
    }
    g = Xoshiro128(reduced)
    case["doubles"] = [g.next_double() for _ in range(50)]
    case["nextInt"] = {}
    for bound in BOUNDS:
        g = Xoshiro128(reduced)
        case["nextInt"][str(bound)] = [g.next_int(bound) for _ in range(20)]
    g = Xoshiro128(reduced)
    items = list(range(20))
    g.shuffle(items)
    case["shuffle"] = items
    rng_cases.append(case)

# --- resample indices: (nStreams, length, pool, method, block, seed, first) ---
INDEX_CASES = [
    (5, 30, 7, "iid", 1.0, 42, 0),
    (3, 20, 1, "iid", 1.0, 0, 0),
    (4, 25, 10, "circular", 1.0, 42, 0),
    (4, 25, 10, "circular", 4.0, 42, 0),
    (4, 23, 9, "circular", 7.0, 7, 0),
    (3, 40, 40, "circular", 40.0, 3, 0),
    (5, 40, 13, "stationary", 1.0, 42, 0),
    (5, 40, 13, "stationary", 3.7, 42, 0),
    (5, 60, 50, "stationary", 10.0, 1, 0),
    (4, 30, 30, "stationary", 2.5, -1, 0),
    (4, 30, 30, "stationary", 2.5, 2**64 - 1, 0),
    (3, 50, 1000, "stationary", 6.2, 2**53 - 1, 0),
    (3, 50, 1000, "stationary", 6.2, 42, 1000),
    (2, 35, 1000003, "iid", 1.0, 99, 5),
]
index_cases = []
for n_streams, length, pool, method, block, seed, first in INDEX_CASES:
    idx = _resample_indices(n_streams, length, pool, method, block, seed % (1 << 64), first)
    index_cases.append(
        {
            "nStreams": n_streams,
            "length": length,
            "pool": pool,
            "method": method,
            "block": block,
            "seed": str(seed),
            "first": first,
            "indices": idx.ravel().tolist(),
        }
    )

# --- functions ---
s = pl.Series


functions = {
    "optimalBlockLength": {
        name: result(optimal_block_length(s(inputs[name]))) for name in ["R", "B", "AR"]
    },
    "bootstrapMeanDifference": [
        {"options": {}, "result": result(bootstrap_mean_difference(s(R), s(B)))},
        {
            "options": {"method": "circular", "nResamples": 500, "seed": 7},
            "result": result(
                bootstrap_mean_difference(s(R), s(B), method="circular", n_resamples=500, seed=7)
            ),
        },
        {
            "options": {"method": "iid", "nResamples": 500, "confidence": 0.9},
            "result": result(
                bootstrap_mean_difference(s(R), s(B), method="iid", n_resamples=500, confidence=0.9)
            ),
        },
        {
            "options": {"blockLength": 5.5, "nResamples": 300, "periodsPerYear": 52},
            "result": result(
                bootstrap_mean_difference(
                    s(R), s(B), block_length=5.5, n_resamples=300, periods_per_year=52
                )
            ),
        },
    ],
    "sliceGrowthBootstrap": [
        {"options": {}, "result": result(slice_growth_bootstrap(GROWTHS, LENGTHS))},
        {
            "options": {"nResamples": 999, "seed": 3, "confidence": 0.8},
            "result": result(
                slice_growth_bootstrap(GROWTHS, LENGTHS, n_resamples=999, seed=3, confidence=0.8)
            ),
        },
    ],
    "pathPermutationDrawdown": [
        {"options": {}, "result": result(path_permutation_drawdown(GROWTHS, LENGTHS))},
        {
            "options": {"nPermutations": 500, "seed": 11, "periodsPerYear": 12},
            "result": result(
                path_permutation_drawdown(
                    GROWTHS, LENGTHS, n_permutations=500, seed=11, periods_per_year=12
                )
            ),
        },
    ],
}

multiple = []
for name, kw in [
    ("CANDIDATES", {}),
    ("MULTI", {}),
    ("NORMAL", {"n_resamples": 500}),
    ("NORMAL", {"n_resamples": 400, "block_length": 3.0, "seed": 5}),
    ("WITH_NAN", {"n_resamples": 300, "seed": -1}),
]:
    matrix = np.asarray(inputs[name], dtype=float)
    opts = {"nResamples": kw.get("n_resamples"), "blockLength": kw.get("block_length"), "seed": kw.get("seed")}
    multiple.append(
        {
            "input": name,
            "options": {k: (str(v) if k == "seed" else v) for k, v in opts.items() if v is not None},
            "realityCheck": result(reality_check(matrix, **kw)),
            "spaTest": result(spa_test(matrix, **kw)),
            "romanoWolf": result(romano_wolf(matrix, **kw)),
        }
    )
functions["multiple"] = multiple

functions["monteCarlo"] = [
    {"input": "R", "options": {"nSims": 400, "horizon": 60}, "result": result(monte_carlo(s(R), n_sims=400, horizon=60))},
    {
        "input": "R",
        "options": {"nSims": 300, "horizon": 40, "method": "circular", "blockLength": 4.4, "seed": 9},
        "result": result(
            monte_carlo(s(R), n_sims=300, horizon=40, method="circular", block_length=4.4, seed=9)
        ),
    },
    {
        "input": "AR",
        "options": {"nSims": 200, "method": "iid", "percentiles": [0, 2.5, 100], "periodsPerYear": 52},
        "result": result(
            monte_carlo(s(AR), n_sims=200, method="iid", percentiles=(0, 2.5, 100), periods_per_year=52)
        ),
    },
    {
        "input": "RUIN",
        "options": {"nSims": 20, "horizon": 10, "method": "iid", "returnPaths": True},
        "result": result(monte_carlo(s(RUIN), n_sims=20, horizon=10, method="iid", return_paths=True)),
    },
    {
        "input": "R",
        "options": {"nSims": 50, "horizon": 1, "blockLength": 2.0},
        "result": result(monte_carlo(s(R), n_sims=50, horizon=1, block_length=2.0)),
    },
]

OUT.write_text(
    json.dumps(
        {"inputs": clean(inputs), "rng": rng_cases, "indices": index_cases, "functions": functions},
        separators=(",", ":"),
    )
    + "\n"
)
print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
