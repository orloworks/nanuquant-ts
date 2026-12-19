#!/usr/bin/env python3
"""Write expected/mccal.json: monte_carlo_calibration from Python nanuquant.

Run with:
    uv run --no-project --with nanuquant==0.15.0 --with numpy --with polars \
        python tests/fixtures/generate-mccal.py

Inputs are the returns and benchmark of tests/fixtures/inputs.json. Every case is seeded,
so the file is reproducible.
"""

import json
from pathlib import Path

import polars as pl

import nanuquant as nq

HERE = Path(__file__).parent
SNAKE = {"nSims": "n_sims", "blockLength": "block_length"}

# (name, input key, options in the TS spelling)
CASES = [
    ("rolling stationary", "returns",
     {"train": 252, "test": 63, "nSims": 500, "seed": 42}),
    ("expanding iid", "returns",
     {"train": 300, "test": 100, "mode": "expanding", "method": "iid", "nSims": 300, "seed": 7}),
    ("circular, fixed block, embargo, overlapping", "returns",
     {"train": 200, "test": 50, "step": 25, "embargo": 5, "method": "circular",
      "blockLength": 5, "nSims": 400, "seed": 3}),
    ("benchmark, default paths", "benchmark", {"train": 500, "test": 100}),
]


def case(name, key, series, options):
    kwargs = {SNAKE.get(k, k): v for k, v in options.items()}
    c = nq.monte_carlo_calibration(pl.Series(series, dtype=pl.Float64), **kwargs)
    return {
        "name": name,
        "returns": key,
        "options": options,
        "windows": [list(w) for w in c.windows],
        "realized": c.realized.to_list(),
        "simulatedMedian": c.simulated_median.to_list(),
        "pit": c.pit.to_list(),
        "blockLengths": c.block_lengths.to_list(),
        "coverage50": c.coverage_50,
        "coverage90": c.coverage_90,
        "meanPit": c.mean_pit,
        "ksStatistic": c.ks_statistic,
    }


def main():
    raw = json.loads((HERE / "inputs.json").read_text())
    inputs = {"returns": raw["returns"], "benchmark": raw["benchmark"]}
    out = {"cases": [case(n, k, inputs[k], o) for n, k, o in CASES]}
    (HERE / "expected" / "mccal.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
