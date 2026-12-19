#!/usr/bin/env python3
"""Write expected/wave-b.json: indicators, KDE, histogram range, tail profile,
fragility and the out-of-sample tools, from Python nanuquant.

Run with:
    uv run --no-project --with nanuquant==0.11.0 --with numpy --with polars \
        python tests/fixtures/generate-wave-b.py

Inputs are tests/fixtures/inputs.json plus small hand-made series; nothing is random.
"""

import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from nanuquant import indicators as ind
from nanuquant.core.distribution import kde
from nanuquant.core.timeseries import histogram
from nanuquant.institutional import oos, robustness

NAN = float("nan")
HERE = Path(__file__).parent


def camel(name: str) -> str:
    return re.sub(r"_([a-z0-9])", lambda m: m.group(1).upper(), name)


def safe(value):
    """JSON-safe copy: NaN/None -> null, numpy -> float, dict keys -> camelCase."""
    if isinstance(value, dict):
        return {camel(k): safe(v) for k, v in value.items()}
    if isinstance(value, pl.Series):
        return [safe(v) for v in value.to_list()]
    if isinstance(value, np.ndarray):
        return [safe(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    return value


def month_ends(n: int, start_year: int = 2019) -> list[str]:
    out = []
    y, m = start_year, 1
    for _ in range(n):
        nxt = date(y + (m == 12), m % 12 + 1, 1)
        out.append(date.fromordinal(nxt.toordinal() - 1).isoformat())
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def main() -> None:
    inputs = json.loads((HERE / "inputs.json").read_text())
    rets = np.asarray(inputs["returns"], dtype=float)
    bench = np.asarray(inputs["benchmark"], dtype=float)
    market = (100.0 * np.cumprod(1.0 + rets)).tolist()
    # Leading gap, interior gaps, a zero and a negative print, and a flat window.
    synthetic = [NAN, NAN, 10.0, 10.5, 10.2, NAN, 10.8, 11.0, 0.0, 11.2, 11.2, 11.2, 11.2,
                 11.2, 10.9, -1.0, 10.5, 10.7, NAN, NAN, 10.1, 10.4, 10.9, 11.5, 11.3]
    series = {"market": market, "synthetic": synthetic}
    dates = {"market": inputs["dates"], "synthetic": month_ends(len(synthetic))}
    high = (np.asarray(market) * (1.0 + np.abs(rets))).tolist()
    low = (np.asarray(market) * (1.0 - np.abs(bench) / 2)).tolist()
    # Ties inside the window and a gap.
    hl_synth_high = [5.0, 6.0, 6.0, 4.0, NAN, 7.0, 7.0, 3.0, 2.0, 7.0, 1.0, 1.0, 5.0]
    hl_synth_low = [1.0, 0.5, 2.0, 0.5, 3.0, 0.5, 4.0, 0.2, 0.2, 5.0, 6.0, NAN, 0.1]

    def s(name: str) -> pl.Series:
        return pl.Series(series[name], dtype=pl.Float64)

    def d(name: str) -> pl.Series:
        return pl.Series(dates[name]).str.to_date()

    indicators = []
    for name in series:
        for n in (1, 2, 5, 14):
            indicators.append({"fn": "ema", "input": name, "args": [n], "options": {"seed": "sma"},
                               "expected": safe(ind.ema(s(name), n, seed="sma"))})
            indicators.append({"fn": "rsi", "input": name, "args": [n], "options": {"seed": "sma"},
                               "expected": safe(ind.rsi(s(name), n, seed="sma"))})
        for args in ([], [5, 1.5], [1, 2.0], [3, 2.0]):
            mid, up, lo = ind.bollinger_bands(s(name), *args)
            indicators.append({"fn": "bollingerBands", "input": name, "args": args,
                               "expected": {"middle": safe(mid), "upper": safe(up), "lower": safe(lo)}})
        for fn, py in (("macd", ind.macd), ("ppo", ind.ppo)):
            for args in ([], [3, 6, 4], [2, 5, 1]):
                line, sig, hist = py(s(name), *args)
                indicators.append({"fn": fn, "input": name, "args": args,
                                   "expected": {"line": safe(line), "signal": safe(sig),
                                                "histogram": safe(hist)}})
        for fn, py in (("momentum13612w", ind.momentum_13612w),
                       ("momentum13612u", ind.momentum_13612u),
                       ("sma12Momentum", ind.sma12_momentum)):
            for percent in (False, True):
                indicators.append({"fn": fn, "input": name, "options": {"percent": percent},
                                   "expected": safe(py(s(name), d(name), percent=percent))})

    aroon_inputs = {"market": (high, low), "synthetic": (hl_synth_high, hl_synth_low)}
    aroon = []
    for name, (h, lo) in aroon_inputs.items():
        for args in ([], [1], [3], [14]):
            up, down, osc = ind.aroon(pl.Series(h, dtype=pl.Float64), pl.Series(lo, dtype=pl.Float64), *args)
            aroon.append({"input": name, "args": args,
                          "expected": {"up": safe(up), "down": safe(down), "oscillator": safe(osc)}})

    r = pl.Series(rets)
    kde_cases = []
    for label, data, kwargs in (
        ("returns", rets.tolist(), {}),
        ("returnsPoints", rets.tolist(), {"points": [-0.05, -0.01, 0.0, 0.002, 0.03]}),
        ("returnsBandwidth", rets.tolist(), {"bandwidth": 0.004}),
        ("short", rets[:7].tolist(), {}),
        ("iqrZero", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, -0.02], {}),
    ):
        pts, dens = kde(pl.Series(data, dtype=pl.Float64), **kwargs)
        # Cases on inputs.json returns omit the data; the test reads it from there.
        kde_cases.append({"label": label, "returns": None if label.startswith("returns") else data,
                          "options": kwargs,
                          "expected": {"points": safe(pts), "density": safe(dens)}})

    hist_cases = []
    for bins, density, rng in ((20, False, (-0.03, 0.03)), (7, True, (-0.01, 0.02)),
                               (3, True, (0.0, 0.0)), (1, False, (-1.0, 1.0))):
        df = histogram(r, bins=bins, density=density, range=rng)
        hist_cases.append({"bins": bins, "density": density, "range": list(rng),
                           "expected": safe(df.to_dict(as_series=False))})

    tail = []
    for label, b, q in (("alone", None, 0.95), ("benchmark", bench, 0.95),
                        ("alone90", None, 0.9), ("benchmark80", bench, 0.8),
                        ("short", None, 0.95)):
        data = rets[:30] if label == "short" else rets
        res = robustness.tail_profile(pl.Series(data), None if b is None else pl.Series(b), quantile=q)
        tail.append({"label": label, "benchmark": b is not None, "quantile": q,
                     "n": int(data.shape[0]), "expected": safe(res)})

    frag_inputs = [
        ([0.55, 0.6, 0.5, 0.58], [100, 80, 120, 90]),
        ([0.55, NAN, 0.2, 0.9], [10, 50, 0, 30]),
        ([0.5, 0.52], [1, 3]),
        ((0.5 + rets[:50]).tolist(), (np.arange(50) % 7 + 1).tolist()),
    ]
    fragility = [{"winRates": wr, "counts": c, "expected": safe(robustness.fragility(wr, c))}
                 for wr, c in frag_inputs]
    band_scores = [0.0, 0.149, 0.15, 0.3, 0.35, 0.5, 0.55, 0.7, 0.75, 1.0]
    bands = [{"score": x, "expected": robustness.fragility_band(x)} for x in band_scores]

    # In-sample metric values: 40 windowed Sharpe-like numbers built from inputs.json.
    is_values = (rets[:400].reshape(40, 10).mean(axis=1) / rets[:400].reshape(40, 10).std(axis=1, ddof=1)).tolist()
    is_fat = (rets[:60] * 100).tolist() + [2.5, -3.0]
    iota_inputs = {"windows": is_values, "fat": is_fat, "short": is_values[:6]}
    iota_cases = []
    for label, values in iota_inputs.items():
        for oos_value in (0.3, -0.4, float(np.median(values)), 5.0):
            for method in ("auto", "standard", "robust", "percentile"):
                for n_oos in (63, 252, 600):
                    for lib in (False, True):
                        iota_cases.append({
                            "label": label, "oos": oos_value, "nOos": n_oos,
                            "method": method, "lowerIsBetter": lib,
                            "expected": safe(oos.iota(values, oos_value, n_oos, method=method,
                                                      lower_is_better=lib)),
                        })
    detect = [{"values": v, "expected": safe(oos.detect_distribution(v))}
              for v in (is_values, is_fat, rets.tolist(), is_values[:9])]
    rating_inputs = [-30.0, -2.0, -0.5, 0.0, 0.01, 1.0, 3.2189, 3.3, 25.0]
    ratings = [{"iota": x, "expected": oos.persistence_rating(x)} for x in rating_inputs]
    ci = [{"args": [iv, n_oos, eff], "expected": safe(oos.iota_confidence_interval(iv, n_oos, eff))}
          for iv, n_oos, eff in ((0.0, 252, 4), (0.8, 63, 40), (-1.5, 500, 1), (2.0, 10, 12))]
    ci += [{"args": [0.5, 100, 20, 1.645],
            "expected": safe(oos.iota_confidence_interval(0.5, 100, 20, 1.645))}]

    wf = []
    for n, opts in ((10, {"train": 4, "test": 2}),
                    (1000, {"train": 252, "test": 63}),
                    (1000, {"train": 252, "test": 63, "step": 21, "embargo": 5, "mode": "expanding"}),
                    (30, {"train": 10, "test": 5, "embargo": 3}),
                    (5, {"train": 4, "test": 2})):
        wf.append({"n": n, "options": opts, "expected": safe(oos.walk_forward_windows(n, **opts))})
    kfold = []
    for n, k, emb in ((6, 3, 1), (10, 3, 0), (103, 5, 4), (5, 4, 2), (3, 5, 0)):
        kfold.append({"n": n, "nSplits": k, "embargo": emb,
                      "expected": safe(oos.purged_kfold(n, k, embargo=emb))})

    sharpes = (rets[:24] * 50).tolist()
    sharpes_nan = sharpes[:10] + [NAN, NAN]
    agg = []
    for label, sh, wr, dd in (
        ("full", sharpes, rets[100:124].tolist(), (-np.abs(rets[200:224]) * 5).tolist()),
        ("nan", sharpes_nan, rets[100:112].tolist() + [NAN], None),
        ("one", [NAN, 0.7], None, None),
        ("none", [NAN], None, None),
    ):
        agg.append({"label": label, "sharpes": sh, "returns": wr, "maxDd": dd,
                    "expected": safe(oos.oos_aggregate(sh, wr, dd))})
    decay = []
    for label, tr, te in (
        ("windows", is_values[:20], is_values[20:40]),
        ("gaps", [1.0, NAN, 2.0, 3.0, 4.0], [0.5, 1.0, NAN, 2.0, 3.5]),
        ("twoPairs", [1.0, 2.0, NAN], [0.5, 1.0, 1.0]),
        ("flatTrain", [1.0, 1.0, 1.0, 1.0], [0.2, 0.5, 0.1, 0.4]),
    ):
        decay.append({"label": label, "train": tr, "test": te,
                      "expected": safe(oos.walk_forward_decay(tr, te))})

    out = {
        "inputs": {"series": series, "dates": dates, "aroon": {k: {"high": h, "low": lo} for k, (h, lo) in aroon_inputs.items()}},
        "indicators": indicators,
        "aroon": aroon,
        "kde": kde_cases,
        "histogramRange": hist_cases,
        "tailProfile": tail,
        "fragility": fragility,
        "fragilityBand": bands,
        "iotaInputs": iota_inputs,
        "iota": iota_cases,
        "detectDistribution": detect,
        "persistenceRating": ratings,
        "iotaConfidenceInterval": ci,
        "walkForwardWindows": wf,
        "purgedKfold": kfold,
        "oosAggregate": agg,
        "walkForwardDecay": decay,
    }
    path = HERE / "expected" / "wave-b.json"
    path.write_text(json.dumps(safe(out), allow_nan=False) + "\n")
    print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
