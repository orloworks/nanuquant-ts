"""Reference values for shrinkCovMatrix("constant_correlation").

A line-for-line numpy translation of Ledoit & Wolf's covCor.m (shrinkage toward the
constant-correlation matrix, "Honey, I Shrunk the Sample Covariance Matrix", 2004).
Writes expected/ledoit_wolf.json from three series built from inputs.json.

Run from packages/nanuquant-ts:  python3 tests/fixtures/ledoit-wolf-reference.py
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def cov_cor(x: np.ndarray) -> tuple[np.ndarray, float]:
    t, n = x.shape
    x = x - x.mean(axis=0)
    sample = x.T @ x / t
    var = np.diag(sample)
    sqrtvar = np.sqrt(var)
    r_bar = (np.sum(sample / np.outer(sqrtvar, sqrtvar)) - n) / (n * (n - 1))
    prior = r_bar * np.outer(sqrtvar, sqrtvar)
    np.fill_diagonal(prior, var)

    y = x**2
    phi_mat = y.T @ y / t - 2 * (x.T @ x) * sample / t + sample**2
    phi = phi_mat.sum()

    term1 = (x**3).T @ x / t
    help_ = x.T @ x / t
    term2 = np.diag(help_)[:, None] * sample
    term3 = help_ * var[:, None]
    term4 = var[:, None] * sample
    theta_mat = term1 - term2 - term3 + term4
    np.fill_diagonal(theta_mat, 0)
    rho = np.trace(phi_mat) + r_bar * np.sum(np.outer(1 / sqrtvar, sqrtvar) * theta_mat)

    gamma = np.linalg.norm(sample - prior, "fro") ** 2
    shrinkage = max(0.0, min(1.0, (phi - rho) / gamma / t))
    return shrinkage * prior + (1 - shrinkage) * sample, shrinkage


def main() -> None:
    inputs = json.loads((HERE / "inputs.json").read_text())
    r = np.array(inputs["returns"])
    b = np.array(inputs["benchmark"])
    series = np.column_stack([r, b, 0.5 * r + 0.5 * b + 0.002 * np.sin(np.arange(r.size))])
    out = {}
    # A long sample (little shrinkage) and a short one (substantial shrinkage).
    for name, x in (("long", series), ("short", series[:60])):
        sigma, delta = cov_cor(x)
        out[name] = {"series": x.T.tolist(), "shrinkage": delta, "matrix": sigma.tolist()}
    (HERE / "expected" / "ledoit_wolf.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
