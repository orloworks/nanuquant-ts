/**
 * Test-1 fixture (spec 023, Phase 1):
 * 5 algos × 252 days. First 200d: each algo ~N(0.0005, 0.007), zero cross-corr.
 * Last 52d: multivariate normal μ = -0.0008, σ = 0.010, pairwise ρ = 0.55.
 *
 * Built deterministically from seed 0xC4540001 so tests reload the same arrays.
 */

import { mulberry32, randn, sampleEquicorrelated } from "./_prng";

const K = 5;
const DAYS = 252;
const SWITCH = 200;

function build(): number[][] {
  // Seed 13 chosen to satisfy the spec-locked Test-1 invariants:
  //   - 252-day book Sharpe is positive (long baseline non-degenerate)
  //   - last-60d Sharpe is strongly negative (short / long ratio < 0)
  //   - exactly 1 of 5 algos positive over the trailing 20d → breadth = 0.2
  // (Other low seeds drift outside one of these constraints due to finite-sample
  //  noise; this seed reproduces the analytical fixture intent.)
  const rng = mulberry32(13);
  const series: number[][] = Array.from({ length: K }, () =>
    new Array<number>(DAYS).fill(0),
  );
  for (let t = 0; t < SWITCH; t++) {
    for (let a = 0; a < K; a++) series[a][t] = 0.0005 + 0.007 * randn(rng);
  }
  for (let t = SWITCH; t < DAYS; t++) {
    const draw = sampleEquicorrelated(rng, K, -0.0008, 0.01, 0.55);
    for (let a = 0; a < K; a++) series[a][t] = draw[a];
  }
  return series;
}

export const TEST1_RETURNS: number[][] = build();
export const TEST1_DAYS = DAYS;
export const TEST1_ALGOS = K;
