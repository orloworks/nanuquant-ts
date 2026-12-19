/**
 * Test-3 fixture: drawdown brake fires independently of endogenous signals.
 *
 * 5 algos × 60 days. Days 0-30: each algo ~N(0.0005, 0.007), independent.
 * Days 31-60: each algo returns deterministic -0.004 daily (independent burst).
 * The 20-day breadth window straddles healthy + stressed days at day 60 so
 * `breadthCollapse` stays low; correlations stay near zero (deterministic but
 * uniformly negative — pairwise corr is 0 because variance is 0). The
 * counterfactual equity curve still drops ~12%, so drawdown brake fires.
 *
 * Note: equal-weight portfolio under -0.004 daily for 30 days yields
 *   (1 - 0.004)^30 ≈ 0.8866 → DD ≈ 11.34%, matching the spec's "~12% DD".
 */

import { mulberry32, randn } from "./_prng";

const K = 5;
const DAYS = 60;
const SWITCH = 30;

function build(): number[][] {
  const rng = mulberry32(0xc4540003);
  const series: number[][] = Array.from({ length: K }, () =>
    new Array<number>(DAYS).fill(0),
  );
  for (let t = 0; t < SWITCH; t++) {
    for (let a = 0; a < K; a++) series[a][t] = 0.0005 + 0.007 * randn(rng);
  }
  for (let t = SWITCH; t < DAYS; t++) {
    for (let a = 0; a < K; a++) series[a][t] = -0.004;
  }
  return series;
}

export const TEST3_RETURNS: number[][] = build();
