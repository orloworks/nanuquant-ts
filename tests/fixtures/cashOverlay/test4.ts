/**
 * Test-4 fixture: counterfactual vs live equity feedback test.
 *
 * 5 algos × 60 days. Days 0-30 healthy ~N(0.0005, 0.007); days 31-60 each
 * algo returns -0.004 daily. Equal-weight portfolio. Apply overlay = 0.5 from
 * day 30 onward (no overlay before).
 *
 * counterfactual DD on day 60: (1-0.004)^30 ≈ 0.8866 → ~11.3%
 * live DD on day 60 with 50% overlay: (1 - 0.004*0.5)^30 = (1-0.002)^30 ≈
 *   0.94175 → ~5.83% (matches spec's "≈ 6%")
 */

import { mulberry32, randn } from "./_prng";

const K = 5;
const DAYS = 60;
const SWITCH = 30;

function build(): number[][] {
  const rng = mulberry32(0xc4540004);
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

export const TEST4_RETURNS: number[][] = build();
export const TEST4_OVERLAY = 0.5;
export const TEST4_OVERLAY_START_DAY = SWITCH;
