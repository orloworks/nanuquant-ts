/**
 * Test-2 fixture: single-algo failure should NOT trigger composite.
 *
 * 5 algos × 252 days, all independent. First 192d each algo ~N(0.0005, 0.007).
 * Last 60d: 4 algos stay healthy ~N(0.0006, 0.007); 1 algo degrades into
 * negative territory ~N(-0.0015, 0.012) so its rolling Sharpe collapses while
 * the other four stay positive. Pairwise correlation remains low (independent).
 */

import { mulberry32, randn } from "./_prng";

const K = 5;
const DAYS = 252;
const SWITCH = 192;

function build(): number[][] {
  const rng = mulberry32(0xc4540002);
  const series: number[][] = Array.from({ length: K }, () =>
    new Array<number>(DAYS).fill(0),
  );
  for (let t = 0; t < SWITCH; t++) {
    for (let a = 0; a < K; a++) series[a][t] = 0.0005 + 0.007 * randn(rng);
  }
  for (let t = SWITCH; t < DAYS; t++) {
    for (let a = 0; a < K; a++) {
      if (a === 0) {
        series[a][t] = -0.0015 + 0.012 * randn(rng);
      } else {
        // High-signal/low-noise so 20-day cumulative stays clearly positive.
        series[a][t] = 0.0025 + 0.004 * randn(rng);
      }
    }
  }
  return series;
}

export const TEST2_RETURNS: number[][] = build();
