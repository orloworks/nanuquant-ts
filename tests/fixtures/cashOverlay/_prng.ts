/**
 * Deterministic seeded PRNG + correlated multivariate normal sampler used to
 * build the spec-023 fixture data. Lives under tests/fixtures so test bodies
 * load static arrays, not seeds — but the arrays themselves are reproducibly
 * generated at module load time by these helpers. Same code → same numbers.
 */

export function mulberry32(seed: number): () => number {
  let s = seed >>> 0;
  return function next(): number {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller standard-normal sample given a uniform PRNG. */
export function randn(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/**
 * Sample one realization from N(mu, Σ) where Σ has unit diagonal and
 * pairwise correlation ρ between every pair. Equivalent to a one-factor
 * model: x_i = mu + sigma × (sqrt(ρ) × f + sqrt(1−ρ) × ε_i).
 */
export function sampleEquicorrelated(
  rng: () => number,
  k: number,
  mu: number,
  sigma: number,
  rho: number,
): number[] {
  const r = Math.max(0, Math.min(1, rho));
  const f = randn(rng);
  const out = new Array<number>(k);
  for (let i = 0; i < k; i++) {
    const e = randn(rng);
    out[i] = mu + sigma * (Math.sqrt(r) * f + Math.sqrt(1 - r) * e);
  }
  return out;
}
