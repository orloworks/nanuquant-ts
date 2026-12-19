/**
 * Portable, seeded random numbers, so a seed gives the same draws in every port.
 *
 * The resampling functions draw from this generator rather than `Math.random` so that a
 * seed gives the same draws, and so the same p-values, here and in Python nanuquant.
 *
 * - {@link Xoshiro128} is xoshiro128** 1.1 by David Blackman and Sebastiano Vigna (2018),
 *   public domain (CC0), https://prng.di.unimi.it/xoshiro128starstar.c. Only its `next()`
 *   core is ported. It is all 32-bit arithmetic (`Math.imul`, `>>> 0`).
 * - {@link splitmix64} is Sebastiano Vigna's splitmix64 (2015), public domain,
 *   https://prng.di.unimi.it/splitmix64.c. It derives one seed per resample or path and
 *   fills each xoshiro state. It needs 64-bit arithmetic, so it uses BigInt; it runs once
 *   per stream, never per draw.
 *
 * Draw spec (what any port must reproduce):
 * - `splitmix64(base, i)`: `z = base + (i + 1) * 0x9E3779B97F4A7C15`, then
 *   `z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9`, `z = (z ^ (z >> 27)) * 0x94D049BB133111EB`,
 *   `z ^ (z >> 31)`, all mod 2^64 with logical shifts.
 * - State from seed `s`: `a = splitmix64(s, 0)`, `b = splitmix64(s, 1)`, split low word
 *   first into `[a_lo, a_hi, b_lo, b_hi]`.
 * - `nextInt(bound)`: draw `r` until `r >= 2^32 mod bound`, return `r mod bound`.
 * - `nextDouble()`: `((a >>> 5) * 2^26 + (b >>> 6)) * 2^-53` from two consecutive draws.
 * - `shuffle`: Fisher-Yates, swapping `i` with `nextInt(i + 1)` for `i` from the end down to 1.
 */

import { MetricsError } from '../exceptions';

const MASK64 = (1n << 64n) - 1n;
const GAMMA = 0x9e3779b97f4a7c15n;
const DOUBLE_UNIT = 2 ** -53;

/**
 * Output `index` (from 0) of a splitmix64 stream whose state starts at `base`, as an
 * unsigned 64-bit bigint (Python returns the same bits as a signed int64).
 */
export function splitmix64(base: bigint, index: number | bigint): bigint {
  let z = (base + (BigInt(index) + 1n) * GAMMA) & MASK64;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK64;
  return z ^ (z >> 31n);
}

/**
 * A seed as an unsigned 64-bit bigint: a safe-integer number or a bigint, reduced mod 2^64.
 *
 * @throws TypeError for anything else (booleans, fractions, unsafe integers, strings).
 */
export function toSeed(seed: unknown): bigint {
  if (typeof seed === 'bigint') return BigInt.asUintN(64, seed);
  if (typeof seed === 'number' && Number.isSafeInteger(seed)) return BigInt.asUintN(64, BigInt(seed));
  const got = typeof seed === 'number' ? String(seed) : typeof seed;
  throw new TypeError(`seed must be an int (a safe integer or a bigint), got ${got}`);
}

function rotl(x: number, k: number): number {
  return (x << k) | (x >>> (32 - k));
}

/** xoshiro128** 1.1: `next`, `nextInt`, `nextDouble` and `shuffle`. */
export class Xoshiro128 {
  private s0: number;
  private s1: number;
  private s2: number;
  private s3: number;

  /** State from `seed` (an unsigned 64-bit bigint, see {@link toSeed}). */
  constructor(seed: bigint) {
    const a = splitmix64(seed, 0);
    const b = splitmix64(seed, 1);
    this.s0 = Number(a & 0xffffffffn) | 0;
    this.s1 = Number(a >> 32n) | 0;
    this.s2 = Number(b & 0xffffffffn) | 0;
    this.s3 = Number(b >> 32n) | 0;
  }

  /** The four state words as unsigned 32-bit ints. */
  get state(): [number, number, number, number] {
    return [this.s0 >>> 0, this.s1 >>> 0, this.s2 >>> 0, this.s3 >>> 0];
  }

  /** The next 32-bit output, as an unsigned int. */
  next(): number {
    const s1 = this.s1;
    const result = Math.imul(rotl(Math.imul(s1, 5), 7), 9) >>> 0;
    const t = s1 << 9;
    this.s2 ^= this.s0;
    this.s3 ^= s1;
    this.s1 = s1 ^ this.s2;
    this.s0 ^= this.s3;
    this.s2 ^= t;
    this.s3 = rotl(this.s3, 11);
    return result;
  }

  /** Uniform integer in `[0, bound)`, unbiased by rejection. `bound` in `[1, 2^32)`. */
  nextInt(bound: number): number {
    if (!(Number.isInteger(bound) && bound > 0 && bound <= 0xffffffff)) {
      throw new MetricsError('bound must be in [1, 2^32)');
    }
    const threshold = 4294967296 % bound;
    for (;;) {
      const r = this.next();
      if (r >= threshold) return r % bound;
    }
  }

  /** Uniform double in `[0, 1)` with 53 random bits. */
  nextDouble(): number {
    const a = this.next() >>> 5;
    return (a * 67108864 + (this.next() >>> 6)) * DOUBLE_UNIT;
  }

  /** In-place Fisher-Yates shuffle. */
  shuffle<T>(items: T[]): void {
    for (let i = items.length - 1; i > 0; i--) {
      const j = this.nextInt(i + 1);
      const tmp = items[i];
      items[i] = items[j];
      items[j] = tmp;
    }
  }
}
