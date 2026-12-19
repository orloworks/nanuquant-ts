/**
 * Resampling tests: block bootstraps, White's Reality Check, Hansen's SPA, Romano-Wolf
 * stepdown p-values, slice diagnostics for walk-forward results, and Monte Carlo paths.
 * Ported from Python nanuquant's `advanced.resampling`.
 *
 * Every function is seeded and draws from xoshiro128** (`stats/rng`). Resample,
 * permutation or path `b` gets its own stream, seeded with `splitmix64(seed, b)`, so a seed
 * gives the same draws here and in Python nanuquant.
 *
 * Resampling methods (`method`), each on a sample of `n` periods:
 *
 * - `'stationary'` (the default): the stationary bootstrap of Politis & Romano (1994).
 *   Blocks have geometric lengths with mean `L` and wrap around the end of the sample.
 *   Step 0 draws `nextInt(n)`. Each later step draws `nextDouble()`; below `1 / L` it starts
 *   a new block at `nextInt(n)`, otherwise it takes the next period, `(previous + 1) % n`.
 * - `'circular'`: the circular block bootstrap (Politis & Romano 1992). Blocks of `L`
 *   periods, `L` rounded half up, each starting at `nextInt(n)`; the last is truncated.
 * - `'iid'`: every step draws `nextInt(n)`. The block length is ignored.
 *
 * `blockLength` undefined picks `L` with {@link optimalBlockLength}.
 *
 * `seed` must be a safe integer or a bigint; it is reduced modulo 2^64. The index draws are
 * reproducible bit for bit across platforms and ports; statistics computed from them agree
 * to floating-point tolerance. Streams are drawn in chunks to bound memory, and because
 * every stream has its own seed the chunking never changes a result.
 *
 * Every bootstrap and permutation p-value is `(1 + count) / (B + 1)`, where `count` is the
 * resamples at least as extreme as the observed statistic, so a p-value is never 0.
 */

import { InsufficientDataError, MetricsError } from '../exceptions';
import { splitmix64, toSeed, Xoshiro128 } from '../stats/rng';
import { walkForwardWindows } from './oos';
import { alignPair, validateReturns } from './validation';

export type ResampleMethod = 'stationary' | 'circular' | 'iid';
const METHODS: readonly string[] = ['stationary', 'circular', 'iid'];
// optimalBlockLength uses autocovariances up to lag ceil(sqrt(n)) + 5, which needs n >= 11.
const MIN_AUTO_BLOCK = 11;
// The SPA's consistent re-centring threshold uses log(log(n)), which is positive from n = 3.
const MIN_MULTIPLE = 3;
// Statistics that are equal in exact arithmetic can differ in the last bits (terms summed in
// another order, platform log1p); a resample this close to the threshold counts as a tie.
const TIE_TOLERANCE = 1e-12;

/**
 * Tunables, exported for tests only. `chunkElements`: streams are drawn this many index
 * elements at a time, so memory stays flat in the number of resamples or paths.
 */
export const RESAMPLING_INTERNALS = { chunkElements: 1 << 22 };

function checkCount(name: string, value: unknown): number {
  if (typeof value !== 'number' || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an int, got ${typeof value === 'number' ? value : typeof value}`);
  }
  if (value < 1) throw new MetricsError(`${name} must be at least 1, got ${value}`);
  return value;
}

function checkConfidence(confidence: number): void {
  if (!(confidence > 0 && confidence < 1)) throw new MetricsError('confidence must be in (0, 1)');
}

function checkFinite(x: ArrayLike<number>, metric: string): void {
  for (let i = 0; i < x.length; i++) {
    if (!Number.isFinite(x[i])) throw new MetricsError(`${metric}: returns must be finite`);
  }
}

function pValue(count: number, nResamples: number): number {
  return (1 + count) / (nResamples + 1);
}

function isConstant(x: ArrayLike<number>): boolean {
  let lo = Infinity;
  let hi = -Infinity;
  let big = 0;
  for (let i = 0; i < x.length; i++) {
    if (x[i] < lo) lo = x[i];
    if (x[i] > hi) hi = x[i];
    if (Math.abs(x[i]) > big) big = Math.abs(x[i]);
  }
  return hi - lo <= 8 * Number.EPSILON * big;
}

function sumOf(x: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i];
  return s;
}

/** numpy's default ('linear') quantile of an ascending array, with numpy's lerp. */
function sortedQuantile(sorted: Float64Array, q: number): number {
  const virtual = (sorted.length - 1) * q;
  const prev = Math.floor(virtual);
  const a = sorted[prev];
  const b = sorted[Math.min(prev + 1, sorted.length - 1)];
  const t = virtual - prev;
  const diff = b - a;
  return t >= 0.5 ? b - diff * (1 - t) : a + diff * t;
}

function quantiles(values: Float64Array, qs: number[]): number[] {
  const sorted = Float64Array.from(values).sort();
  return qs.map((q) => sortedQuantile(sorted, q));
}

// --- block length ---------------------------------------------------------------------------

/** Result of {@link optimalBlockLength}. */
export interface OptimalBlockLength {
  /** Mean block length for the stationary bootstrap. */
  stationary: number;
  /** Block length for the circular block bootstrap. */
  circular: number;
}

function optimalBlock(x: ArrayLike<number>, metric: string): OptimalBlockLength {
  const n = x.length;
  if (n < MIN_AUTO_BLOCK) throw new InsufficientDataError(MIN_AUTO_BLOCK, n, metric);
  if (isConstant(x)) return { stationary: 1, circular: 1 };
  const m = sumOf(x) / n;
  const e = new Float64Array(n);
  for (let i = 0; i < n; i++) e[i] = x[i] - m;
  const kN = Math.max(5, Math.ceil(Math.sqrt(Math.log10(n))));
  const mMax = Math.ceil(Math.sqrt(n)) + kN;
  const bMax = Math.ceil(Math.min(3 * Math.sqrt(n), n / 3));
  // gamma(k) = (1/n) sum_t e_t e_{t+k}; rho(k) = gamma(k) / gamma(0).
  const acv = new Float64Array(mMax + 1);
  for (let k = 0; k <= mMax; k++) {
    let s = 0;
    for (let t = 0; t < n - k; t++) s += e[t] * e[t + k];
    acv[k] = s / n;
  }
  const critical = 2 * Math.sqrt(Math.log10(n) / n);
  // mHat: the smallest m >= 1 with rho(m + 1), ..., rho(m + K_N) all insignificant.
  let bigM = mMax;
  for (let mm = 1; mm <= mMax - kN; mm++) {
    let quiet = true;
    for (let j = mm + 1; j <= mm + kN && quiet; j++) quiet = Math.abs(acv[j] / acv[0]) < critical;
    if (quiet) {
      bigM = Math.min(2 * mm, mMax);
      break;
    }
  }
  let g = 0;
  let s0 = 0;
  for (let k = 1; k <= bigM; k++) {
    const flatTop = k / bigM <= 0.5 ? 1 : 2 * (1 - k / bigM);
    g += flatTop * k * acv[k];
    s0 += flatTop * acv[k];
  }
  g *= 2;
  const spectrum0 = acv[0] + 2 * s0;
  const bSb = Math.pow((2 * g ** 2) / (2 * spectrum0 ** 2), 1 / 3) * Math.pow(n, 1 / 3);
  const bCb = Math.pow((2 * g ** 2) / ((4 / 3) * spectrum0 ** 2), 1 / 3) * Math.pow(n, 1 / 3);
  return { stationary: Math.min(bSb, bMax), circular: Math.min(bCb, bMax) };
}

/**
 * Automatic block length for the stationary and circular block bootstraps.
 *
 * Politis & White (2004), with the correction of Patton, Politis & White (2009): the
 * flat-top lag window picks a bandwidth from the first run of insignificant
 * autocorrelations, and the block length minimises the asymptotic MSE of the bootstrap
 * variance of the mean. With `e = x - mean(x)`, `gamma(k) = sum_t e_t e_{t+k} / n`.
 *
 * @param returns - The series to resample. NaN values are dropped.
 * @returns Capped at `ceil(min(3 sqrt(n), n / 3))`. The estimate can be below 1 for a
 *   series with no autocorrelation; the resampling functions clamp it to `[1, n]`. A
 *   constant series gets 1.
 * @throws InsufficientDataError with fewer than 11 values.
 * @throws MetricsError if a value is infinite.
 */
export function optimalBlockLength(returns: number[]): OptimalBlockLength {
  const x = validateReturns(returns);
  checkFinite(x, 'optimal_block_length');
  return optimalBlock(x, 'optimal_block_length');
}

/** `L` for `method` on `rows` (one series per row), clamped to `[1, n]`. */
function resolveBlock(
  rows: ArrayLike<number>[],
  method: string,
  blockLength: unknown,
  metric: string
): number {
  if (!METHODS.includes(method)) {
    throw new MetricsError(`method must be one of ${METHODS.join(', ')}, got ${String(method)}`);
  }
  if (method === 'iid') return 1;
  let size: number;
  if (blockLength === undefined || blockLength === null) {
    const pick = method === 'stationary' ? 'stationary' : 'circular';
    let total = 0;
    for (const row of rows) total += optimalBlock(row, metric)[pick];
    size = total / rows.length;
  } else if (typeof blockLength !== 'number') {
    throw new TypeError(`blockLength must be a number, got ${typeof blockLength}`);
  } else if (!(blockLength > 0)) {
    throw new MetricsError('blockLength must be positive');
  } else {
    size = blockLength;
  }
  size = Math.min(Math.max(size, 1), rows[0].length);
  return method === 'circular' ? Math.floor(size + 0.5) : size;
}

// --- index draws ----------------------------------------------------------------------------

/**
 * `nStreams` rows of `length` indices into `[0, pool)`, row-major; row `b` uses the stream
 * seeded with `splitmix64(seed, first + b)`. Exported for tests (the draw-order contract).
 */
export function resampleIndices(
  nStreams: number,
  length: number,
  pool: number,
  method: ResampleMethod,
  block: number,
  seed: bigint,
  first: number = 0
): Int32Array {
  const idx = new Int32Array(nStreams * length);
  const pNew = 1 / block;
  const size = Math.trunc(block);
  for (let b = 0; b < nStreams; b++) {
    const g = new Xoshiro128(splitmix64(seed, first + b));
    const o = b * length;
    if (method === 'iid') {
      for (let t = 0; t < length; t++) idx[o + t] = g.nextInt(pool);
    } else if (method === 'circular') {
      for (let t = 0; t < length; t += size) {
        const start = g.nextInt(pool);
        const width = Math.min(size, length - t);
        for (let w = 0; w < width; w++) idx[o + t + w] = (start + w) % pool;
      }
    } else {
      idx[o] = g.nextInt(pool);
      for (let t = 1; t < length; t++) {
        idx[o + t] = g.nextDouble() < pNew ? g.nextInt(pool) : (idx[o + t - 1] + 1) % pool;
      }
    }
  }
  return idx;
}

/** Calls `visit(first, indices, count)` for consecutive blocks of streams. */
function forEachIndexChunk(
  nStreams: number,
  length: number,
  pool: number,
  method: ResampleMethod,
  block: number,
  seed: bigint,
  perRow: number,
  visit: (first: number, idx: Int32Array, count: number) => void
): void {
  const rows = Math.max(1, Math.floor(RESAMPLING_INTERNALS.chunkElements / perRow));
  for (let first = 0; first < nStreams; first += rows) {
    const count = Math.min(rows, nStreams - first);
    visit(first, resampleIndices(count, length, pool, method, block, seed, first), count);
  }
}

// --- mean difference ------------------------------------------------------------------------

/** Result of {@link bootstrapMeanDifference}. */
export interface MeanDifferenceResult {
  /** One-sided bootstrap p-value of `H0: mean difference <= 0`. */
  pValue: number;
  /** Mean per-period difference, strategy minus baseline. */
  meanDifference: number;
  /** `meanDifference * periodsPerYear`. */
  annualizedDifference: number;
  /** Percentile bootstrap confidence interval of the mean difference. */
  ciLower: number;
  ciUpper: number;
  /** Paired periods used. */
  n: number;
  /** Block length used (1 for `'iid'`). */
  blockLength: number;
}

/**
 * Is the strategy's mean return above the baseline's? A paired block bootstrap test.
 *
 * Resamples the per-period difference `d = strategy - baseline` in blocks, so its serial
 * dependence survives. The p-value centres the resampled means on the observed mean `m`
 * to impose the null: `p = (1 + #{m*_b - m >= m}) / (B + 1)`. The interval is the
 * `(1 - confidence) / 2` and `(1 + confidence) / 2` quantiles (linear interpolation) of the
 * uncentred `m*_b`.
 *
 * @param strategy - Per-period returns. Rows where either series is NaN are dropped and
 *   the rest treated as consecutive.
 * @param baseline - Per-period returns on the same periods.
 * @param options.nResamples - Bootstrap resamples `B`. Default 2000.
 * @param options.method - `'stationary'` (default), `'circular'` or `'iid'`.
 * @param options.blockLength - Mean (stationary) or fixed (circular) block length.
 *   Defaults to {@link optimalBlockLength} of the difference.
 * @param options.confidence - Coverage of the percentile interval. Default 0.95.
 * @param options.seed - Safe integer or bigint, reduced mod 2^64. Default 42.
 * @param options.periodsPerYear - Scale of `annualizedDifference`. Default 252.
 * @throws BenchmarkMismatchError if the lengths differ.
 * @throws InsufficientDataError with fewer than 2 paired periods, or fewer than 11 for an
 *   automatic block length.
 */
export function bootstrapMeanDifference(
  strategy: number[],
  baseline: number[],
  options: {
    nResamples?: number;
    method?: ResampleMethod;
    blockLength?: number;
    confidence?: number;
    seed?: number | bigint;
    periodsPerYear?: number;
  } = {}
): MeanDifferenceResult {
  const metric = 'bootstrap_mean_difference';
  const [s, b] = alignPair(strategy, baseline, { allowEmpty: true });
  const n = s.length;
  const diff = new Float64Array(n);
  for (let i = 0; i < n; i++) diff[i] = s[i] - b[i];
  checkFinite(diff, metric);
  if (n < 2) throw new InsufficientDataError(2, n, metric);
  const nResamples = checkCount('nResamples', options.nResamples ?? 2000);
  const seed = toSeed(options.seed ?? 42);
  const periodsPerYear = checkCount('periodsPerYear', options.periodsPerYear ?? 252);
  const confidence = options.confidence ?? 0.95;
  checkConfidence(confidence);
  const method = options.method ?? 'stationary';
  const block = resolveBlock([diff], method, options.blockLength, metric);

  const means = new Float64Array(nResamples);
  forEachIndexChunk(nResamples, n, n, method, block, seed, n, (first, idx, count) => {
    for (let r = 0; r < count; r++) {
      let acc = 0;
      for (let t = r * n, end = t + n; t < end; t++) acc += diff[idx[t]];
      means[first + r] = acc / n;
    }
  });
  const mean = sumOf(diff) / n;
  let exceed = 0;
  for (let i = 0; i < nResamples; i++) if (means[i] - mean >= mean - TIE_TOLERANCE) exceed++;
  const [ciLower, ciUpper] = quantiles(means, [(1 - confidence) / 2, (1 + confidence) / 2]);
  return {
    pValue: pValue(exceed, nResamples),
    meanDifference: mean,
    annualizedDifference: mean * periodsPerYear,
    ciLower,
    ciUpper,
    n,
    blockLength: block,
  };
}

// --- slices ---------------------------------------------------------------------------------

function checkSlices(growths: number[], lengths: number[], metric: string): void {
  if (growths.length !== lengths.length) {
    throw new MetricsError(`lengths (${lengths.length}) must match growths (${growths.length})`);
  }
  if (growths.length < 2) throw new InsufficientDataError(2, growths.length, metric);
  if (!lengths.every((v) => Number.isInteger(v))) {
    throw new MetricsError('slice lengths must be whole numbers of periods');
  }
  if (lengths.some((v) => v < 1)) throw new MetricsError('slice lengths must be at least 1');
  if (!growths.every((v) => Number.isFinite(v) && v > -1)) {
    throw new MetricsError('slice growths must be finite and above -1');
  }
}

/** Result of {@link sliceGrowthBootstrap}. */
export interface SliceBootstrapResult {
  /** One-sided bootstrap p-value of `H0: chained growth <= 0`. */
  pValue: number;
  /** Chained annualised growth of the slices as given. */
  growth: number;
  /** Percentile bootstrap confidence interval of the chained growth. */
  ciLower: number;
  ciUpper: number;
  /** Resamples drawn. */
  nResamples: number;
}

/**
 * Is a walk-forward chain's growth robust to which slices it got? A slice bootstrap.
 *
 * The statistic is the length-weighted mean log growth `T = sum(len_i log1p(g_i)) /
 * sum(len_i)`; the chained growth is `expm1(T)`. Each resample draws `(growth, length)`
 * pairs with replacement (`nextInt(nSlices)` per draw). The p-value is null-centred,
 * `(1 + #{T*_b - T >= T}) / (B + 1)`, and the interval is `expm1` of the percentile
 * interval of `T*`.
 *
 * @param growths - Each out-of-sample slice's annualised growth (finite, above -1).
 * @param lengths - Each slice's length, a whole number of periods (at least 1).
 * @param options.nResamples - Bootstrap resamples `B`. Default 2000.
 * @param options.confidence - Coverage of the percentile interval. Default 0.95.
 * @param options.seed - Safe integer or bigint, reduced mod 2^64. Default 42.
 * @throws InsufficientDataError with fewer than 2 slices.
 */
export function sliceGrowthBootstrap(
  growths: number[],
  lengths: number[],
  options: { nResamples?: number; confidence?: number; seed?: number | bigint } = {}
): SliceBootstrapResult {
  checkSlices(growths, lengths, 'slice_growth_bootstrap');
  const nResamples = checkCount('nResamples', options.nResamples ?? 2000);
  const seed = toSeed(options.seed ?? 42);
  const confidence = options.confidence ?? 0.95;
  checkConfidence(confidence);
  const ns = growths.length;
  const logs = growths.map(Math.log1p);
  let num = 0;
  let den = 0;
  for (let i = 0; i < ns; i++) {
    num += logs[i] * lengths[i];
    den += lengths[i];
  }
  const stat = num / den;
  const stars = new Float64Array(nResamples);
  let exceed = 0;
  forEachIndexChunk(nResamples, ns, ns, 'iid', 1, seed, ns, (first, idx, count) => {
    for (let r = 0; r < count; r++) {
      let sNum = 0;
      let sDen = 0;
      for (let t = r * ns; t < (r + 1) * ns; t++) {
        sNum += logs[idx[t]] * lengths[idx[t]];
        sDen += lengths[idx[t]];
      }
      const star = sNum / sDen;
      stars[first + r] = star;
      if (star - stat >= stat - TIE_TOLERANCE) exceed++;
    }
  });
  const [lo, hi] = quantiles(stars, [(1 - confidence) / 2, (1 + confidence) / 2]);
  return {
    pValue: pValue(exceed, nResamples),
    growth: Math.expm1(stat),
    ciLower: Math.expm1(lo),
    ciUpper: Math.expm1(hi),
    nResamples,
  };
}

/** Result of {@link pathPermutationDrawdown}. */
export interface PathPermutationResult {
  /** Permutation p-value: small when the realised order drew down less than most orders. */
  pValue: number;
  /** Max drawdown of the slice-level equity path in the realised order (zero or negative). */
  maxDrawdown: number;
  /** Reorderings drawn. */
  nPermutations: number;
}

/**
 * Was the realised order of walk-forward slices unusually smooth? A permutation test.
 *
 * The equity path is `exp(cumsum(log1p(g) * len / periodsPerYear))` from 1.0, and its
 * drawdown is measured from a running peak that starts at 1.0. Final growth does not
 * depend on the order; drawdown does. Under the null that the order is exchangeable,
 * `p = (1 + #{reorderings with a drawdown no deeper}) / (B + 1)`. Reordering `b` is a
 * Fisher-Yates shuffle on the stream seeded with `splitmix64(seed, b)`.
 *
 * @param growths - Each slice's annualised growth (finite, above -1), in time order.
 * @param lengths - Each slice's length, a whole number of periods (at least 1).
 * @param options.nPermutations - Reorderings `B`. Default 1000.
 * @param options.seed - Safe integer or bigint, reduced mod 2^64. Default 42.
 * @param options.periodsPerYear - Converts annualised growth to the slice's window.
 *   Default 252.
 * @throws InsufficientDataError with fewer than 2 slices.
 */
export function pathPermutationDrawdown(
  growths: number[],
  lengths: number[],
  options: { nPermutations?: number; seed?: number | bigint; periodsPerYear?: number } = {}
): PathPermutationResult {
  checkSlices(growths, lengths, 'path_permutation_drawdown');
  const nPermutations = checkCount('nPermutations', options.nPermutations ?? 1000);
  const seed = toSeed(options.seed ?? 42);
  const periodsPerYear = checkCount('periodsPerYear', options.periodsPerYear ?? 252);
  const ns = growths.length;
  const steps = growths.map((g, i) => (Math.log1p(g) * lengths[i]) / periodsPerYear);
  const logDrawdown = (order: number[]): number => {
    let level = 0;
    let peak = 0;
    let low = Infinity;
    for (const i of order) {
      level += steps[i];
      if (level > peak) peak = level;
      if (level - peak < low) low = level - peak;
    }
    return low;
  };
  const identity = Array.from({ length: ns }, (_, i) => i);
  const realised = logDrawdown(identity);
  let noDeeper = 0;
  for (let b = 0; b < nPermutations; b++) {
    const order = identity.slice();
    new Xoshiro128(splitmix64(seed, b)).shuffle(order);
    if (logDrawdown(order) >= realised - TIE_TOLERANCE) noDeeper++;
  }
  return {
    pValue: pValue(noDeeper, nPermutations),
    maxDrawdown: Math.expm1(realised),
    nPermutations,
  };
}

// --- Reality Check, SPA, Romano-Wolf --------------------------------------------------------

interface Candidates {
  /** Excess returns, periods by candidates, row-major (`data[t * k + j]`). */
  data: Float64Array;
  n: number;
  k: number;
  block: number;
}

function candidates(
  excessMatrix: number[][],
  blockLength: number | undefined,
  metric: string,
  studentise: boolean
): Candidates {
  if (!Array.isArray(excessMatrix) || excessMatrix.length === 0 || !excessMatrix.every(Array.isArray)) {
    throw new MetricsError('excess_matrix must be 2-D with one row per candidate');
  }
  const k = excessMatrix.length;
  const total = excessMatrix[0].length;
  if (excessMatrix.some((row) => row.length !== total)) {
    throw new MetricsError('every candidate series must have the same length');
  }
  const kept: number[] = [];
  for (let t = 0; t < total; t++) {
    if (excessMatrix.every((row) => !Number.isNaN(row[t]))) kept.push(t);
  }
  const n = kept.length;
  if (n < MIN_MULTIPLE) {
    let detail = metric;
    if (n < total) {
      const empty = excessMatrix.flatMap((row, j) => (row.every(Number.isNaN) ? [j] : []));
      detail +=
        empty.length > 0
          ? ` (candidates [${empty.join(', ')}] have no values at all)`
          : ` (after dropping ${total - n} periods where a candidate was missing)`;
    }
    throw new InsufficientDataError(MIN_MULTIPLE, n, detail);
  }
  const rows = excessMatrix.map((row) => Float64Array.from(kept, (t) => row[t]));
  for (const row of rows) {
    if (!row.every(Number.isFinite)) throw new MetricsError('excess returns must be finite');
  }
  if (studentise) {
    const constant = rows.flatMap((row, j) => (isConstant(row) ? [j] : []));
    if (constant.length > 0) {
      throw new MetricsError(
        `candidates [${constant.join(', ')}] have constant excess returns, so no standard error ` +
          'to studentise with; drop them before testing'
      );
    }
  }
  const data = new Float64Array(n * k);
  for (let j = 0; j < k; j++) for (let t = 0; t < n; t++) data[t * k + j] = rows[j][t];
  return { data, n, k, block: resolveBlock(rows, 'stationary', blockLength, metric) };
}

/** In-place iterative radix-2 FFT; `re.length` must be a power of two. */
function fft(re: Float64Array, im: Float64Array): void {
  const size = re.length;
  for (let i = 1, j = 0; i < size; i++) {
    let bit = size >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let tmp = re[i];
      re[i] = re[j];
      re[j] = tmp;
      tmp = im[i];
      im[i] = im[j];
      im[j] = tmp;
    }
  }
  const cos = new Float64Array(size >> 1);
  const sin = new Float64Array(size >> 1);
  for (let i = 0; i < size >> 1; i++) {
    cos[i] = Math.cos((2 * Math.PI * i) / size);
    sin[i] = Math.sin((2 * Math.PI * i) / size);
  }
  for (let len = 2; len <= size; len <<= 1) {
    const half = len >> 1;
    const step = size / len;
    for (let i = 0; i < size; i += len) {
      for (let j = 0; j < half; j++) {
        const wr = cos[j * step];
        const wi = -sin[j * step];
        const a = i + j;
        const b = a + half;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

/**
 * Hansen's stationary-bootstrap long-run variance of `sqrt(n) mean` for each column,
 * `gamma_0 + 2 sum_{i=1}^{n-1} kappa(n, i) gamma_i` with `gamma_i = (1/n) sum_t e_t e_{t+i}`
 * and `kappa(n, i) = (1 - i/n) rho^i + (i/n) rho^(n-i)`, `rho = 1 - 1/L`, floored at 0.
 *
 * Python sums the kernel against circular autocovariances with one length-n FFT. Here each
 * column is zero-padded to a power of two `N >= 2n`, which makes its FFT's power spectrum
 * the exact linear autocovariances, and the kernel extended symmetrically over lags
 * `-(n-1)..n-1` is summed against them in the frequency domain (Parseval): the same
 * quantity, in O(N log N) per column.
 */
function longRunVariance(c: Candidates): Float64Array {
  const { data, n, k, block } = c;
  let size = 1;
  while (size < 2 * n) size <<= 1;
  const rho = 1 - 1 / block;
  const vr = new Float64Array(size);
  const vi = new Float64Array(size);
  for (let i = 0; i < n; i++) {
    const w = (1 - i / n) * Math.pow(rho, i) + (i / n) * Math.pow(rho, n - i);
    vr[i] = w;
    if (i > 0) vr[size - i] = w;
  }
  fft(vr, vi);
  const variance = new Float64Array(k);
  const re = new Float64Array(size);
  const im = new Float64Array(size);
  for (let j = 0; j < k; j++) {
    let m = 0;
    for (let t = 0; t < n; t++) m += data[t * k + j];
    m /= n;
    re.fill(0);
    im.fill(0);
    for (let t = 0; t < n; t++) re[t] = data[t * k + j] - m;
    fft(re, im);
    let acc = 0;
    for (let f = 0; f < size; f++) acc += vr[f] * (re[f] * re[f] + im[f] * im[f]);
    variance[j] = Math.max(acc / (size * n), 0);
  }
  return variance;
}

interface SpaSetup {
  /** Mean excess return of each candidate. */
  mean: Float64Array;
  /** `sqrt(omega_k^2 / n)` when studentising, else 1. */
  scale: Float64Array;
  /** Hansen's lower, consistent and upper centrings. */
  centres: [Float64Array, Float64Array, Float64Array];
}

/**
 * Hansen (2005): candidate `k` is scaled by `sqrt(omega_k^2 / n)` from the full sample, for
 * the observed mean and every resample alike (or by 1 without studentising). The centrings
 * are `max(d_k, 0)`, `d_k 1{d_k >= -sqrt(omega_k^2 / n * 2 log log n)}` and `d_k`.
 */
function spaSetup(c: Candidates, studentise: boolean): SpaSetup {
  const { data, n, k } = c;
  const mean = new Float64Array(k);
  for (let t = 0; t < n; t++) for (let j = 0; j < k; j++) mean[j] += data[t * k + j];
  for (let j = 0; j < k; j++) mean[j] /= n;
  const variance = longRunVariance(c);
  const scale = new Float64Array(k);
  const lower = new Float64Array(k);
  const consistent = new Float64Array(k);
  const loglog = 2 * Math.log(Math.log(n));
  for (let j = 0; j < k; j++) {
    scale[j] = studentise ? Math.sqrt(variance[j] / n) : 1;
    lower[j] = Math.max(mean[j], 0);
    consistent[j] = mean[j] >= -Math.sqrt((variance[j] / n) * loglog) ? mean[j] : 0;
  }
  return { mean, scale, centres: [lower, consistent, mean] };
}

/** Calls `visit` with each stationary-bootstrap resample's candidate means, in order. */
function forEachResampleMean(
  c: Candidates,
  nResamples: number,
  seed: bigint,
  visit: (means: Float64Array) => void
): void {
  const { data, n, k, block } = c;
  const means = new Float64Array(k);
  forEachIndexChunk(nResamples, n, n, 'stationary', block, seed, n * k, (_first, idx, count) => {
    for (let r = 0; r < count; r++) {
      means.fill(0);
      for (let t = r * n, end = t + n; t < end; t++) {
        const base = idx[t] * k;
        for (let j = 0; j < k; j++) means[j] += data[base + j];
      }
      for (let j = 0; j < k; j++) means[j] /= n;
      visit(means);
    }
  });
}

/** Options shared by {@link realityCheck}, {@link spaTest} and {@link romanoWolf}. */
export interface MultipleTestOptions {
  /** Bootstrap resamples `B`. Default 1000. */
  nResamples?: number;
  /** Mean block length of the stationary bootstrap. Defaults to the mean over candidates
   * of {@link optimalBlockLength}. */
  blockLength?: number;
  /** Safe integer or bigint, reduced mod 2^64; resample `b` uses `splitmix64(seed, b)`.
   * Default 42. */
  seed?: number | bigint;
}

/** Result of {@link realityCheck}. */
export interface RealityCheckResult {
  /** White's bootstrap p-value of `H0: no candidate beats the benchmark`. */
  pValue: number;
  /** `sqrt(n) * max_k mean_k`, the largest scaled mean excess return. */
  statistic: number;
  nResamples: number;
  /** Mean block length of the stationary bootstrap. */
  blockLength: number;
}

/**
 * White's (2000) Reality Check: does the best of several candidates beat the benchmark?
 *
 * The statistic is `V = max_k sqrt(n) mean_k`. Every resample draws one set of stationary
 * bootstrap indices for all candidates, so their correlation survives, and gives
 * `V*_b = max_k sqrt(n) (mean*_k - mean_k)`; `p = (1 + #{V*_b >= V}) / (B + 1)`. Not
 * studentised, as White defines it ({@link spaTest} is the studentised refinement). `V` is
 * not floored at zero, so candidates that all lose can still get `p < 1`.
 *
 * @param excessMatrix - One row per candidate: its per-period excess return over a common
 *   benchmark (higher is better), all on the same periods. Periods where any candidate is
 *   NaN are dropped.
 * @throws InsufficientDataError with fewer than 3 periods, or fewer than 11 for an
 *   automatic block length.
 */
export function realityCheck(
  excessMatrix: number[][],
  options: MultipleTestOptions = {}
): RealityCheckResult {
  const nResamples = checkCount('nResamples', options.nResamples ?? 1000);
  const seed = toSeed(options.seed ?? 42);
  const c = candidates(excessMatrix, options.blockLength, 'reality_check', false);
  const { mean } = spaSetup(c, false);
  let best = -Infinity;
  for (const m of mean) if (m > best) best = m;
  let exceed = 0;
  forEachResampleMean(c, nResamples, seed, (means) => {
    let top = -Infinity;
    for (let j = 0; j < c.k; j++) if (means[j] - mean[j] > top) top = means[j] - mean[j];
    if (top >= best) exceed++;
  });
  return {
    pValue: pValue(exceed, nResamples),
    statistic: Math.sqrt(c.n) * best,
    nResamples,
    blockLength: c.block,
  };
}

/** Result of {@link spaTest}. */
export interface SpaResult {
  /** Hansen's consistent p-value, the one to report. */
  pValue: number;
  /** Re-centres only candidates with a positive mean. */
  pLower: number;
  /** Re-centres every candidate (White's Reality Check, studentised). */
  pUpper: number;
  /** Hansen's `T = max(max_k sqrt(n) mean_k / omega_k, 0)`. */
  statistic: number;
  nResamples: number;
  /** Mean block length of the stationary bootstrap. */
  blockLength: number;
}

/**
 * Hansen's (2005) test for superior predictive ability.
 *
 * Like {@link realityCheck} but studentised, and less sensitive to poor candidates: a
 * candidate far below the benchmark is not re-centred in the consistent p-value, so adding
 * bad candidates does not make a good one look like luck.
 *
 * `omega_k^2` is the long-run variance of `sqrt(n) mean_k`, Hansen's stationary-bootstrap
 * estimator `gamma_0 + 2 sum_i kappa(n, i) gamma_i` with `kappa(n, i) = (1 - i/n) rho^i +
 * (i/n) rho^(n-i)`, `rho = 1 - 1/L`, from the full sample. Resample `b` gives
 * `T*_b = max(max_k sqrt(n) (mean*_{b,k} - g(mean_k)) / omega_k, 0)` with the same fixed
 * `omega_k`. The centring `g` is `max(mean_k, 0)` for `pLower`, `mean_k` for `pUpper`, and
 * for the consistent `pValue` `mean_k` if `mean_k >= -sqrt(omega_k^2 / n * 2 log log n)`,
 * else 0. Each p-value is `(1 + #{T*_b >= T}) / (B + 1)`; `pLower <= pValue <= pUpper`.
 *
 * @param excessMatrix - One row per candidate, as in {@link realityCheck}.
 * @throws InsufficientDataError with fewer than 3 periods, or fewer than 11 for an
 *   automatic block length.
 * @throws MetricsError if a candidate's excess returns are constant (no standard error).
 */
export function spaTest(excessMatrix: number[][], options: MultipleTestOptions = {}): SpaResult {
  const nResamples = checkCount('nResamples', options.nResamples ?? 1000);
  const seed = toSeed(options.seed ?? 42);
  const c = candidates(excessMatrix, options.blockLength, 'spa_test', true);
  const { mean, scale, centres } = spaSetup(c, true);
  let observed = 0;
  for (let j = 0; j < c.k; j++) observed = Math.max(observed, mean[j] / scale[j]);
  const exceed = [0, 0, 0];
  forEachResampleMean(c, nResamples, seed, (means) => {
    for (let i = 0; i < 3; i++) {
      let top = 0;
      for (let j = 0; j < c.k; j++) top = Math.max(top, (means[j] - centres[i][j]) / scale[j]);
      if (top >= observed) exceed[i]++;
    }
  });
  return {
    pValue: pValue(exceed[1], nResamples),
    pLower: pValue(exceed[0], nResamples),
    pUpper: pValue(exceed[2], nResamples),
    statistic: observed,
    nResamples,
    blockLength: c.block,
  };
}

/** Result of {@link romanoWolf}. */
export interface RomanoWolfResult {
  /** Adjusted p-value of each candidate, in input order. */
  pValues: number[];
  /** Studentised mean excess return `sqrt(n) mean_k / omega_k` of each candidate. */
  statistics: number[];
  nResamples: number;
  /** Mean block length of the stationary bootstrap. */
  blockLength: number;
}

/**
 * Which candidates beat the benchmark? Romano-Wolf stepdown adjusted p-values.
 *
 * The StepM of Romano & Wolf (2005), studentised, with the adjusted p-values of Romano &
 * Wolf (2016). `T_k = sqrt(n) mean_k / omega_k`; resample `b` has `T*_{b,k} = sqrt(n)
 * (mean*_{b,k} - mean_k) / omega_k`, all studentised by the fixed `omega_k` of
 * {@link spaTest}. With candidates ordered `T_(1) >= T_(2) >= ...` (ties keep input order),
 * `p_(j) = max_{i <= j} (1 + #{max_{l >= i} T*_{b,(l)} >= T_(i)}) / (B + 1)`, so adjusted
 * p-values never decrease down the ordering. Rejecting every candidate with `p <= alpha`
 * controls the familywise error rate at `alpha` asymptotically.
 *
 * @param excessMatrix - One row per candidate, as in {@link realityCheck}.
 * @throws InsufficientDataError with fewer than 3 periods, or fewer than 11 for an
 *   automatic block length.
 * @throws MetricsError if a candidate's excess returns are constant (no standard error).
 */
export function romanoWolf(
  excessMatrix: number[][],
  options: MultipleTestOptions = {}
): RomanoWolfResult {
  const nResamples = checkCount('nResamples', options.nResamples ?? 1000);
  const seed = toSeed(options.seed ?? 42);
  const c = candidates(excessMatrix, options.blockLength, 'romano_wolf', true);
  const { mean, scale } = spaSetup(c, true);
  const k = c.k;
  const stat = Array.from(mean, (m, j) => m / scale[j]);
  // Array.prototype.sort is stable, like numpy's argsort(kind="stable").
  const order = stat.map((_, j) => j).sort((a, b) => stat[b] - stat[a]);
  const exceed = new Array<number>(k).fill(0);
  forEachResampleMean(c, nResamples, seed, (means) => {
    let tail = -Infinity;
    for (let j = k - 1; j >= 0; j--) {
      const o = order[j];
      tail = Math.max(tail, (means[o] - mean[o]) / scale[o]);
      if (tail >= stat[o]) exceed[j]++;
    }
  });
  const adjusted = new Array<number>(k);
  let running = 0;
  for (let j = 0; j < k; j++) {
    running = Math.max(running, pValue(exceed[j], nResamples));
    adjusted[order[j]] = running;
  }
  return { pValues: adjusted, statistics: stat, nResamples, blockLength: c.block };
}

// --- Monte Carlo ----------------------------------------------------------------------------

/** Python's `f"{q:g}"`, which names a band column. */
function formatG(q: number): string {
  if (q === 0) return Object.is(q, -0) ? '-0' : '0';
  const [mantissa, exp] = q.toExponential(5).split('e');
  const e = Number(exp);
  const strip = (s: string): string => (s.includes('.') ? s.replace(/\.?0+$/, '') : s);
  if (e < -4 || e >= 6) {
    return `${strip(mantissa)}e${e < 0 ? '-' : '+'}${String(Math.abs(e)).padStart(2, '0')}`;
  }
  return strip(q.toFixed(5 - e));
}

/** Result of {@link monteCarlo}. Returns and drawdowns are decimals. */
export interface MonteCarloResult {
  /** Cumulative return of each path at the horizon. */
  finalReturns: number[];
  /** Deepest drawdown of each path, zero or negative (-0.3 is a 30% drawdown). */
  maxDrawdowns: number[];
  /** Longest run of periods each path spent below its peak. */
  maxDrawdownDurations: number[];
  /** Annualised compound return over annualised volatility, no risk-free rate (0 when the
   * volatility is 0). Not {@link sharpe}. */
  returnToVol: number[];
  /** `day` (0 to horizon; day 0 is the start, all zeros) and one column per percentile,
   * named like Python's `f"p{q:g}"` (`p5`, `p2.5`), of the cumulative return across paths. */
  bands: Record<string, number[]>;
  /** `nSims` rows of `horizon + 1` cumulative returns, only with `returnPaths: true`. */
  paths: number[][] | null;
  /** Block length used (1 for `'iid'`). */
  blockLength: number;
}

/**
 * Bootstrap Monte Carlo paths from historical returns.
 *
 * A path compounds its returns, `wealth = cumprod(max(1 + r, 0))`: a return of -100% or
 * worse is ruin, and the path stays at a cumulative return of -1 from then on. Its drawdown
 * is measured from a running peak that starts at the initial 1.0. Volatility is the sample
 * standard deviation of the path's returns times `sqrt(periodsPerYear)` (0 for a one-period
 * horizon). Paths are simulated in chunks; only the `nSims x (horizon + 1)` cumulative
 * returns, which the bands need, are held in full.
 *
 * @param returns - Historical per-period returns (decimals). NaN values are dropped.
 * @param options.nSims - Paths simulated. Default 10000.
 * @param options.horizon - Periods per path. Defaults to the number of returns.
 * @param options.method - `'stationary'` (default), `'circular'` or `'iid'`.
 * @param options.blockLength - Mean (stationary) or fixed (circular) block length.
 *   Defaults to {@link optimalBlockLength} of the returns.
 * @param options.seed - Safe integer or bigint, reduced mod 2^64; path `s` uses
 *   `splitmix64(seed, s)`. Default 42.
 * @param options.percentiles - Band columns in percent within `[0, 100]`, distinct; linear
 *   interpolation between order statistics. Default `[5, 25, 50, 75, 95]`.
 * @param options.periodsPerYear - Annualisation of `returnToVol`. Default 252.
 * @param options.returnPaths - Also return every path. Default false.
 * @throws EmptySeriesError if no returns remain after dropping NaN.
 * @throws InsufficientDataError with fewer than 11 returns for an automatic block length.
 * @throws TypeError if `nSims`, `horizon`, `periodsPerYear` or `seed` is not an integer.
 * @throws MetricsError for an unknown method, a count below 1, or a bad percentile.
 */
export function monteCarlo(
  returns: number[],
  options: {
    nSims?: number;
    horizon?: number;
    method?: ResampleMethod;
    blockLength?: number;
    seed?: number | bigint;
    percentiles?: number[];
    periodsPerYear?: number;
    returnPaths?: boolean;
  } = {}
): MonteCarloResult {
  const x = validateReturns(returns);
  checkFinite(x, 'monte_carlo');
  const n = x.length;
  const nSims = checkCount('nSims', options.nSims ?? 10_000);
  const periodsPerYear = checkCount('periodsPerYear', options.periodsPerYear ?? 252);
  const horizon = checkCount('horizon', options.horizon ?? n);
  const seed = toSeed(options.seed ?? 42);
  const levels = options.percentiles ?? [5, 25, 50, 75, 95];
  if (!levels.every((q) => typeof q === 'number' && q >= 0 && q <= 100)) {
    throw new MetricsError(`percentiles must be within [0, 100], got [${levels.join(', ')}]`);
  }
  const names = levels.map((q) => `p${formatG(q)}`);
  if (new Set(names).size !== names.length) {
    throw new MetricsError(`percentiles must be distinct, got [${levels.join(', ')}]`);
  }
  const method = options.method ?? 'stationary';
  const block = resolveBlock([x], method, options.blockLength, 'monte_carlo');

  const width = horizon + 1;
  // The one full-size array: the bands need every path's value on every day.
  const paths = new Float64Array(nSims * width);
  const drawdowns = new Array<number>(nSims);
  const longest = new Array<number>(nSims);
  const ratio = new Array<number>(nSims);
  const volScale = Math.sqrt(periodsPerYear);
  forEachIndexChunk(nSims, horizon, n, method, block, seed, horizon, (first, idx, count) => {
    for (let r = 0; r < count; r++) {
      const o = r * horizon;
      let vol = 0;
      if (horizon > 1) {
        let m = 0;
        let lo = Infinity;
        let hi = -Infinity;
        let big = 0;
        for (let t = 0; t < horizon; t++) {
          const v = x[idx[o + t]];
          m += v;
          if (v < lo) lo = v;
          if (v > hi) hi = v;
          if (Math.abs(v) > big) big = Math.abs(v);
        }
        m /= horizon;
        // A flat path has no volatility; summation residue (5e-18 for 0.01s) must not read as some.
        if (hi - lo > 8 * Number.EPSILON * big) {
          let ss = 0;
          for (let t = 0; t < horizon; t++) {
            const d = x[idx[o + t]] - m;
            ss += d * d;
          }
          vol = Math.sqrt(ss / (horizon - 1)) * volScale;
        }
      }
      const row = (first + r) * width;
      let wealth = 1;
      let peak = 1;
      let run = 0;
      let best = 0;
      let low = Infinity;
      for (let t = 0; t < horizon; t++) {
        // Wealth multipliers are floored at 0: a loss beyond -100% is ruin, which stays ruin.
        wealth *= Math.max(1 + x[idx[o + t]], 0);
        if (wealth > peak) peak = wealth;
        run = wealth < peak ? run + 1 : 0;
        if (run > best) best = run;
        if (wealth / peak < low) low = wealth / peak;
        paths[row + t + 1] = wealth - 1;
      }
      const annual = Math.pow(wealth, periodsPerYear / horizon) - 1;
      drawdowns[first + r] = low - 1;
      longest[first + r] = best;
      ratio[first + r] = vol > 0 ? annual / vol : 0;
    }
  });

  const bands: Record<string, number[]> = { day: Array.from({ length: width }, (_, d) => d) };
  const columns = names.map((name) => (bands[name] = new Array<number>(width)));
  const column = new Float64Array(nSims);
  for (let d = 0; d < width; d++) {
    for (let s = 0; s < nSims; s++) column[s] = paths[s * width + d];
    column.sort();
    levels.forEach((q, i) => (columns[i][d] = sortedQuantile(column, q / 100)));
  }
  const finalReturns = new Array<number>(nSims);
  for (let s = 0; s < nSims; s++) finalReturns[s] = paths[s * width + horizon];
  return {
    finalReturns,
    maxDrawdowns: drawdowns,
    maxDrawdownDurations: longest,
    returnToVol: ratio,
    bands,
    paths: options.returnPaths
      ? Array.from({ length: nSims }, (_, s) => Array.from(paths.subarray(s * width, (s + 1) * width)))
      : null,
    blockLength: block,
  };
}

/** Result of {@link monteCarloCalibration}. Per-window arrays follow `windows`. */
export interface MonteCarloCalibration {
  /** `[trainStart, trainEnd, testStart, testEnd]` per window, as {@link walkForwardWindows}. */
  windows: [number, number, number, number][];
  /** Realised cumulative return of each test slice. */
  realized: number[];
  /** Median simulated final return of each window. */
  simulatedMedian: number[];
  /** Mid-rank of the realised return among the simulated final returns, in [0, 1]. */
  pit: number[];
  /** Block length {@link monteCarlo} used in each window. */
  blockLengths: number[];
  /** Share of windows whose realised return lies within the simulated p25 to p75. */
  coverage50: number;
  /** Share of windows whose realised return lies within the simulated p5 to p95. */
  coverage90: number;
  meanPit: number;
  /** Kolmogorov-Smirnov distance of the PIT values from Uniform(0, 1). */
  ksStatistic: number;
}

/**
 * Check whether bootstrap Monte Carlo bands are honest, walk-forward. Each window simulates
 * {@link monteCarlo} on its train slice with a horizon of the test length, then places the
 * realised test return among the simulated final returns (the probability integral
 * transform, PIT).
 *
 * Calibrated simulations give PIT values near Uniform(0, 1): a mean PIT near 0.5, about half
 * the windows inside p25 to p75 and 90% inside p5 to p95. A mean PIT well below 0.5 means
 * the simulation was too optimistic for what followed; coverage below nominal means the
 * bands are too narrow (a regime change, or blocks too short to carry volatility clustering).
 * No p-value is given: windows overlap when `step < test`, so the PIT values are dependent.
 *
 * Window `w` simulates with seed `splitmix64(seed, w)`, so windows draw independently and a
 * seed gives the same result as Python nanuquant's `monte_carlo_calibration`. The realised
 * return compounds `max(1 + r, 0)`, the same ruin floor as the paths.
 *
 * @param returns - Per-period returns (decimals). NaN values are dropped; windows are
 *   positions in the remaining series.
 * @param options.train - Train length (initial length with `mode: 'expanding'`).
 * @param options.test - Test length, which is also the simulation horizon.
 * @param options.step - Advance between windows; default `test`.
 * @param options.embargo - Periods skipped between train and test. Default 0.
 * @param options.mode - `'rolling'` (default) or `'expanding'`.
 * @param options.nSims - Paths per window. Default 2000.
 * @param options.method - `'stationary'` (default), `'circular'` or `'iid'`.
 * @param options.blockLength - Block length; default {@link optimalBlockLength} per train slice.
 * @param options.seed - Safe integer or bigint. Default 42.
 * @throws InsufficientDataError if no walk-forward window fits, or a train slice is shorter
 *   than 11 with an automatic block length.
 * @throws MetricsError for non-finite returns or an invalid window or simulation option.
 *
 * @example
 * ```ts
 * const c = monteCarloCalibration(returns, { train: 756, test: 252, step: 126 });
 * c.coverage90; // near 0.9 when the bands are honest
 * ```
 */
export function monteCarloCalibration(
  returns: number[],
  options: {
    train: number;
    test: number;
    step?: number;
    embargo?: number;
    mode?: 'rolling' | 'expanding';
    nSims?: number;
    method?: ResampleMethod;
    blockLength?: number;
    seed?: number | bigint;
  }
): MonteCarloCalibration {
  const x = validateReturns(returns);
  checkFinite(x, 'monte_carlo_calibration');
  const seed = toSeed(options.seed ?? 42);
  const { train, test, step, embargo, mode } = options;
  const windows = walkForwardWindows(x.length, { train, test, step, embargo, mode });
  if (windows.length === 0) {
    // The shortest series that fits one window.
    const need = train + (embargo ?? 0) + test;
    throw new InsufficientDataError(
      need,
      x.length,
      'monte_carlo_calibration (no walk-forward window fits)'
    );
  }
  const nSims = options.nSims ?? 2000;
  const realized: number[] = [];
  const simulatedMedian: number[] = [];
  const pit: number[] = [];
  const blockLengths: number[] = [];
  let in50 = 0;
  let in90 = 0;
  windows.forEach(([a, b, c, d], w) => {
    const sim = monteCarlo(x.slice(a, b), {
      nSims,
      horizon: d - c,
      method: options.method,
      blockLength: options.blockLength,
      seed: splitmix64(seed, w),
      percentiles: [50],
    });
    let wealth = 1;
    for (let t = c; t < d; t++) wealth *= Math.max(1 + x[t], 0);
    const r = wealth - 1;
    const finals = Float64Array.from(sim.finalReturns).sort();
    let below = 0;
    let equal = 0;
    for (const f of finals) {
      if (f < r) below++;
      else if (f === r) equal++;
    }
    const [p5, p25, p50, p75, p95] = [0.05, 0.25, 0.5, 0.75, 0.95].map((q) =>
      sortedQuantile(finals, q)
    );
    if (p25 <= r && r <= p75) in50++;
    if (p5 <= r && r <= p95) in90++;
    realized.push(r);
    simulatedMedian.push(p50);
    pit.push((below + 0.5 * equal) / nSims);
    blockLengths.push(sim.blockLength);
  });
  const m = windows.length;
  const sorted = [...pit].sort((p, q) => p - q);
  let ks = 0;
  sorted.forEach((u, i) => {
    ks = Math.max(ks, (i + 1) / m - u, u - i / m);
  });
  return {
    windows,
    realized,
    simulatedMedian,
    pit,
    blockLengths,
    coverage50: in50 / m,
    coverage90: in90 / m,
    meanPit: pit.reduce((s, p) => s + p, 0) / m,
    ksStatistic: ks,
  };
}
