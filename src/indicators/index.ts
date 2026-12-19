/**
 * Technical indicators on price series (port of Python `nanuquant.indicators`).
 *
 * Input is prices, not returns. A missing price (NaN), zero or negative price is
 * treated as missing. Output has the input's length, with NaN wherever Python
 * yields null: windowed indicators are NaN for any window touching a missing price.
 */

import { MetricsError } from '../exceptions';

function checkPeriod(period: number, name = 'period'): number {
  if (!Number.isInteger(period) || period < 1) {
    throw new MetricsError(`${name} must be a positive integer, got ${period}`);
  }
  return period;
}

/** Prices with NaN and non-positive values normalised to NaN. */
function clean(prices: number[]): number[] {
  return prices.map((p) => (p > 0 ? p : NaN));
}

/** One-period simple returns; NaN wherever either price is missing. */
function simpleReturns(x: number[]): number[] {
  return x.map((p, i) => (i === 0 ? NaN : p / x[i - 1] - 1));
}

/** Apply `f` to each full trailing window; NaN for incomplete windows or ones holding NaN. */
function rolling(x: number[], period: number, f: (w: number[]) => number): number[] {
  return x.map((_, i) => {
    if (i < period - 1) return NaN;
    const w = x.slice(i - period + 1, i + 1);
    return w.some(Number.isNaN) ? NaN : f(w);
  });
}

function windowMean(w: number[]): number {
  let s = 0;
  for (const v of w) s += v;
  return s / w.length;
}

/**
 * Exponentially weighted mean, pandas/Polars semantics (ignore_nulls=false):
 * a missing value decays the old weight but emits NaN. NaN until `minSamples`
 * observations have been seen.
 */
function ewmMean(x: number[], alpha: number, adjust: boolean, minSamples: number): number[] {
  const out = new Array<number>(x.length).fill(NaN);
  let mean = NaN;
  let oldWt = 1;
  let nobs = 0;
  const newWt = adjust ? 1 : alpha;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    const observed = !Number.isNaN(v);
    if (Number.isNaN(mean)) {
      if (observed) {
        mean = v;
        oldWt = 1;
      }
    } else {
      oldWt *= 1 - alpha;
      if (observed) {
        mean = (oldWt * mean + newWt * v) / (oldWt + newWt);
        oldWt = adjust ? oldWt + newWt : 1;
      }
    }
    if (observed) nobs++;
    if (observed && nobs >= minSamples) out[i] = mean;
  }
  return out;
}

/** Price itself, with missing and non-positive prices as NaN. */
export function currentPrice(prices: number[]): number[] {
  return clean(prices);
}

/** Simple moving average of price over `period` observations. */
export function sma(prices: number[], period: number): number[] {
  return rolling(clean(prices), checkPeriod(period), windowMean);
}

/**
 * Exponential moving average with `alpha = 2 / (period + 1)`. NaN until `period`
 * prices have been seen. `adjust: false` (default) is the recursive form seeded
 * from the first price; `true` is the finite-history weighted form.
 */
export function ema(prices: number[], period: number, options: { adjust?: boolean } = {}): number[] {
  checkPeriod(period);
  return ewmMean(clean(prices), 2 / (period + 1), options.adjust ?? false, period);
}

/**
 * Relative Strength Index (Wilder smoothing, `alpha = 1 / period`), 0 to 100.
 *
 * `seed: 'zero'` (default) starts smoothing at the first price with a zero change;
 * `'first_change'` starts at the first real change (pandas-ta / Composer), NaN at the
 * first price. A missing price is skipped, so a gap equals removing that row.
 * NaN where the price is missing or average gain and loss are both zero.
 */
export function rsi(
  prices: number[],
  period: number,
  options: { seed?: 'zero' | 'first_change' } = {}
): number[] {
  checkPeriod(period);
  const seed = options.seed ?? 'zero';
  if (seed !== 'zero' && seed !== 'first_change') {
    throw new MetricsError(`unsupported RSI seed '${String(seed)}'; use 'zero' or 'first_change'`);
  }
  const alpha = 1 / period;
  const x = clean(prices);
  const out = new Array<number>(x.length).fill(NaN);
  let last = NaN; // last valid price
  let avgGain = NaN;
  let avgLoss = NaN;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (Number.isNaN(v)) continue;
    const delta = v - last;
    last = v;
    if (Number.isNaN(delta) && seed === 'first_change') continue;
    const gain = delta > 0 ? delta : 0;
    const loss = delta < 0 ? -delta : 0;
    if (Number.isNaN(avgGain)) {
      avgGain = gain;
      avgLoss = loss;
    } else {
      avgGain = (1 - alpha) * avgGain + alpha * gain;
      avgLoss = (1 - alpha) * avgLoss + alpha * loss;
    }
    // gain/0 = Infinity -> 100; 0/0 = NaN stays NaN.
    out[i] = 100 - 100 / (1 + avgGain / avgLoss);
  }
  return out;
}

/** Return over the last `period` observations: `x_t / x_{t-period} - 1`. */
export function cumulativeReturn(
  prices: number[],
  period: number,
  options: { percent?: boolean } = {}
): number[] {
  checkPeriod(period);
  const scale = options.percent ? 100 : 1;
  const x = clean(prices);
  return x.map((p, i) => (i < period ? NaN : (p / x[i - period] - 1) * scale));
}

/**
 * Worst peak-to-trough decline anywhere inside the trailing `period` window, as a
 * positive magnitude (Python `indicators.max_drawdown`). The peak is the running
 * maximum within the window. Any missing price in the window gives NaN.
 */
export function windowMaxDrawdown(
  prices: number[],
  period: number,
  options: { percent?: boolean } = {}
): number[] {
  checkPeriod(period);
  const scale = options.percent ? 100 : 1;
  return rolling(clean(prices), period, (w) => {
    let peak = -Infinity;
    let worst = 0;
    for (const v of w) {
      if (v > peak) peak = v;
      const dd = (peak - v) / peak;
      if (dd > worst) worst = dd;
    }
    return worst * scale;
  });
}

/**
 * Decline from the peak to the current price, as a positive magnitude. Without
 * `period` the peak is the all-time running maximum; with it, the trailing
 * `period` window maximum (NaN until the window is full).
 */
export function currentDrawdown(
  prices: number[],
  period?: number,
  options: { percent?: boolean } = {}
): number[] {
  if (period !== undefined) checkPeriod(period);
  const scale = options.percent ? 100 : 1;
  const x = clean(prices);
  let peaks: number[];
  if (period === undefined) {
    let peak = -Infinity;
    peaks = x.map((v) => (Number.isNaN(v) ? NaN : (peak = v > peak ? v : peak)));
  } else {
    peaks = rolling(x, period, (w) => {
      let m = -Infinity;
      for (const v of w) if (v > m) m = v;
      return m;
    });
  }
  return x.map((v, i) => ((peaks[i] - v) / peaks[i]) * scale);
}

/**
 * Sample standard deviation (ddof=1) of one-period returns over `period` returns
 * (`period + 1` prices). Exactly 0 on a flat window.
 */
export function stdDevReturn(
  prices: number[],
  period: number,
  options: { percent?: boolean; annualize?: boolean; periodsPerYear?: number } = {}
): number[] {
  checkPeriod(period);
  const periodsPerYear = checkPeriod(options.periodsPerYear ?? 252, 'periodsPerYear');
  const factor = (options.percent ? 100 : 1) * (options.annualize ? Math.sqrt(periodsPerYear) : 1);
  return rolling(simpleReturns(clean(prices)), period, (w) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of w) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    // A flat window's dispersion is exactly zero (threshold rules can depend on it).
    if (lo === hi && w.length > 1) return 0;
    const m = windowMean(w);
    let ss = 0;
    for (const v of w) ss += (v - m) * (v - m);
    return Math.sqrt(ss / (w.length - 1)) * factor; // period 1 -> 0/0 = NaN, as in Python
  });
}

/**
 * How cleanly price trends over the trailing window: the R² of a straight-line fit,
 * `corr(window, [0, 1, ..., period - 1])^2`, in [0, 1]. 1 means the prices lie on a
 * straight line (up or down); near 0 means no linear trend. NaN for a flat window
 * (zero variance) or one holding a missing price.
 *
 * @param period - Window length, at least 3.
 */
export function trendClarity(prices: number[], period: number): number[] {
  checkPeriod(period);
  if (period < 3) throw new MetricsError(`period must be at least 3, got ${period}`);
  const xc = Array.from({ length: period }, (_, i) => i - (period - 1) / 2);
  let sxx = 0;
  for (const v of xc) sxx += v * v;
  return rolling(clean(prices), period, (w) => {
    const m = windowMean(w);
    let syy = 0;
    let sxy = 0;
    let flat = true;
    for (let i = 0; i < period; i++) {
      const yc = w[i] - m;
      syy += yc * yc;
      sxy += yc * xc[i];
      if (w[i] !== w[0]) flat = false;
    }
    // Exact flatness: the mean leaves residue, so syy of a constant 0.1 window is ~1e-33.
    return syy > 0 && !flat ? (sxy * sxy) / (sxx * syy) : NaN;
  });
}

/** Arithmetic mean of one-period returns over `period` returns (`period + 1` prices). */
export function movingAverageReturn(
  prices: number[],
  period: number,
  options: { percent?: boolean } = {}
): number[] {
  checkPeriod(period);
  const scale = options.percent ? 100 : 1;
  return rolling(simpleReturns(clean(prices)), period, (w) => windowMean(w) * scale);
}
