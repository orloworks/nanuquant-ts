/**
 * Technical indicators on price series (port of Python `nanuquant.indicators`).
 *
 * Input is prices, not returns. A missing price (NaN), zero or negative price is
 * treated as missing. Output has the input's length, with NaN wherever Python
 * yields null: windowed indicators are NaN for any window touching a missing price.
 */

import { MetricsError } from '../exceptions';
import { minusMonths, utcDay } from '../core/timeseries';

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

/** Run `kernel` over the present (non-NaN) prices only and put each output back in place. */
function onPresent(x: number[], kernel: (v: number[]) => number[][]): number[][] {
  const idx: number[] = [];
  for (let i = 0; i < x.length; i++) if (!Number.isNaN(x[i])) idx.push(i);
  return kernel(idx.map((i) => x[i])).map((res) => {
    const out = new Array<number>(x.length).fill(NaN);
    for (let k = 0; k < idx.length; k++) out[idx[k]] = res[k];
    return out;
  });
}

/** Full-history EMA seeded with the mean of the first `period` values; NaN before. */
function emaSmaSeeded(v: number[], period: number): number[] {
  const out = new Array<number>(v.length).fill(NaN);
  if (v.length < period) return out;
  const alpha = 2 / (period + 1);
  let prev = 0;
  for (let i = 0; i < period; i++) prev += v[i]; // left to right, as Python's cumsum
  prev /= period;
  out[period - 1] = prev;
  for (let t = period; t < v.length; t++) {
    prev = alpha * v[t] + (1 - alpha) * prev;
    out[t] = prev;
  }
  return out;
}

/** Wilder RSI seeded with the mean gain and loss of the first `period` changes. */
function rsiSmaSeeded(v: number[], period: number): number[] {
  const out = new Array<number>(v.length).fill(NaN);
  if (v.length <= period) return out;
  const value = (g: number, l: number): number => (l === 0 ? 100 : 100 - 100 / (1 + g / l));
  let avgGain = 0;
  let avgLoss = 0;
  for (let i = 1; i <= period; i++) {
    const c = v[i] - v[i - 1];
    if (c > 0) avgGain += c;
    else avgLoss -= c;
  }
  avgGain /= period;
  avgLoss /= period;
  out[period] = value(avgGain, avgLoss);
  for (let i = period + 1; i < v.length; i++) {
    const c = v[i] - v[i - 1];
    avgGain = (avgGain * (period - 1) + (c > 0 ? c : 0)) / period;
    avgLoss = (avgLoss * (period - 1) + (c < 0 ? -c : 0)) / period;
    out[i] = value(avgGain, avgLoss);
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
 *
 * `seed: 'sma'` starts the recursion at the mean of the first `period` prices,
 * placed at the `period`-th price (the TA-Lib convention); a missing price is
 * skipped as if its row were removed. It cannot be combined with `adjust: true`.
 */
export function ema(
  prices: number[],
  period: number,
  options: { adjust?: boolean; seed?: 'first' | 'sma' } = {}
): number[] {
  checkPeriod(period);
  const seed = options.seed ?? 'first';
  if (seed !== 'first' && seed !== 'sma') {
    throw new MetricsError(`unsupported EMA seed '${String(seed)}'; use 'first' or 'sma'`);
  }
  if (seed === 'sma') {
    if (options.adjust) {
      throw new MetricsError("seed 'sma' is the recursive form; it cannot be used with adjust: true");
    }
    return onPresent(clean(prices), (v) => [emaSmaSeeded(v, period)])[0];
  }
  return ewmMean(clean(prices), 2 / (period + 1), options.adjust ?? false, period);
}

/**
 * Relative Strength Index (Wilder smoothing, `alpha = 1 / period`), 0 to 100.
 *
 * `seed: 'zero'` (default) starts smoothing at the first price with a zero change;
 * `'first_change'` starts at the first real change (as pandas-ta does), NaN at the
 * first price. A missing price is skipped, so a gap equals removing that row.
 * NaN where the price is missing or average gain and loss are both zero.
 *
 * `seed: 'sma'` seeds both averages with the plain mean of the first `period`
 * changes, then smooths with `avg = (avg * (period - 1) + x) / period`. The first
 * value is the seed itself, at price `period` (Wilder 1978, as TA-Lib), and it is
 * 100 whenever the average loss is 0, a flat series included.
 */
export function rsi(
  prices: number[],
  period: number,
  options: { seed?: 'zero' | 'first_change' | 'sma' } = {}
): number[] {
  checkPeriod(period);
  const seed = options.seed ?? 'zero';
  if (seed !== 'zero' && seed !== 'first_change' && seed !== 'sma') {
    throw new MetricsError(
      `unsupported RSI seed '${String(seed)}'; use 'zero', 'first_change' or 'sma'`
    );
  }
  if (seed === 'sma') return onPresent(clean(prices), (v) => [rsiSmaSeeded(v, period)])[0];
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

/**
 * Bollinger bands: the SMA and the SMA plus or minus `k` population standard
 * deviations (ddof=0), as Bollinger defines them. A flat window has zero width.
 *
 * @param period - Window length. The first `period - 1` values are NaN.
 * @param k - Band width in population standard deviations.
 */
export function bollingerBands(
  prices: number[],
  period = 20,
  k = 2
): { middle: number[]; upper: number[]; lower: number[] } {
  checkPeriod(period);
  const x = clean(prices);
  const width = rolling(x, period, (w) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of w) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (lo === hi) return 0; // exactly flat: no residue from the variance
    const m = windowMean(w);
    let ss = 0;
    for (const v of w) ss += (v - m) * (v - m);
    return Math.sqrt(ss / w.length);
  });
  const middle = rolling(x, period, windowMean);
  return {
    middle,
    upper: middle.map((m, i) => m + width[i] * k),
    lower: middle.map((m, i) => m + width[i] * -k),
  };
}

/** MACD or PPO line, its signal line and the histogram, over present prices. */
function oscillator(
  prices: number[],
  fast: number,
  slow: number,
  signal: number,
  percentOfSlow: boolean
): { line: number[]; signal: number[]; histogram: number[] } {
  checkPeriod(fast, 'fast');
  checkPeriod(slow, 'slow');
  checkPeriod(signal, 'signal');
  if (fast >= slow) {
    throw new MetricsError(`fast must be shorter than slow, got fast=${fast}, slow=${slow}`);
  }
  const [line, sig] = onPresent(clean(prices), (v) => {
    const f = emaSmaSeeded(v, fast);
    const s = emaSmaSeeded(v, slow);
    const ln = f.map((fv, i) => (percentOfSlow ? ((fv - s[i]) / s[i]) * 100 : fv - s[i]));
    const sg = new Array<number>(v.length).fill(NaN);
    // The line starts at the slow EMA's seed; the signal seeds on its first `signal` values.
    if (v.length >= slow) {
      emaSmaSeeded(ln.slice(slow - 1), signal).forEach((e, i) => (sg[slow - 1 + i] = e));
    }
    return [ln, sg];
  });
  return { line, signal: sig, histogram: line.map((l, i) => l - sig[i]) };
}

/**
 * Moving Average Convergence Divergence: `line = EMA_fast - EMA_slow`,
 * `signal = EMA_signal(line)`, `histogram = line - signal`. Every EMA is
 * full-history and SMA-seeded (`ema(..., { seed: 'sma' })`); the signal EMA seeds on
 * the first `signal` values of the line. A missing price is skipped as if its row
 * were removed. The line is NaN for the first `slow - 1` prices and the signal for
 * the first `slow + signal - 2`.
 *
 * @throws MetricsError unless `fast < slow` and all three are positive integers.
 */
export function macd(
  prices: number[],
  fast = 12,
  slow = 26,
  signal = 9
): { line: number[]; signal: number[]; histogram: number[] } {
  return oscillator(prices, fast, slow, signal, false);
}

/**
 * Percentage Price Oscillator: {@link macd} with
 * `line = (EMA_fast - EMA_slow) / EMA_slow * 100`, in percent.
 */
export function ppo(
  prices: number[],
  fast = 12,
  slow = 26,
  signal = 9
): { line: number[]; signal: number[]; histogram: number[] } {
  return oscillator(prices, fast, slow, signal, true);
}

/** UTC calendar days of `dates`, checked to be valid, sorted and as long as `prices`. */
function checkedDays(prices: number[], dates: Date[]): number[] {
  if (dates.length !== prices.length) {
    throw new MetricsError(`dates has ${dates.length} rows, prices has ${prices.length}`);
  }
  for (const d of dates) {
    if (d === null || d === undefined) throw new MetricsError('dates must not contain nulls');
    if (!(d instanceof Date)) throw new TypeError(`dates must be Date objects, got ${typeof d}`);
    if (Number.isNaN(d.getTime())) throw new MetricsError('dates must not contain invalid dates');
  }
  for (let i = 1; i < dates.length; i++) {
    if (dates[i].getTime() < dates[i - 1].getTime()) {
      throw new MetricsError('dates must be sorted ascending');
    }
  }
  return dates.map((d) => utcDay(d.getTime()));
}

/**
 * `P_m` for m = 0..12: the price on the latest date on or before `m` calendar months
 * earlier (clamped to the month's last day), a missing price there falling back to
 * the last earlier one; NaN when the history does not reach back that far.
 */
function monthsAgo(prices: number[], dates: Date[]): number[][] {
  const days = checkedDays(prices, dates);
  const x = clean(prices);
  const filled: number[] = [];
  let last = NaN;
  for (const v of x) filled.push((last = Number.isNaN(v) ? last : v));
  const out: number[][] = [x];
  for (let m = 1; m <= 12; m++) {
    const p = new Array<number>(x.length).fill(NaN);
    let j = -1; // last index with day <= target; targets rise with i, so j only moves forward
    for (let i = 0; i < x.length; i++) {
      const d = dates[i];
      const target = minusMonths(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate(), m);
      while (j + 1 < x.length && days[j + 1] <= target) j++;
      if (j >= 0) p[i] = filled[j];
    }
    out.push(p);
  }
  return out;
}

/**
 * Weighted 13612 momentum (Keller & Keuning 2014): `12 r1 + 4 r3 + 2 r6 + r12`, the
 * sum of four annualized returns, as a fraction. `r_m = P_0 / P_m - 1`, where `P_m`
 * is the price on the latest date on or before `m` calendar months earlier (Mar 31
 * minus one month is Feb 28/29). NaN until the history reaches back 12 months.
 *
 * @param dates - The date of each price, sorted ascending; compared by UTC calendar day.
 * @param options.percent - Express in percent (x100).
 * @throws MetricsError if `dates` differ in length from `prices`, are unsorted, or hold
 *   a null or invalid date.
 */
export function momentum13612w(
  prices: number[],
  dates: Date[],
  options: { percent?: boolean } = {}
): number[] {
  const p = monthsAgo(prices, dates);
  const scale = options.percent ? 100 : 1;
  const r = (m: number, i: number): number => p[0][i] / p[m][i] - 1;
  return p[0].map((_, i) => (r(1, i) * 12 + r(3, i) * 4 + r(6, i) * 2 + r(12, i)) * scale);
}

/** Unweighted 13612 momentum, `(r1 + r3 + r6 + r12) / 4`; see {@link momentum13612w}. */
export function momentum13612u(
  prices: number[],
  dates: Date[],
  options: { percent?: boolean } = {}
): number[] {
  const p = monthsAgo(prices, dates);
  const scale = options.percent ? 100 : 1;
  const r = (m: number, i: number): number => p[0][i] / p[m][i] - 1;
  return p[0].map((_, i) => (r(1, i) + r(3, i) + r(6, i) + r(12, i)) * (scale / 4));
}

/**
 * Price against its 13 month-end average: `13 P_0 / sum(P_0..P_12) - 1`, with `P_m` as
 * in {@link momentum13612w}. 0 for a flat series; NaN until the history reaches back
 * 12 months.
 */
export function sma12Momentum(
  prices: number[],
  dates: Date[],
  options: { percent?: boolean } = {}
): number[] {
  const p = monthsAgo(prices, dates);
  const scale = options.percent ? 100 : 1;
  return p[0].map((x, i) => {
    let total = x;
    for (let m = 1; m <= 12; m++) total += p[m][i];
    return ((x * 13) / total - 1) * scale;
  });
}

/** `100 * (period - bars since the extreme) / period` over `period + 1` prices; ties go to the newest. */
function aroonLine(x: number[], period: number, highest: boolean): number[] {
  return x.map((_, i) => {
    if (i < period) return NaN;
    let best = NaN;
    let since = 0;
    for (let k = 0; k <= period; k++) {
      const v = x[i - k];
      if (Number.isNaN(v)) return NaN;
      if (Number.isNaN(best) || (highest ? v > best : v < best)) {
        best = v;
        since = k;
      }
    }
    return (100 * (period - since)) / period;
  });
}

/**
 * Aroon up, down and oscillator. `up = 100 * (period - bars since the highest high) /
 * period` over the last `period + 1` bars; on a tie the most recent bar counts. `down`
 * is the same on the lowest low, and `oscillator = up - down`. NaN until `period + 1`
 * bars are available, and wherever a bar in the window is missing.
 *
 * @throws MetricsError if `high` and `low` differ in length.
 */
export function aroon(
  high: number[],
  low: number[],
  period = 25
): { up: number[]; down: number[]; oscillator: number[] } {
  checkPeriod(period);
  if (high.length !== low.length) {
    throw new MetricsError(`high has ${high.length} rows, low has ${low.length}`);
  }
  const up = aroonLine(clean(high), period, true);
  const down = aroonLine(clean(low), period, false);
  return { up, down, oscillator: up.map((u, i) => u - down[i]) };
}
