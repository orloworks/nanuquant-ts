/**
 * Timeseries analysis for nanuquant.
 *
 * This module provides functions that return arrays rather than scalars,
 * designed for visualization and multi-period analysis. Dated functions bucket
 * each date by its UTC calendar day by default, so `new Date('2024-01-31')` is in January.
 */

import { sum, mean, std, quantile, min as iterMin, max as iterMax } from './utils';
import { MetricsError } from '../exceptions';
import { validateReturns } from './validation';
import { geometricMean, skewness, kurtosis } from './distribution';

/** Use UTC calendar boundaries by default, or local calendar days with utc: false. */
export interface CalendarOptions {
  utc?: boolean;
}

// Project local calendar fields onto UTC for the existing ISO week and period keys.
function calendarDate(date: Date, utc = true): Date {
  if (utc) return date;
  return new Date(Date.UTC(date.getFullYear(), date.getMonth(), date.getDate(),
    date.getHours(), date.getMinutes(), date.getSeconds(), date.getMilliseconds()));
}

/**
 * Drop missing (NaN) returns together with their dates and order the rest
 * chronologically, so period tables come out in date order.
 *
 * @throws Error if returns and dates have different lengths.
 */
function alignDates(returns: number[], dates: Date[], utc = true): [number[], Date[]] {
  if (returns.length !== dates.length) {
    throw new Error('Returns and dates must have the same length');
  }
  validateReturns(returns, { allowEmpty: true, dropNaN: false });
  const idx: number[] = [];
  for (let i = 0; i < returns.length; i++) {
    if (!Number.isNaN(returns[i])) idx.push(i);
  }
  idx.sort((a, b) => dates[a].getTime() - dates[b].getTime()); // stable
  return [idx.map((i) => returns[i]), idx.map((i) => calendarDate(dates[i], utc))];
}

/**
 * Histogram result type.
 */
export interface HistogramBin {
  binStart: number;
  binEnd: number;
  binCenter: number;
  count: number;
  frequency: number;
  density?: number;
}

/**
 * Summary of a sample from {@link summaryStats}. With no values, count is 0 and
 * every other number is 0.
 */
export interface SummaryStats {
  mean: number;
  /** Sample standard deviation (ddof=1); 0 below 2 values. */
  std: number;
  min: number;
  max: number;
  count: number;
  /** 50th percentile (linear interpolation, numpy's default method). */
  median: number;
  /** 5th percentile (linear interpolation). */
  p5: number;
  /** 95th percentile (linear interpolation). */
  p95: number;
  /** Share of values strictly above 0 (a zero counts in the denominator). */
  pctPositive: number;
  /** {@link skewness} of the values; 0 below 3 values and when all values are equal. */
  skew: number;
  /** {@link kurtosis} (excess) of the values; 0 below 4 values and when all values are equal. */
  kurtosis: number;
  /** `histogram(values, { bins })`, only when `bins` is given ([] with no values). */
  histogram?: HistogramBin[];
}

/**
 * Period statistics type: {@link summaryStats} of the period's values, plus the
 * values and their IQR outliers. A field with no values to compute it from is 0.
 */
export interface PeriodStats extends SummaryStats {
  values: number[];
  outliers: number[];
}

/**
 * Distribution result type.
 */
export interface DistributionResult {
  Daily?: PeriodStats;
  Weekly?: PeriodStats;
  Monthly?: PeriodStats;
  Quarterly?: PeriodStats;
  Yearly?: PeriodStats;
}

/**
 * Monthly returns matrix type.
 */
export interface MonthlyReturnsMatrix {
  months: number[];
  years: number[];
  data: Map<string, number>; // "year-month" -> return
}

/**
 * Period return type for YTD/MTD/WTD/QTD.
 */
export interface PeriodReturn {
  period: string;
  return: number;
  startDate?: Date;
  endDate?: Date;
}

/**
 * Calculate cumulative compounded returns (equity curve).
 *
 * @param returns - Period returns.
 * @returns Array of cumulative returns (growth from $1).
 *
 * @example
 * ```ts
 * const returns = [0.01, 0.02, -0.01, 0.03];
 * cumulativeReturns(returns);
 * // [0.01, 0.0302, 0.019898, 0.050495]
 * ```
 */
export function cumulativeReturns(returns: number[]): number[] {
  validateReturns(returns, { allowEmpty: true, dropNaN: false });

  // Same length as the input: a missing return is NaN and compounding carries on past it.
  const result: number[] = [];
  let wealth = 1;
  for (const r of returns) {
    if (Number.isNaN(r)) {
      result.push(NaN);
    } else {
      wealth *= 1 + r;
      result.push(wealth - 1);
    }
  }
  return result;
}

/**
 * Alias for cumulativeReturns.
 *
 * @param returns - Period returns.
 * @returns Array of cumulative returns (equity curve).
 */
export function equityCurve(returns: number[]): number[] {
  return cumulativeReturns(returns);
}

/**
 * Convert simple returns to log returns.
 *
 * @param returns - Simple returns (e.g., 0.05 for 5%).
 * @returns Log returns: ln(1 + r).
 *
 * @example
 * ```ts
 * const simple = [0.05, -0.03, 0.02];
 * logReturns(simple);
 * // [0.0488, -0.0305, 0.0198]
 * ```
 */
export function logReturns(returns: number[]): number[];
export function logReturns(returns: number[], options?: { preserveMissing?: boolean }): number[];
export function logReturns(returns: number[], options: { preserveMissing?: boolean } = {}): number[] {
  const validated = validateReturns(returns, { allowEmpty: true, dropNaN: !options.preserveMissing });

  return validated.map((r) => {
    if (r <= -1) {
      return -Infinity;
    }
    return Math.log(1 + r);
  });
}

/**
 * Convert log returns to simple returns.
 *
 * @param logRets - Log returns.
 * @returns Simple returns: exp(r) - 1.
 *
 * @example
 * ```ts
 * const log = [0.0488, -0.0305, 0.0198];
 * simpleReturns(log);
 * // [0.05, -0.03, 0.02]
 * ```
 */
export function simpleReturns(logRets: number[]): number[];
export function simpleReturns(logRets: number[], options?: { preserveMissing?: boolean }): number[];
export function simpleReturns(logRets: number[], options: { preserveMissing?: boolean } = {}): number[] {
  const validated = validateReturns(logRets, { allowEmpty: true, dropNaN: !options.preserveMissing });

  return validated.map((r) => Math.exp(r) - 1);
}

/**
 * Calculate histogram of returns for distribution visualization.
 *
 * @param returns - Period returns.
 * @param options - Optional parameters.
 * @param options.bins - Number of bins. Default: 50.
 * @param options.density - If true, normalize to density (area sums to 1). Default: false.
 * @param options.range - `[lo, hi]` edges to bin over instead of the data's own min and
 *   max, e.g. to share bins across several series. Bin `i` spans `lo + i*width` to
 *   `lo + (i+1)*width` with `width = (hi - lo) / bins` (1 when `hi == lo`); a value
 *   outside the range is counted in the nearest end bin. Non-finite values are skipped,
 *   and every one of the `bins` bins is returned, even with no data.
 * @returns Array of histogram bins.
 * @throws MetricsError with `range` if `bins < 1` or the range is not finite with `lo <= hi`.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, -0.01, 0.02];
 * histogram(returns, { bins: 5 });
 * ```
 */
export function histogram(
  returns: number[],
  options: { bins?: number; density?: boolean; range?: [number, number] } = {}
): HistogramBin[] {
  const validated = validateReturns(returns, { allowEmpty: true });
  const { bins = 50, density = false, range } = options;
  if (range !== undefined) return rangeHistogram(validated, bins, density, range);

  if (validated.length === 0) {
    return [];
  }

  const minVal = iterMin(validated);
  const maxVal = iterMax(validated);

  // Handle edge case where all values are the same
  if (minVal === maxVal) {
    const bin: HistogramBin = {
      binStart: minVal - 0.5,
      binEnd: maxVal + 0.5,
      binCenter: minVal,
      count: validated.length,
      frequency: 1.0,
    };
    if (density) {
      bin.density = 1.0;
    }
    return [bin];
  }

  const binWidth = (maxVal - minVal) / bins;
  const result: HistogramBin[] = [];
  const total = validated.length;

  // Initialize bins
  for (let i = 0; i < bins; i++) {
    const binStart = minVal + i * binWidth;
    const binEnd = binStart + binWidth;
    result.push({
      binStart,
      binEnd,
      binCenter: (binStart + binEnd) / 2,
      count: 0,
      frequency: 0,
    });
  }

  // Count values in each bin
  for (const value of validated) {
    let binIndex = Math.floor((value - minVal) / binWidth);
    // Handle edge case where value equals maxVal
    if (binIndex >= bins) {
      binIndex = bins - 1;
    }
    result[binIndex].count++;
  }

  // Calculate frequency and optionally density
  for (const bin of result) {
    bin.frequency = bin.count / total;
    if (density) {
      bin.density = bin.frequency / binWidth;
    }
  }

  return result;
}

/** {@link histogram} over fixed edges, out-of-range values clamped into the end bins. */
function rangeHistogram(
  returns: number[],
  bins: number,
  density: boolean,
  range: [number, number]
): HistogramBin[] {
  if (!Number.isInteger(bins) || bins < 1) {
    throw new MetricsError(`bins must be a positive integer, got ${bins}`);
  }
  const [lo, hi] = range;
  if (!(Number.isFinite(lo) && Number.isFinite(hi) && hi >= lo)) {
    throw new MetricsError(`range must be finite [lo, hi] with lo <= hi, got [${lo}, ${hi}]`);
  }
  const values = returns.filter(Number.isFinite);
  const width = hi > lo ? (hi - lo) / bins : 1;
  const counts = new Array<number>(bins).fill(0);
  for (const v of values) {
    counts[Math.min(Math.max(Math.floor((v - lo) / width), 0), bins - 1)]++;
  }
  const total = Math.max(values.length, 1);
  return counts.map((count, i) => {
    const binStart = lo + width * i;
    const bin: HistogramBin = {
      binStart,
      binEnd: lo + width * (i + 1),
      binCenter: binStart + width / 2,
      count,
      frequency: count / total,
    };
    if (density) bin.density = bin.frequency / width;
    return bin;
  });
}

/**
 * Identify outliers using IQR method.
 *
 * @param values - Array of values.
 * @returns Array of outlier values.
 */
function identifyOutliersIQR(values: number[]): number[] {
  if (values.length < 4) {
    return [];
  }

  const q1 = quantile(values, 0.25);
  const q3 = quantile(values, 0.75);
  const iqr = q3 - q1;
  const lowerBound = q1 - 1.5 * iqr;
  const upperBound = q3 + 1.5 * iqr;

  return values.filter((v) => v < lowerBound || v > upperBound);
}

/** Throw unless `bins` is undefined or a positive integer. */
function checkBins(bins: number | undefined): void {
  if (bins !== undefined && (!Number.isInteger(bins) || bins < 1)) {
    throw new MetricsError(`bins must be a positive integer, got ${bins}`);
  }
}

/**
 * Summarise a sample: count, moments, extremes and percentiles.
 *
 * @param values - The sample. NaN values are dropped first.
 * @param options - Optional parameters.
 * @param options.bins - When given, the result also carries `histogram`:
 *   `histogram(values, { bins })` of the cleaned values ([] when there are none).
 *   Must be a positive integer.
 * @returns mean, std (ddof=1; 0 below 2 values), min, max, count, median, p5, p95
 *   (linear interpolation, numpy's default), pctPositive (share strictly above 0),
 *   skew and kurtosis ({@link skewness} and excess {@link kurtosis}; 0 below 3 and 4
 *   values and when all values are equal). With no values, count is 0 and every
 *   other number is 0.
 * @throws MetricsError if `bins` is not a positive integer.
 *
 * @example
 * ```ts
 * const s = summaryStats([0.01, -0.02, NaN, 0.03, 0]);
 * // s.count = 4, s.median = 0.005, s.pctPositive = 0.5
 * ```
 */
export function summaryStats(values: number[], options: { bins?: number } = {}): SummaryStats {
  const { bins } = options;
  checkBins(bins);
  const clean = validateReturns(values, { allowEmpty: true });
  const n = clean.length;
  let stats: SummaryStats;
  if (n === 0) {
    stats = {
      mean: 0, std: 0, min: 0, max: 0, count: 0, median: 0, p5: 0, p95: 0,
      pctPositive: 0, skew: 0, kurtosis: 0,
    };
  } else {
    const lo = iterMin(clean);
    const hi = iterMax(clean);
    const flat = lo === hi; // no spread: moments undefined, report 0
    let positive = 0;
    for (const v of clean) if (v > 0) positive++;
    stats = {
      mean: mean(clean),
      std: n > 1 ? std(clean, 1) : 0,
      min: lo,
      max: hi,
      count: n,
      median: quantile(clean, 0.5),
      p5: quantile(clean, 0.05),
      p95: quantile(clean, 0.95),
      pctPositive: positive / n,
      skew: flat ? 0 : skewness(clean),
      kurtosis: flat ? 0 : kurtosis(clean),
    };
  }
  if (bins !== undefined) stats.histogram = histogram(clean, { bins });
  return stats;
}

/** {@link summaryStats} of a period's values, plus the values and their IQR outliers. */
function computeStats(values: number[], bins?: number): PeriodStats {
  return { values, outliers: identifyOutliersIQR(values), ...summaryStats(values, { bins }) };
}

/**
 * Group returns by a date key function and optionally compound.
 *
 * @param returns - Period returns.
 * @param dates - Dates corresponding to returns.
 * @param keyFn - Function to extract grouping key from date.
 * @param compounded - Whether to compound returns within group.
 * @returns Map of group key to aggregated return.
 */
function groupReturns(
  returns: number[],
  dates: Date[],
  keyFn: (d: Date) => string,
  compounded: boolean
): Map<string, number> {
  const groups = new Map<string, number[]>();

  for (let i = 0; i < returns.length; i++) {
    const key = keyFn(dates[i]);
    if (!groups.has(key)) {
      groups.set(key, []);
    }
    groups.get(key)!.push(returns[i]);
  }

  const result = new Map<string, number>();
  for (const [key, values] of groups) {
    if (compounded) {
      // Compound: (1 + r1) * (1 + r2) * ... - 1
      const product = values.reduce((acc, r) => acc * (1 + r), 1);
      result.set(key, product - 1);
    } else {
      result.set(key, sum(values));
    }
  }

  return result;
}

/**
 * Calculate yearly returns.
 *
 * @param returns - Period returns.
 * @param dates - Dates corresponding to returns.
 * @param options - Optional parameters.
 * @param options.compounded - If true, compound returns within each year. Default: true.
 * @returns Map of year to yearly return.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, ...];
 * const dates = [new Date('2020-01-01'), new Date('2020-01-02'), ...];
 * yearlyReturns(returns, dates);
 * // Map { '2020' => 0.15, '2021' => 0.08, ... }
 * ```
 */
export function yearlyReturns(
  returns: number[],
  dates: Date[],
  options: { compounded?: boolean } & CalendarOptions = {}
): Map<string, number> {
  const aligned = alignDates(returns, dates, options.utc);
  const validated = aligned[0];
  dates = aligned[1];
  const { compounded = true } = options;

  if (validated.length === 0 || dates.length === 0) {
    return new Map();
  }

  if (validated.length !== dates.length) {
    throw new Error('Returns and dates must have the same length');
  }

  return groupReturns(validated, dates, (d) => d.getUTCFullYear().toString(), compounded);
}

/**
 * Calculate monthly returns.
 *
 * @param returns - Period returns.
 * @param dates - Dates corresponding to returns.
 * @param options - Optional parameters.
 * @param options.compounded - If true, compound returns within each month. Default: true.
 * @returns Map of "year-month" to monthly return.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, ...];
 * const dates = [new Date('2020-01-01'), new Date('2020-01-02'), ...];
 * monthlyReturns(returns, dates);
 * // Map { '2020-1' => 0.05, '2020-2' => 0.03, ... }
 * ```
 */
export function monthlyReturns(
  returns: number[],
  dates: Date[],
  options: { compounded?: boolean } & CalendarOptions = {}
): Map<string, number> {
  const aligned = alignDates(returns, dates, options.utc);
  const validated = aligned[0];
  dates = aligned[1];
  const { compounded = true } = options;

  if (validated.length === 0 || dates.length === 0) {
    return new Map();
  }

  if (validated.length !== dates.length) {
    throw new Error('Returns and dates must have the same length');
  }

  return groupReturns(
    validated,
    dates,
    (d) => `${d.getUTCFullYear()}-${d.getUTCMonth() + 1}`,
    compounded
  );
}

/** ISO [year, week]: Dec 29-31 can belong to week 1 of the next ISO year. */
function isoWeekParts(date: Date): [number, number] {
  const d = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()));
  const dayNum = d.getUTCDay() || 7;
  d.setUTCDate(d.getUTCDate() + 4 - dayNum);
  const yearStart = new Date(Date.UTC(d.getUTCFullYear(), 0, 1));
  return [d.getUTCFullYear(), Math.ceil(((d.getTime() - yearStart.getTime()) / 86400000 + 1) / 7)];
}

/** "isoYear-isoWeek" grouping key. */
function isoWeekKey(date: Date): string {
  return isoWeekParts(date).join('-');
}

/**
 * Calculate weekly returns.
 *
 * @param returns - Period returns.
 * @param dates - Dates corresponding to returns.
 * @param options - Optional parameters.
 * @param options.compounded - If true, compound returns within each week. Default: true.
 * @returns Map of "year-week" to weekly return.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, ...];
 * const dates = [new Date('2020-01-01'), new Date('2020-01-02'), ...];
 * weeklyReturns(returns, dates);
 * // Map { '2020-1' => 0.02, '2020-2' => 0.01, ... }
 * ```
 */
export function weeklyReturns(
  returns: number[],
  dates: Date[],
  options: { compounded?: boolean } & CalendarOptions = {}
): Map<string, number> {
  const aligned = alignDates(returns, dates, options.utc);
  const validated = aligned[0];
  dates = aligned[1];
  const { compounded = true } = options;

  if (validated.length === 0 || dates.length === 0) {
    return new Map();
  }

  if (validated.length !== dates.length) {
    throw new Error('Returns and dates must have the same length');
  }

  return groupReturns(
    validated,
    dates,
    isoWeekKey,
    compounded
  );
}

/**
 * Calculate quarterly returns.
 *
 * @param returns - Period returns.
 * @param dates - Dates corresponding to returns.
 * @param options - Optional parameters.
 * @param options.compounded - If true, compound returns within each quarter. Default: true.
 * @returns Map of "year-Q#" to quarterly return.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, ...];
 * const dates = [new Date('2020-01-01'), new Date('2020-01-02'), ...];
 * quarterlyReturns(returns, dates);
 * // Map { '2020-Q1' => 0.08, '2020-Q2' => 0.05, ... }
 * ```
 */
export function quarterlyReturns(
  returns: number[],
  dates: Date[],
  options: { compounded?: boolean } & CalendarOptions = {}
): Map<string, number> {
  const aligned = alignDates(returns, dates, options.utc);
  const validated = aligned[0];
  dates = aligned[1];
  const { compounded = true } = options;

  if (validated.length === 0 || dates.length === 0) {
    return new Map();
  }

  if (validated.length !== dates.length) {
    throw new Error('Returns and dates must have the same length');
  }

  return groupReturns(
    validated,
    dates,
    (d) => `${d.getUTCFullYear()}-Q${Math.floor(d.getUTCMonth() / 3) + 1}`,
    compounded
  );
}

/**
 * Analyze return distribution across multiple time periods.
 *
 * @param returns - Period returns.
 * @param dates - Dates corresponding to returns.
 * @param options - Optional parameters.
 * @param options.compounded - If true, compound returns within each period. Default: true.
 * @param options.bins - When given, every period also carries `histogram`:
 *   `histogram(values, { bins })` of that period's values. Must be a positive integer.
 * @returns Distribution statistics for Daily, Weekly, Monthly, Quarterly, Yearly: the
 *   values, IQR outliers, mean, std, min, max, count, median, p5, p95 (linear
 *   interpolation), pctPositive (share strictly above 0), and skew and excess kurtosis
 *   ({@link skewness} and {@link kurtosis}; 0 for a period whose values are all equal).
 * @throws MetricsError if `bins` is not a positive integer.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, ...];
 * const dates = [new Date('2020-01-01'), new Date('2020-01-02'), ...];
 * distribution(returns, dates);
 * // { Daily: {...}, Weekly: {...}, Monthly: {...}, ... }
 *
 * // Two series on the same bins: histogram both over a shared range.
 * const a = distribution(returnsA, dates).Weekly!.values;
 * const b = distribution(returnsB, dates).Weekly!.values;
 * const range: [number, number] = [Math.min(...a, ...b), Math.max(...a, ...b)];
 * histogram(a, { bins: 20, range });
 * histogram(b, { bins: 20, range });
 * ```
 */
export function distribution(
  returns: number[],
  dates: Date[],
  options: { compounded?: boolean; bins?: number } & CalendarOptions = {}
): DistributionResult {
  const { compounded = true, bins } = options;
  checkBins(bins);
  const aligned = alignDates(returns, dates, options.utc);
  const validated = aligned[0];
  dates = aligned[1];

  if (validated.length === 0) {
    return {};
  }

  if (validated.length !== dates.length) {
    throw new Error('Returns and dates must have the same length');
  }

  const result: DistributionResult = {};

  // Daily - just the raw returns
  result.Daily = computeStats(validated, bins);

  // Weekly
  const weeklyMap = weeklyReturns(validated, dates, { compounded });
  result.Weekly = computeStats(Array.from(weeklyMap.values()), bins);

  // Monthly
  const monthlyMap = monthlyReturns(validated, dates, { compounded });
  result.Monthly = computeStats(Array.from(monthlyMap.values()), bins);

  // Quarterly
  const quarterlyMap = quarterlyReturns(validated, dates, { compounded });
  result.Quarterly = computeStats(Array.from(quarterlyMap.values()), bins);

  // Yearly
  const yearlyMap = yearlyReturns(validated, dates, { compounded });
  result.Yearly = computeStats(Array.from(yearlyMap.values()), bins);

  return result;
}

/**
 * Calculate period-to-date returns (YTD, MTD, WTD, QTD).
 *
 * @param returns - Period returns.
 * @param dates - Dates corresponding to returns.
 * @param options - Optional parameters.
 * @param options.referenceDate - Reference date for calculating period returns. Default: last date.
 * @param options.compounded - If true, compound returns within period. Default: true.
 * @returns Object with YTD, MTD, WTD, QTD returns.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, ...];
 * const dates = [new Date('2020-01-01'), new Date('2020-01-02'), ...];
 * periodReturns(returns, dates);
 * // { YTD: 0.08, MTD: 0.02, WTD: 0.01, QTD: 0.05 }
 * ```
 */
export function periodReturns(
  returns: number[],
  dates: Date[],
  options: { referenceDate?: Date; compounded?: boolean } & CalendarOptions = {}
): { YTD: number; MTD: number; WTD: number; QTD: number } {
  const aligned = alignDates(returns, dates, options.utc);
  const validated = aligned[0];
  dates = aligned[1];
  const { compounded = true } = options;

  if (validated.length === 0 || dates.length === 0) {
    return { YTD: 0, MTD: 0, WTD: 0, QTD: 0 };
  }

  if (validated.length !== dates.length) {
    throw new Error('Returns and dates must have the same length');
  }

  const referenceDate = options.referenceDate ? calendarDate(options.referenceDate, options.utc) : dates[dates.length - 1];
  const refYear = referenceDate.getUTCFullYear();
  const refMonth = referenceDate.getUTCMonth();
  const refQuarter = Math.floor(refMonth / 3);
  const refWeek = isoWeekKey(referenceDate);

  // Filter returns for each period
  const ytdReturns: number[] = [];
  const mtdReturns: number[] = [];
  const wtdReturns: number[] = [];
  const qtdReturns: number[] = [];

  for (let i = 0; i < validated.length; i++) {
    const d = dates[i];
    if (d > referenceDate) continue;

    // YTD: same year
    if (d.getUTCFullYear() === refYear) {
      ytdReturns.push(validated[i]);
    }

    // MTD: same year and month
    if (d.getUTCFullYear() === refYear && d.getUTCMonth() === refMonth) {
      mtdReturns.push(validated[i]);
    }

    // WTD: same ISO week
    if (isoWeekKey(d) === refWeek) {
      wtdReturns.push(validated[i]);
    }

    // QTD: same year and quarter
    if (d.getUTCFullYear() === refYear && Math.floor(d.getUTCMonth() / 3) === refQuarter) {
      qtdReturns.push(validated[i]);
    }
  }

  const aggregate = (rets: number[]) => {
    if (rets.length === 0) return 0;
    if (compounded) {
      return rets.reduce((acc, r) => acc * (1 + r), 1) - 1;
    }
    return sum(rets);
  };

  return {
    YTD: aggregate(ytdReturns),
    MTD: aggregate(mtdReturns),
    WTD: aggregate(wtdReturns),
    QTD: aggregate(qtdReturns),
  };
}

/**
 * Create a monthly returns matrix for tearsheet display.
 *
 * @param returns - Period returns.
 * @param dates - Dates corresponding to returns.
 * @param options - Optional parameters.
 * @param options.compounded - If true, compound returns within each month. Default: true.
 * @returns Matrix with months as rows, years as columns.
 *
 * @example
 * ```ts
 * const returns = [0.01, -0.02, 0.015, ...];
 * const dates = [new Date('2020-01-01'), new Date('2020-01-02'), ...];
 * const matrix = monthlyReturnsMatrix(returns, dates);
 * // Access: matrix.data.get('2020-1') for January 2020 return
 * ```
 */
export function monthlyReturnsMatrix(
  returns: number[],
  dates: Date[],
  options: { compounded?: boolean } & CalendarOptions = {}
): MonthlyReturnsMatrix {
  const aligned = alignDates(returns, dates, options.utc);
  const validated = aligned[0];
  dates = aligned[1];
  const { compounded = true } = options;

  if (validated.length === 0 || dates.length === 0) {
    return { months: [], years: [], data: new Map() };
  }

  if (validated.length !== dates.length) {
    throw new Error('Returns and dates must have the same length');
  }

  const data = monthlyReturns(validated, dates, { compounded });

  // Extract unique months and years
  const monthsSet = new Set<number>();
  const yearsSet = new Set<number>();

  for (let i = 0; i < dates.length; i++) {
    monthsSet.add(dates[i].getUTCMonth() + 1);
    yearsSet.add(dates[i].getUTCFullYear());
  }

  const months = Array.from(monthsSet).sort((a, b) => a - b);
  const years = Array.from(yearsSet).sort((a, b) => a - b);

  return { months, years, data };
}

/**
 * Calendar-month, quarter and year summary from {@link periodStats}.
 */
export interface PeriodStatsResult {
  /** Geometric mean of the monthly returns, `prod(1 + r)^(1/n) - 1`. */
  expectedMonth: number;
  /** Geometric mean of the yearly returns. */
  expectedYear: number;
  bestMonth: number;
  worstMonth: number;
  bestYear: number;
  worstYear: number;
  /** Mean of the rising months. */
  avgUpMonth: number;
  /** Mean of the falling months. */
  avgDownMonth: number;
  /** Rising months over months with a non-zero return. */
  monthWinRate: number;
  /** Rising quarters over all quarters. */
  quarterWinRate: number;
  /** Rising years over all years. */
  yearWinRate: number;
  /** Bias-corrected skewness of the monthly returns; NaN below 3 months or with no dispersion. */
  monthSkew: number;
  /** Bias-corrected excess kurtosis of the monthly returns; NaN below 4 months or with no dispersion. */
  monthKurtosis: number;
}

/**
 * Summarise calendar-month, quarter and year returns.
 *
 * Each return is compounded into the calendar month, quarter and year of its
 * (UTC) date; partial first and last periods are kept. NaN returns are dropped
 * with their dates. Statistics over no periods are 0.
 *
 * @param returns - Period returns.
 * @param dates - The date of each return.
 * @returns Expected (geometric), best and worst month and year, average up and
 *   down month, monthly / quarterly / yearly win rates, and monthly skewness and
 *   kurtosis.
 * @throws Error if returns and dates have different lengths.
 *
 * @example
 * ```ts
 * const dates = [new Date('2024-01-31'), new Date('2024-02-29'), new Date('2024-03-29')];
 * const s = periodStats([0.02, -0.01, 0], dates);
 * // s.bestMonth = 0.02, s.monthWinRate = 0.5 (flat March left out), s.quarterWinRate = 1
 * ```
 */
export function periodStats(returns: number[], dates: Date[]): PeriodStatsResult {
  const m = Array.from(monthlyReturns(returns, dates).values());
  const q = Array.from(quarterlyReturns(returns, dates).values());
  const y = Array.from(yearlyReturns(returns, dates).values());
  const shareUp = (x: number[]): number =>
    x.length ? x.filter((v) => v > 0).length / x.length : 0;
  const dispersed = std(m, 1) > 0; // std is 0 below 2 values
  return {
    expectedMonth: geometricMean(m),
    expectedYear: geometricMean(y),
    bestMonth: m.length ? iterMax(m) : 0,
    worstMonth: m.length ? iterMin(m) : 0,
    bestYear: y.length ? iterMax(y) : 0,
    worstYear: y.length ? iterMin(y) : 0,
    avgUpMonth: mean(m.filter((v) => v > 0)),
    avgDownMonth: mean(m.filter((v) => v < 0)),
    monthWinRate: shareUp(m.filter((v) => v !== 0)),
    quarterWinRate: shareUp(q),
    yearWinRate: shareUp(y),
    monthSkew: m.length >= 3 && dispersed ? skewness(m) : NaN,
    monthKurtosis: m.length >= 4 && dispersed ? kurtosis(m) : NaN,
  };
}

/**
 * Compounded returns over trailing calendar windows, from {@link trailingReturns}.
 * `y3`, `y5` and `y10` are annualised.
 */
export interface TrailingReturns {
  mtd: number;
  ytd: number;
  m3: number;
  m6: number;
  y1: number;
  y3: number;
  y5: number;
  y10: number;
}

const DAY_MS = 86400000;

/** Days since 1970-01-01 of the UTC calendar day of a timestamp (time of day dropped). */
export const utcDay = (ms: number): number => Math.floor(ms / DAY_MS);

/** Validate a date and get its UTC calendar day. */
export function calendarDay(date: Date): number {
  const day = utcDay(date.getTime());
  if (!Number.isFinite(day)) throw new MetricsError('dates must be valid calendar dates');
  return day;
}

/** The UTC day `months` calendar months before y-m-d (m 0-based), clamped to the month's last day. */
export function minusMonths(y: number, m: number, d: number, months: number): number {
  const total = y * 12 + m - months;
  const year = Math.floor(total / 12);
  const month = total - year * 12;
  const last = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
  return utcDay(Date.UTC(year, month, Math.min(d, last)));
}

/**
 * Compounded returns over trailing calendar windows ending on the last date.
 *
 * Each window compounds the returns dated strictly after its base date, up to
 * and including the last date `end`. Base dates: mtd, the last day of the
 * previous month; ytd, December 31 of the previous year; m3 / m6, `end` minus 3 /
 * 6 calendar months; y1 / y3 / y5 / y10, `end` minus 1 / 3 / 5 / 10 years.
 * Shifting by months clamps to the month's last day (May 31 minus 3 months is
 * Feb 29 in a leap year; Feb 29 minus 1 year is Feb 28). Dates are UTC calendar
 * days; NaN returns are dropped with their dates.
 *
 * `y3`, `y5` and `y10` are annualised, `(1 + r)^(1 / years) - 1`, and NaN when
 * wealth ends below zero. A fixed window (m3 to y10) is NaN when the history
 * starts after its base date; mtd and ytd are never NaN (0 with no returns in
 * the window). All are NaN when there are no returns.
 *
 * @param returns - Period returns.
 * @param dates - The date of each return.
 * @param options.asOf - Use only returns dated on or before this day; the
 *   windows end on the last of those dates.
 * @returns `{ mtd, ytd, m3, m6, y1, y3, y5, y10 }`.
 * @throws Error if returns and dates have different lengths.
 *
 * @example
 * ```ts
 * const dates = [new Date('2023-12-29'), new Date('2024-01-02'), new Date('2024-02-01')];
 * trailingReturns([0.05, 0.01, 0.02], dates);
 * // { mtd: 0.02, ytd: 0.0302, m3: NaN, ... }
 * ```
 */
export function trailingReturns(
  returns: number[],
  dates: Date[],
  options: { asOf?: Date } = {}
): TrailingReturns {
  const [r, d] = alignDates(returns, dates);
  const days = d.map((x) => utcDay(x.getTime()));
  const cutoff = options.asOf ? utcDay(options.asOf.getTime()) : Infinity;
  let n = days.length;
  while (n > 0 && days[n - 1] > cutoff) n--;
  if (n === 0) {
    return { mtd: NaN, ytd: NaN, m3: NaN, m6: NaN, y1: NaN, y3: NaN, y5: NaN, y10: NaN };
  }

  const end = d[n - 1];
  const [y, m, dd] = [end.getUTCFullYear(), end.getUTCMonth(), end.getUTCDate()];
  const windows: [keyof TrailingReturns, number, number][] = [
    // [key, base day, years to annualise over (0: not annualised)]
    ['mtd', utcDay(Date.UTC(y, m, 0)), 0],
    ['ytd', utcDay(Date.UTC(y - 1, 11, 31)), 0],
    ['m3', minusMonths(y, m, dd, 3), 0],
    ['m6', minusMonths(y, m, dd, 6), 0],
    ['y1', minusMonths(y, m, dd, 12), 0],
    ['y3', minusMonths(y, m, dd, 36), 3],
    ['y5', minusMonths(y, m, dd, 60), 5],
    ['y10', minusMonths(y, m, dd, 120), 10],
  ];
  const result = {} as TrailingReturns;
  for (const [key, base, years] of windows) {
    if (key !== 'mtd' && key !== 'ytd' && days[0] > base) {
      result[key] = NaN;
      continue;
    }
    let growth = 1;
    for (let i = 0; i < n; i++) if (days[i] > base) growth *= 1 + r[i];
    if (years === 0) result[key] = growth - 1;
    else result[key] = growth >= 0 ? growth ** (1 / years) - 1 : NaN; // negative wealth: no real rate
  }
  return result;
}
