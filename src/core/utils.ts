/**
 * Utility functions for nanuquant.
 */

import { ANNUALIZATION_PERIODS, FrequencyType } from '../types';

/**
 * Get annualization factor for return calculations.
 *
 * @param periodsPerYear - Explicit periods per year. Takes precedence over frequency.
 * @param frequency - Data frequency to use for lookup. Default is "D" (daily).
 * @returns Annualization factor.
 */
export function getAnnualizationFactor(
  periodsPerYear?: number,
  frequency?: FrequencyType
): number {
  if (periodsPerYear !== undefined) {
    return periodsPerYear;
  }
  const freq = frequency ?? 'D';
  return ANNUALIZATION_PERIODS[freq];
}

/**
 * Safely divide, returning default for zero denominator.
 *
 * @param numerator - Numerator value.
 * @param denominator - Denominator value.
 * @param defaultValue - Value to return when denominator is zero.
 * @returns Division result or default.
 */
export function safeDivide(
  numerator: number,
  denominator: number,
  defaultValue: number = 0.0
): number {
  if (denominator === 0) {
    return defaultValue;
  }
  return numerator / denominator;
}

/**
 * Calculate the arithmetic mean of an array.
 *
 * @param arr - Input array.
 * @returns Mean value, or 0 if empty.
 */
export function mean(arr: number[]): number {
  if (arr.length === 0) return 0;
  return sum(arr) / arr.length;
}

/**
 * Calculate the sum of an array.
 *
 * @param arr - Input array.
 * @returns Sum of all elements.
 */
export function sum(arr: number[]): number {
  let acc = 0;
  for (let i = 0; i < arr.length; i++) acc += arr[i];
  return acc;
}

/**
 * Calculate sample or population standard deviation.
 *
 * @param arr - Input array.
 * @param ddof - Delta degrees of freedom. Default 1 (sample std).
 * @returns Standard deviation, or 0 if insufficient data.
 */
export function std(arr: number[], ddof: number = 1): number {
  if (arr.length <= ddof) return 0;
  return Math.sqrt(variance(arr, ddof));
}

/**
 * Calculate variance.
 *
 * @param arr - Input array.
 * @param ddof - Delta degrees of freedom. Default 1 (sample variance).
 * @returns Variance, or 0 if insufficient data.
 */
export function variance(arr: number[], ddof: number = 1): number {
  if (arr.length <= ddof) return 0;
  const m = mean(arr);
  let ss = 0;
  for (let i = 0; i < arr.length; i++) ss += (arr[i] - m) ** 2;
  return ss / (arr.length - ddof);
}

/**
 * Calculate quantile using linear interpolation.
 *
 * @param arr - Input array (will be sorted).
 * @param q - Quantile value between 0 and 1.
 * @returns Quantile value.
 */
export function quantile(arr: number[], q: number): number {
  if (arr.length === 0) return NaN;
  if (arr.length === 1) return arr[0];

  const buf = Float64Array.from(arr);
  const pos = (buf.length - 1) * q;
  const lower = Math.floor(pos);
  const upper = Math.ceil(pos);

  // NaN breaks selection's comparisons; keep the sort path (NaN sorts last) for it.
  for (let i = 0; i < buf.length; i++) {
    if (Number.isNaN(buf[i])) {
      buf.sort();
      return lower === upper ? buf[lower] : buf[lower] + (buf[upper] - buf[lower]) * (pos - lower);
    }
  }

  const lo = selectKth(buf, lower);
  if (lower === upper) return lo;
  // After selection everything right of `lower` is >= it, so the next order statistic is their min.
  let hi = Infinity;
  for (let i = lower + 1; i < buf.length; i++) if (buf[i] < hi) hi = buf[i];
  return lo + (hi - lo) * (pos - lower);
}

/** Quickselect: partially reorder `a` in place so a[k] is its k-th smallest value; O(n) on average. */
function selectKth(a: Float64Array, k: number): number {
  let lo = 0;
  let hi = a.length - 1;
  while (hi > lo) {
    const pivot = a[(lo + hi) >> 1];
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
        i++;
        j--;
      }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else break; // a[j+1..i-1] all equal the pivot, k among them
  }
  return a[k];
}

/**
 * Get minimum value of array.
 *
 * Uses an iterative loop instead of Math.min(...arr) to avoid
 * stack overflow on large arrays (V8 call stack limit ~65K args).
 *
 * @param arr - Input array.
 * @returns Minimum value, or NaN if empty.
 */
export function min(arr: number[]): number {
  if (arr.length === 0) return NaN;
  let result = arr[0];
  if (Number.isNaN(result)) return NaN;
  for (let i = 1; i < arr.length; i++) {
    if (Number.isNaN(arr[i])) return NaN;
    if (arr[i] < result) result = arr[i];
  }
  return result;
}

/**
 * Get maximum value of array.
 *
 * Uses an iterative loop instead of Math.max(...arr) to avoid
 * stack overflow on large arrays (V8 call stack limit ~65K args).
 *
 * @param arr - Input array.
 * @returns Maximum value, or NaN if empty.
 */
export function max(arr: number[]): number {
  if (arr.length === 0) return NaN;
  let result = arr[0];
  if (Number.isNaN(result)) return NaN;
  for (let i = 1; i < arr.length; i++) {
    if (Number.isNaN(arr[i])) return NaN;
    if (arr[i] > result) result = arr[i];
  }
  return result;
}

/**
 * Calculate cumulative product of (1 + returns).
 *
 * @param arr - Input array of returns.
 * @returns Array of cumulative products.
 */
export function cumProd(arr: number[]): number[] {
  const result: number[] = [];
  let prod = 1;
  for (const val of arr) {
    prod *= 1 + val;
    result.push(prod);
  }
  return result;
}

/**
 * Calculate cumulative maximum.
 *
 * @param arr - Input array.
 * @returns Array of running maximums.
 */
export function cumMax(arr: number[]): number[] {
  const result: number[] = [];
  let maxVal = -Infinity;
  for (const val of arr) {
    maxVal = Math.max(maxVal, val);
    result.push(maxVal);
  }
  return result;
}

/**
 * Calculate cumulative sum.
 *
 * @param arr - Input array.
 * @returns Array of running sums.
 */
export function cumSum(arr: number[]): number[] {
  const result: number[] = [];
  let sumVal = 0;
  for (const val of arr) {
    sumVal += val;
    result.push(sumVal);
  }
  return result;
}

/**
 * Calculate compound returns series (cumulative compounded returns).
 *
 * @param returns - Period returns (not prices).
 * @returns Cumulative compounded returns.
 */
export function compoundReturns(returns: number[]): number[] {
  return map(cumProd(returns), (x) => x - 1);
}

/**
 * Convert simple returns to log returns.
 *
 * @param returns - Simple (arithmetic) returns.
 * @returns Log (geometric) returns.
 */
export function logReturns(returns: number[]): number[] {
  return map(returns, (r) => Math.log(1 + r));
}

/**
 * Convert log returns to simple returns.
 *
 * @param logRets - Log returns.
 * @returns Simple (arithmetic) returns.
 */
export function simpleReturns(logRets: number[]): number[] {
  return map(logRets, (r) => Math.exp(r) - 1);
}

/**
 * Filter array elements that satisfy a predicate.
 *
 * @param arr - Input array.
 * @param predicate - Function to test each element.
 * @returns Filtered array.
 */
export function filter(
  arr: number[],
  predicate: (x: number) => boolean
): number[] {
  // Loops, not Array.prototype.filter/map: V8's builtins are several times slower on large double arrays.
  const out: number[] = [];
  for (let i = 0; i < arr.length; i++) if (predicate(arr[i])) out.push(arr[i]);
  return out;
}

/**
 * Map a number array (a faster `arr.map` for large arrays; see `filter`).
 *
 * @param arr - Input array.
 * @param fn - Mapping function, given the element and its index.
 * @returns New array of mapped values.
 */
export function map(arr: number[], fn: (x: number, i: number) => number): number[] {
  const out = new Array<number>(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = fn(arr[i], i);
  return out;
}

/**
 * Count array elements that satisfy a predicate.
 *
 * @param arr - Input array.
 * @param predicate - Function to test each element.
 * @returns Count of elements satisfying predicate.
 */
export function count(
  arr: number[],
  predicate: (x: number) => boolean
): number {
  let n = 0;
  for (let i = 0; i < arr.length; i++) if (predicate(arr[i])) n++;
  return n;
}
