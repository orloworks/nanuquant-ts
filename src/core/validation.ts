/**
 * Input validation for nanuquant.
 *
 * This module provides validation utilities for returns data with explicit policies
 * for null handling and dtype enforcement.
 */

import {
  BenchmarkMismatchError,
  EmptySeriesError,
  InsufficientDataError,
  MetricsError,
} from '../exceptions';

/**
 * Validate a returns array.
 *
 * @param data - Array to validate.
 * @param options - Validation options.
 * @param options.allowEmpty - If true, empty arrays will not raise an error.
 * @param options.dropNaN - If true, NaN values are filtered from the array.
 * @returns The validated (and optionally cleaned) array.
 * @throws EmptySeriesError if data is empty and allowEmpty is false.
 */
export function validateReturns(
  data: number[],
  options: { allowEmpty?: boolean; dropNaN?: boolean } = {}
): number[] {
  const { allowEmpty = false, dropNaN = true } = options;

  // One pass to type-check and count NaN; copy with slice() (fast) when nothing is dropped.
  let nanCount = 0;
  for (let i = 0; i < data.length; i++) {
    const value = data[i];
    if (typeof value !== 'number') {
      throw new TypeError(`Expected number, got ${typeof value}`);
    }
    if (Number.isNaN(value)) nanCount++;
  }
  let result: number[];
  if (!dropNaN || nanCount === 0) {
    result = data.slice();
  } else {
    result = new Array<number>(data.length - nanCount);
    let j = 0;
    for (let i = 0; i < data.length; i++) if (!Number.isNaN(data[i])) result[j++] = data[i];
  }

  if (result.length === 0 && !allowEmpty) {
    throw new EmptySeriesError('Returns series is empty');
  }

  return result;
}

/**
 * Validate two same-length series and keep only the rows where both are present.
 *
 * Dropping NaN from each series separately would shift one against the other,
 * so paired metrics (strategy vs benchmark) must use this instead.
 *
 * @param first - First series (e.g. strategy returns).
 * @param second - Second series observed on the same periods (e.g. benchmark).
 * @param options.allowEmpty - If true, return empty arrays instead of throwing.
 * @returns The two series restricted to rows where neither is NaN.
 * @throws BenchmarkMismatchError if the inputs have different lengths.
 * @throws EmptySeriesError if no row has both values and allowEmpty is false.
 */
export function alignPair(
  first: number[],
  second: number[],
  options: { allowEmpty?: boolean } = {}
): [number[], number[]] {
  validateBenchmarkMatch(first, second);
  const a: number[] = [];
  const b: number[] = [];
  for (let i = 0; i < first.length; i++) {
    if (!Number.isNaN(first[i]) && !Number.isNaN(second[i])) {
      a.push(first[i]);
      b.push(second[i]);
    }
  }
  if (a.length === 0 && !options.allowEmpty) {
    throw new EmptySeriesError('No periods with both series present');
  }
  return [a, b];
}

/**
 * Validate that data has minimum required length.
 *
 * @param data - Array to validate.
 * @param minLength - Minimum required length.
 * @param metric - Name of the metric for error message.
 * @throws InsufficientDataError if data length is less than minLength.
 */
export function validateMinLength(
  data: number[],
  minLength: number,
  metric: string = ''
): void {
  if (data.length < minLength) {
    throw new InsufficientDataError(minLength, data.length, metric);
  }
}

/**
 * Validate that strategy and benchmark have matching lengths.
 *
 * @param strategy - Strategy returns.
 * @param benchmark - Benchmark returns.
 * @throws BenchmarkMismatchError if lengths don't match.
 */
export function validateBenchmarkMatch(
  strategy: number[],
  benchmark: number[]
): void {
  if (strategy.length !== benchmark.length) {
    throw new BenchmarkMismatchError(strategy.length, benchmark.length);
  }
}

/**
 * Validate that value is positive.
 *
 * @param value - Value to check.
 * @param name - Name for error message.
 * @throws ValueError if value is not positive.
 */
export function validatePositive(value: number, name: string = 'value'): void {
  if (value <= 0) {
    throw new Error(`${name} must be positive, got ${value}`);
  }
}

/** Throw unless a rolling window size is a positive integer. */
export function validateWindow(window: number, name: string = 'window'): void {
  if (!Number.isInteger(window) || window < 1) {
    throw new MetricsError(`${name} must be a positive integer, got ${window}`);
  }
}

/**
 * Validate that value is a valid probability (0-1).
 *
 * @param value - Value to check.
 * @param name - Name for error message.
 * @throws ValueError if value is not in [0, 1].
 */
export function validateProbability(
  value: number,
  name: string = 'probability'
): void {
  if (value < 0 || value > 1) {
    throw new Error(`${name} must be between 0 and 1, got ${value}`);
  }
}

/**
 * Whether a value is a missing observation: NaN, or null/undefined arriving from JSON.
 *
 * nanuquant never treats a missing observation as a zero return.
 */
export function isMissing(x: number | null | undefined): boolean {
  return x === null || x === undefined || Number.isNaN(x);
}
/** Positional cleanup: keep every period, with null/undefined normalised to NaN. */
export function normalizeMissing(data: number[]): number[] {
  return data.map((x) => (isMissing(x) ? NaN : x));
}
/**
 * Keep only the periods where every series has a value (listwise deletion), as the
 * Python library's portfolio functions do. Used by the covariance estimators and
 * HRP, which need one common set of periods across all assets.
 *
 * @param series - One array per asset, all the same length.
 * @returns The same series restricted to the complete periods.
 * @throws BenchmarkMismatchError if the series have different lengths.
 */
export function completeCases(series: number[][]): number[][] {
  if (series.length === 0) return [];
  const T = series[0].length;
  // A ragged input is a misaligned one, not a gap: dropping the overhang would
  // silently pair different periods across assets.
  for (const row of series) validateBenchmarkMatch(series[0], row);
  const keep: number[] = [];
  for (let t = 0; t < T; t++) {
    if (series.every((row) => !isMissing(row[t]))) keep.push(t);
  }
  if (keep.length === T) return series;
  return series.map((row) => keep.map((t) => row[t]));
}
