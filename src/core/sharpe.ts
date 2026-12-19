/**
 * Sharpe-decay signal for the cash overlay.
 *
 * Compares book-level Sharpe over a short window vs a long window. When short
 * Sharpe falls relative to long Sharpe, the signal increases.
 *
 * Locked formula (with explicit upper clip per math review):
 *   value = clip(0, 1 − sharpeShort/sharpeLong, 1)
 *
 * Degenerate baseline (`sharpeLong ≤ 0`) → `value = 0`.
 *
 * This file does NOT re-export or extend the canonical `sharpe()` in
 * `core/performance.ts`; it imports it.
 */

import { sharpe } from "./performance";

export interface SharpeDecayOptions {
  shortDays?: number;
  longDays?: number;
  riskFreeRate?: number;
  periodsPerYear?: number;
}

export interface SharpeDecayResult {
  value: number;
  sharpeShort: number;
  sharpeLong: number;
}

export function sharpeDecay(
  bookReturns: number[],
  options: SharpeDecayOptions = {},
): SharpeDecayResult {
  const {
    shortDays = 60,
    longDays = 252,
    riskFreeRate,
    periodsPerYear,
  } = options;

  const n = bookReturns.length;
  if (n < shortDays || n < longDays) {
    return { value: 0, sharpeShort: 0, sharpeLong: 0 };
  }

  const sharpeOpts: { riskFreeRate?: number; periodsPerYear?: number } = {};
  if (riskFreeRate !== undefined) sharpeOpts.riskFreeRate = riskFreeRate;
  if (periodsPerYear !== undefined) sharpeOpts.periodsPerYear = periodsPerYear;

  const shortSlice = bookReturns.slice(n - shortDays);
  const longSlice = bookReturns.slice(n - longDays);
  const sharpeShort = sharpe(shortSlice, sharpeOpts);
  const sharpeLong = sharpe(longSlice, sharpeOpts);

  if (sharpeLong <= 0) {
    return { value: 0, sharpeShort, sharpeLong };
  }
  const raw = 1 - sharpeShort / sharpeLong;
  const value = Math.max(0, Math.min(1, raw));
  return { value, sharpeShort, sharpeLong };
}
