/**
 * Tests for Time-Weighted Return (TWR) calculation.
 *
 * Covers: empty/single entry, no transfers, deposit adjustment,
 * withdrawal adjustment, zero starting value, NaN/Infinity inputs,
 * and known reference values.
 */

import { describe, it, expect } from 'vitest';
import { MetricsError } from '../src/exceptions';
import { twr } from '../src/returns/twr';

describe('TWR', () => {
  // =========================================================================
  // Empty / single entry
  // =========================================================================

  it('returns 0 for empty array', () => {
    expect(twr([])).toBe(0);
  });

  it('returns 0 for single entry', () => {
    expect(twr([{ value: 100 }])).toBe(0);
  });

  // =========================================================================
  // No transfers — geometric linking matches manual calculation
  // =========================================================================

  it('computes simple return with no transfers (two entries)', () => {
    // 100 → 110 = 10% return
    const result = twr([{ value: 100 }, { value: 110 }]);
    expect(result).toBeCloseTo(0.10, 10);
  });

  it('computes geometric linking with no transfers (three entries)', () => {
    // Day 0: 100, Day 1: 110 (+10%), Day 2: 115.5 (+5%)
    // TWR = (1.10 * 1.05) - 1 = 0.155
    const result = twr([{ value: 100 }, { value: 110 }, { value: 115.5 }]);
    expect(result).toBeCloseTo(0.155, 10);
  });

  it('handles negative return with no transfers', () => {
    // 100 → 90 = -10%
    const result = twr([{ value: 100 }, { value: 90 }]);
    expect(result).toBeCloseTo(-0.10, 10);
  });

  it('handles multi-period return matching manual calculation', () => {
    // Day 0: 1000, Day 1: 1050 (+5%), Day 2: 1020 (-2.857%), Day 3: 1060 (+3.922%)
    // TWR = (1050/1000) * (1020/1050) * (1060/1020) - 1
    const expected = (1050 / 1000) * (1020 / 1050) * (1060 / 1020) - 1;
    const result = twr([
      { value: 1000 },
      { value: 1050 },
      { value: 1020 },
      { value: 1060 },
    ]);
    expect(result).toBeCloseTo(expected, 10);
  });

  // =========================================================================
  // Deposit adjustment: adjustedEndValue = currValue - transferAmount
  // =========================================================================

  it('adjusts for deposit correctly', () => {
    // Day 0: 100, Day 1: 210 with deposit of 100
    // adjustedEnd = 210 - 100 = 110, return = 110/100 - 1 = 0.10
    const result = twr([
      { value: 100 },
      { value: 210, transferAmount: 100 },
    ]);
    expect(result).toBeCloseTo(0.10, 10);
  });

  it('adjusts for deposit across multiple periods', () => {
    // Day 0: 100
    // Day 1: 210, deposit 100 → adjusted = 110, period return = 110/100 = 1.10
    // Day 2: 231 → period return = 231/210 = 1.10
    // TWR = 1.10 * 1.10 - 1 = 0.21
    const result = twr([
      { value: 100 },
      { value: 210, transferAmount: 100 },
      { value: 231 },
    ]);
    expect(result).toBeCloseTo(0.21, 10);
  });

  // =========================================================================
  // Withdrawal adjustment (negative transfer)
  // =========================================================================

  it('adjusts for withdrawal correctly', () => {
    // Day 0: 200, Day 1: 110 with withdrawal of -50
    // adjustedEnd = 110 - (-50) = 160, return = 160/200 - 1 = -0.20
    const result = twr([
      { value: 200 },
      { value: 110, transferAmount: -50 },
    ]);
    expect(result).toBeCloseTo(-0.20, 10);
  });

  it('handles withdrawal that leaves more than expected', () => {
    // Day 0: 100, Day 1: 80, withdrawal of -30
    // adjustedEnd = 80 - (-30) = 110, return = 110/100 - 1 = 0.10
    const result = twr([
      { value: 100 },
      { value: 80, transferAmount: -30 },
    ]);
    expect(result).toBeCloseTo(0.10, 10);
  });

  // =========================================================================
  // Zero starting value → skips period
  // =========================================================================

  it('returns 0 for zero starting value', () => {
    const result = twr([{ value: 0 }, { value: 100 }]);
    expect(result).toBe(0);
  });

  it('skips period when previous value is zero mid-stream', () => {
    // Day 0: 100, Day 1: 0, Day 2: 50
    // Period 1: 0/100 = 0 → factor 0
    // Period 2: prev=0 so skipped
    // Compounded = 1 * 0 = 0, result = -1
    // Actually the TWR code skips when prev.value <= 0, so period 2 is skipped
    // Period 1: 0/100 = 0.0, compounded *= 0 → compounded = 0
    // Result = 0 - 1 = -1
    const result = twr([{ value: 100 }, { value: 0 }, { value: 50 }]);
    expect(result).toBe(-1);
  });

  it('returns 0 for negative starting value', () => {
    const result = twr([{ value: -100 }, { value: 100 }]);
    expect(result).toBe(0);
  });

  // =========================================================================
  // NaN / Infinity inputs → handled gracefully
  // =========================================================================

  it('returns 0 when first value is NaN', () => {
    const result = twr([{ value: NaN }, { value: 100 }]);
    expect(result).toBe(0);
  });

  it('returns 0 when first value is Infinity', () => {
    const result = twr([{ value: Infinity }, { value: 100 }]);
    expect(result).toBe(0);
  });

  it('bridges a NaN value: links the last finite value to the next one', () => {
    // Day 1 is missing, so the sub-period runs from day 0 (100) to day 2 (110)
    const result = twr([{ value: 100 }, { value: NaN }, { value: 110 }]);
    expect(result).toBeCloseTo(0.1, 12);
  });

  it('bridges a gap and carries its transfer into the next sub-period', () => {
    // Deposit of 20 recorded on the missing day counts against the day-2 value
    const result = twr([
      { value: 100 },
      { value: NaN, transferAmount: 20 },
      { value: 130 },
    ]);
    expect(result).toBeCloseTo(0.1, 12);
  });

  it('returns 0 when only non-finite values follow the start', () => {
    expect(twr([{ value: 100 }, { value: Infinity }])).toBe(0);
  });

  it('treats a NaN transferAmount as no transfer', () => {
    const result = twr([
      { value: 100 },
      { value: 110, transferAmount: NaN },
    ]);
    expect(result).toBeCloseTo(0.1, 12);
  });

  it('throws MetricsError for an infinite transferAmount', () => {
    expect(() => twr([
      { value: 100 },
      { value: 110, transferAmount: Infinity },
    ])).toThrow(MetricsError);
  });

  // =========================================================================
  // Known reference values (verify against manual TWR calculation)
  // =========================================================================

  it('matches known reference: 3-period with deposits and withdrawals', () => {
    // Day 0: 10000
    // Day 1: 10500 (no transfer) → period return = 10500/10000 = 1.05
    // Day 2: 15200, deposit 5000 → adjusted = 15200-5000 = 10200, return = 10200/10500 ≈ 0.97143
    // Day 3: 14800, withdrawal -2000 → adjusted = 14800-(-2000) = 16800, return = 16800/15200 ≈ 1.10526
    // TWR = 1.05 * (10200/10500) * (16800/15200) - 1
    const expected = 1.05 * (10200 / 10500) * (16800 / 15200) - 1;
    const result = twr([
      { value: 10000 },
      { value: 10500 },
      { value: 15200, transferAmount: 5000 },
      { value: 14800, transferAmount: -2000 },
    ]);
    expect(result).toBeCloseTo(expected, 10);
  });

  it('matches known reference: flat market with deposit returns 0', () => {
    // Day 0: 100, Day 1: 200 with deposit of 100
    // adjustedEnd = 200-100 = 100, return = 100/100 - 1 = 0
    const result = twr([
      { value: 100 },
      { value: 200, transferAmount: 100 },
    ]);
    expect(result).toBeCloseTo(0, 10);
  });

  it('handles undefined transferAmount same as 0', () => {
    const withUndefined = twr([{ value: 100 }, { value: 110 }]);
    const withZero = twr([
      { value: 100 },
      { value: 110, transferAmount: 0 },
    ]);
    expect(withUndefined).toBe(withZero);
  });
});
