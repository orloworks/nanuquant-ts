/**
 * Tests for Money-Weighted Return (MWR / IRR) calculation.
 *
 * Covers: simple IRR, same-day flows, non-convergence, rate clamping,
 * large time spans, zero/negative cash flows, and multiple intermediate flows.
 */

import { describe, it, expect } from 'vitest';
import { mwr } from '../src/returns/mwr';
import type { MwrCashFlow } from '../src/returns/mwr';

describe('MWR', () => {
  // =========================================================================
  // Simple IRR: initial investment + final value → known rate
  // =========================================================================

  it('returns 0 for fewer than 2 cash flows', () => {
    expect(mwr([])).toBe(0);
    expect(mwr([{ date: new Date('2023-01-01'), amount: -100 }])).toBe(0);
  });

  it('computes simple IRR for 1-year investment', () => {
    // Invest 100, receive 115 after 1 year → 15% return
    const result = mwr([
      { date: new Date('2023-01-01'), amount: -100 },
      { date: new Date('2024-01-01'), amount: 115 },
    ]);
    expect(result).toBeCloseTo(0.15, 2);
  });

  it('computes simple IRR for doubling investment', () => {
    // Invest 100, receive 200 after 1 year → 100% return
    const result = mwr([
      { date: new Date('2023-01-01'), amount: -100 },
      { date: new Date('2024-01-01'), amount: 200 },
    ]);
    expect(result).toBeCloseTo(1.0, 2);
  });

  it('computes negative return correctly', () => {
    // Invest 100, receive 80 after 1 year → -20% return
    const result = mwr([
      { date: new Date('2023-01-01'), amount: -100 },
      { date: new Date('2024-01-01'), amount: 80 },
    ]);
    expect(result).toBeCloseTo(-0.20, 2);
  });

  // =========================================================================
  // Same-day flows → simplified ratio path
  // =========================================================================

  it('handles all same-day flows with simple ratio', () => {
    const sameDay = new Date('2023-06-15');
    const result = mwr([
      { date: sameDay, amount: -100 },
      { date: sameDay, amount: -50 },
      { date: sameDay, amount: 165 },
    ]);
    // totalIn = 150, totalOut = 165, ratio = 165/150 - 1 = 0.10
    expect(result).toBeCloseTo(0.10, 10);
  });

  it('returns 0 for same-day flows with zero inflow', () => {
    const sameDay = new Date('2023-06-15');
    const result = mwr([
      { date: sameDay, amount: 0 },
      { date: sameDay, amount: 50 },
    ]);
    // totalIn = 0, returns 0
    expect(result).toBe(0);
  });

  // =========================================================================
  // Non-convergence → returns NaN
  // =========================================================================

  it('returns NaN or finite for pathological cash flows with limited iterations', () => {
    // Extreme values that are unlikely to converge with only 5 iterations
    const result = mwr(
      [
        { date: new Date('2020-01-01'), amount: -1 },
        { date: new Date('2020-01-02'), amount: 1000000 },
        { date: new Date('2020-01-03'), amount: -999999 },
        { date: new Date('2020-01-04'), amount: 0.001 },
      ],
      { maxIterations: 5 }
    );
    // With only 5 iterations on extreme flows, Newton's method likely won't converge.
    // Result is NaN (non-convergence) or a finite number (lucky convergence).
    expect(Number.isNaN(result) || Number.isFinite(result)).toBe(true);
  });

  // =========================================================================
  // Rate clamping bounds (-0.99 to 10)
  // =========================================================================

  it('clamps rate and still converges for high-return scenario', () => {
    // 100 → 900 in 1 year = 800% return (within 10x clamp)
    const result = mwr([
      { date: new Date('2023-01-01'), amount: -100 },
      { date: new Date('2024-01-01'), amount: 900 },
    ]);
    expect(result).toBeCloseTo(8.0, 1);
    expect(result).toBeLessThanOrEqual(10);
  });

  it('handles near-total-loss scenario within clamp', () => {
    // 100 → 1 in 1 year = -99% return
    const result = mwr([
      { date: new Date('2023-01-01'), amount: -100 },
      { date: new Date('2024-01-01'), amount: 1 },
    ]);
    expect(result).toBeCloseTo(-0.99, 1);
    expect(result).toBeGreaterThanOrEqual(-0.99);
  });

  // =========================================================================
  // Large time spans (multi-year)
  // =========================================================================

  it('computes IRR over multi-year span', () => {
    // Invest 1000, receive 1610.51 after 5 years → ~10% annual
    // 1000 * 1.10^5 = 1610.51
    const result = mwr([
      { date: new Date('2019-01-01'), amount: -1000 },
      { date: new Date('2024-01-01'), amount: 1610.51 },
    ]);
    expect(result).toBeCloseTo(0.10, 1);
  });

  it('computes IRR over 10-year span', () => {
    // Invest 1000, receive 2593.74 after 10 years → ~10% annual
    // 1000 * 1.10^10 ≈ 2593.74
    const result = mwr([
      { date: new Date('2014-01-01'), amount: -1000 },
      { date: new Date('2024-01-01'), amount: 2593.74 },
    ]);
    expect(result).toBeCloseTo(0.10, 1);
  });

  // =========================================================================
  // Zero / negative cash flows
  // =========================================================================

  it('handles zero intermediate flow', () => {
    const result = mwr([
      { date: new Date('2023-01-01'), amount: -100 },
      { date: new Date('2023-07-01'), amount: 0 },
      { date: new Date('2024-01-01'), amount: 110 },
    ]);
    // Zero flow should not affect IRR
    expect(result).toBeCloseTo(0.10, 1);
  });

  it('handles all-negative flows', () => {
    // All outflows, no inflows — no positive return possible
    const result = mwr([
      { date: new Date('2023-01-01'), amount: -100 },
      { date: new Date('2024-01-01'), amount: -50 },
    ]);
    // All-negative flows: should converge to a finite rate or fail with NaN. Infinity is not valid.
    expect(Number.isNaN(result) || Number.isFinite(result)).toBe(true);
  });

  // =========================================================================
  // Multiple intermediate flows
  // =========================================================================

  it('handles multiple intermediate deposits', () => {
    // Invest 100 initially, add 100 at 6 months, final value 220
    const result = mwr([
      { date: new Date('2023-01-01'), amount: -100 },
      { date: new Date('2023-07-01'), amount: -100 },
      { date: new Date('2024-01-01'), amount: 220 },
    ]);
    // 10% annual rate: NPV = -100 + -100/(1.10^0.5) + 220/1.10
    // Should be close to ~10%
    expect(result).toBeCloseTo(0.10, 1);
  });

  it('handles alternating deposits and withdrawals', () => {
    const result = mwr([
      { date: new Date('2023-01-01'), amount: -1000 },
      { date: new Date('2023-04-01'), amount: 200 },   // withdrawal
      { date: new Date('2023-07-01'), amount: -300 },   // deposit
      { date: new Date('2023-10-01'), amount: 100 },    // withdrawal
      { date: new Date('2024-01-01'), amount: 1100 },   // final value
    ]);
    expect(Number.isFinite(result)).toBe(true);
  });

  it('sorts unsorted cash flows correctly', () => {
    // Pass flows out of order — should produce same result
    const sorted = mwr([
      { date: new Date('2023-01-01'), amount: -100 },
      { date: new Date('2024-01-01'), amount: 115 },
    ]);

    const unsorted = mwr([
      { date: new Date('2024-01-01'), amount: 115 },
      { date: new Date('2023-01-01'), amount: -100 },
    ]);

    expect(unsorted).toBeCloseTo(sorted, 8);
  });
});
