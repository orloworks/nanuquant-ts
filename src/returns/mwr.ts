/**
 * Money-Weighted Return (MWR) calculation using Newton-Raphson iteration.
 *
 * MWR (also known as IRR - Internal Rate of Return) measures investor
 * experience including the timing of deposits and withdrawals. It finds
 * the discount rate that makes the NPV of all cash flows equal to zero.
 */

/**
 * Input cash flow for MWR calculation.
 */
export interface MwrCashFlow {
  /** Date of the cash flow */
  date: Date;
  /** Amount: negative = outflow (investment), positive = inflow (withdrawal or final value) */
  amount: number;
}

/**
 * Options for MWR calculation.
 */
export interface MwrOptions {
  /** Maximum iterations for Newton-Raphson (default: 100) */
  maxIterations?: number;
  /** Convergence tolerance (default: 1e-10) */
  tolerance?: number;
}

/**
 * Calculate years between two dates.
 * Uses 365.25 days/year to account for leap years.
 */
function yearsBetween(date1: Date, date2: Date): number {
  const msPerYear = 365.25 * 24 * 60 * 60 * 1000;
  return (date2.getTime() - date1.getTime()) / msPerYear;
}

/**
 * Money-Weighted Return (MWR) using Newton-Raphson iteration.
 *
 * Finds r where NPV of all cash flows = 0:
 * CF0 + CF1/(1+r)^t1 + CF2/(1+r)^t2 + ... + CFn/(1+r)^tn = 0
 *
 * This is equivalent to finding the Internal Rate of Return (IRR).
 *
 * @param cashFlows - Array of { date: Date, amount: number }
 *   - amount: negative = outflow (investment), positive = inflow (withdrawal or final value)
 * @param options - { maxIterations?: number, tolerance?: number }
 * @returns MWR as annualized decimal (e.g., 0.10 for 10% annual return)
 *
 * @example
 * ```ts
 * // Simple investment: $100 becomes $115 after 1 year
 * mwr([
 *   { date: new Date('2023-01-01'), amount: -100 },  // Initial investment
 *   { date: new Date('2024-01-01'), amount: 115 }    // Final value
 * ]);
 * // Returns ~0.15 (15% annualized return)
 *
 * // With additional investment mid-year
 * mwr([
 *   { date: new Date('2023-01-01'), amount: -100 },  // Initial
 *   { date: new Date('2023-07-01'), amount: -50 },   // Add more
 *   { date: new Date('2024-01-01'), amount: 165 }    // Final value
 * ]);
 * // Returns ~0.10 (10% annualized return)
 * ```
 */
export function mwr(cashFlows: MwrCashFlow[], options?: MwrOptions): number {
  const { maxIterations = 100, tolerance = 1e-10 } = options ?? {};

  // Need at least 2 cash flows (initial and final)
  if (cashFlows.length < 2) {
    return 0;
  }

  // Sort by date
  const sorted = [...cashFlows].sort(
    (a, b) => a.date.getTime() - b.date.getTime()
  );

  // Check for all same-day flows
  const firstDate = sorted[0].date.getTime();
  const lastDate = sorted[sorted.length - 1].date.getTime();
  if (firstDate === lastDate) {
    // All flows on same day - return simple ratio minus 1
    const totalIn = sorted
      .filter((f) => f.amount < 0)
      .reduce((sum, f) => sum - f.amount, 0);
    const totalOut = sorted
      .filter((f) => f.amount > 0)
      .reduce((sum, f) => sum + f.amount, 0);

    if (totalIn === 0) return 0;
    return totalOut / totalIn - 1;
  }

  // Precompute years from first date for each cash flow
  const baseDate = sorted[0].date;
  const flows = sorted.map((cf) => ({
    amount: cf.amount,
    years: yearsBetween(baseDate, cf.date),
  }));

  // Newton-Raphson iteration
  // NPV(r) = sum of CF * (1+r)^(-years)
  // NPV'(r) = sum of -CF * years * (1+r)^(-years-1)

  let r = 0.1; // Initial guess: 10%

  for (let iter = 0; iter < maxIterations; iter++) {
    let npv = 0;
    let derivative = 0;

    for (const flow of flows) {
      const { amount, years } = flow;

      if (years === 0) {
        // Flow at t=0: no discounting
        npv += amount;
        // Derivative is 0 for t=0
      } else {
        // Discount factor: (1+r)^(-years)
        const base = 1 + r;

        // Handle edge case where base could be 0 or negative
        if (base <= 0) {
          // Rate is too negative, clamp and retry
          r = Math.max(r, -0.99);
          continue;
        }

        const discountFactor = Math.pow(base, -years);
        npv += amount * discountFactor;

        // Derivative: -amount * years * (1+r)^(-years-1)
        derivative += -amount * years * Math.pow(base, -years - 1);
      }
    }

    // Check convergence
    if (Math.abs(npv) < tolerance) {
      return r;
    }

    // Newton-Raphson step
    if (Math.abs(derivative) < 1e-15) {
      // Derivative too small, use bisection-like fallback
      r += npv > 0 ? 0.01 : -0.01;
    } else {
      const step = npv / derivative;
      r = r - step;
    }

    // Clamp to prevent divergence
    // Rate bounded between -99% (total loss) and 1000% (10x annual)
    r = Math.max(-0.99, Math.min(10, r));
  }

  // Non-convergence - return NaN or last estimate
  // For practical use, return NaN to signal convergence failure
  if (Math.abs(r) > 5) {
    // Unreasonable rate, likely non-convergence
    return NaN;
  }

  return r;
}
