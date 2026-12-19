/**
 * One-period returns of an account with external cash flows (Dietz methods), and
 * annualisation of a total return.
 *
 * References: Dietz, P. O. (1966), *Pension Funds: Measuring Investment
 * Performance*; CFA Institute (2020), *Global Investment Performance Standards*.
 */

import { MetricsError } from '../exceptions';

function dietz(startValue: number, endValue: number, flows: number[], weights: number[]): number {
  if (!Number.isFinite(startValue)) throw new MetricsError(`startValue must be finite, got ${startValue}`);
  if (!Number.isFinite(endValue)) throw new MetricsError(`endValue must be finite, got ${endValue}`);
  if (!flows.every(Number.isFinite)) throw new MetricsError('flows must be finite');
  let weighted = 0;
  let total = 0;
  let scale = Math.abs(startValue);
  for (let i = 0; i < flows.length; i++) {
    weighted += weights[i] * flows[i];
    total += flows[i];
    scale += Math.abs(flows[i]);
  }
  const denominator = startValue + weighted;
  // Average capital at or near zero: the return is undefined, not huge.
  if (denominator <= 1e-12 * scale || denominator <= 0) return NaN;
  return (endValue - startValue - total) / denominator;
}

/**
 * Modified Dietz return of one period with external cash flows:
 * `(EMV - BMV - sum F_i) / (BMV + sum w_i F_i)`, with
 * `w_i = (periodDays - flowDays_i) / periodDays`.
 *
 * @param startValue - Account value at the start of the period (BMV).
 * @param endValue - Account value at the end (EMV), flows included.
 * @param flows - External flows: a deposit is positive, a withdrawal negative.
 * @param flowDays - Day offset of each flow from the period start, in `[0, periodDays]`.
 *   Day 0 is invested for the whole period (weight 1); `periodDays`, not at all.
 * @param periodDays - Length of the period in days (any consistent unit).
 * @returns Return of the period, not annualised. NaN when the average invested
 *   capital is zero, negative or negligible (`<= 1e-12 * (|BMV| + sum |F_i|)`).
 * @throws MetricsError if `flows` and `flowDays` differ in length, a value is not
 *   finite, `periodDays <= 0`, or a flow day lies outside `[0, periodDays]`.
 *
 * @example
 * ```ts
 * modifiedDietz(1000, 1200, [100], [15], 30); // 0.0952380952 (100 / 1050)
 * modifiedDietz(1000, 1100, [], [], 30);      // 0.1
 * ```
 */
export function modifiedDietz(
  startValue: number,
  endValue: number,
  flows: number[],
  flowDays: number[],
  periodDays: number
): number {
  if (flows.length !== flowDays.length) {
    throw new MetricsError(`flows and flowDays differ in length: ${flows.length} vs ${flowDays.length}`);
  }
  if (!(Number.isFinite(periodDays) && periodDays > 0)) {
    throw new MetricsError(`periodDays must be positive, got ${periodDays}`);
  }
  if (!flowDays.every((d) => d >= 0 && d <= periodDays)) {
    throw new MetricsError(`flowDays must lie in [0, ${periodDays}]`);
  }
  return dietz(startValue, endValue, flows, flowDays.map((d) => (periodDays - d) / periodDays));
}

/**
 * Simple (original) Dietz return, every flow assumed mid-period:
 * `(EMV - BMV - sum F_i) / (BMV + 0.5 * sum F_i)`.
 *
 * @param startValue - Account value at the start of the period.
 * @param endValue - Account value at the end, flows included.
 * @param flows - External flows: a deposit is positive, a withdrawal negative.
 * @returns Return of the period, not annualised; NaN when the denominator is zero,
 *   negative or negligible, as in {@link modifiedDietz}.
 * @throws MetricsError if a value is not finite.
 *
 * @example
 * ```ts
 * simpleDietz(1000, 1200, [100]); // 0.0952380952
 * ```
 */
export function simpleDietz(startValue: number, endValue: number, flows: number[]): number {
  return dietz(startValue, endValue, flows, flows.map(() => 0.5));
}

/**
 * Annualise a total return earned over `days`:
 * `expm1(log1p(R) * daysPerYear / days)`, i.e. `(1 + R)^(daysPerYear / days) - 1`
 * without losing precision on small returns.
 *
 * GIPS advises against annualising periods shorter than a year; this function does
 * not enforce that.
 *
 * @param totalReturn - Total return over the period, as a fraction.
 * @param days - Length of the period in days.
 * @param daysPerYear - Days in a year in the unit of `days`: 365.25 (calendar, default)
 *   or 252 (trading).
 * @returns Annualised return. -1 for a total return of -100% or worse; NaN for NaN;
 *   Infinity when the rate overflows.
 * @throws MetricsError if `days` or `daysPerYear` is not positive.
 *
 * @example
 * ```ts
 * annualize(0.21, 730.5); // 0.1
 * annualize(-1.5, 100);   // -1
 * ```
 */
export function annualize(totalReturn: number, days: number, daysPerYear: number = 365.25): number {
  if (!(days > 0 && daysPerYear > 0)) {
    throw new MetricsError(`days and daysPerYear must be positive, got ${days}, ${daysPerYear}`);
  }
  if (totalReturn <= -1) return -1;
  return Math.expm1((Math.log1p(totalReturn) * daysPerYear) / days);
}
