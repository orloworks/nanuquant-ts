/**
 * Money-Weighted Return (MWR): the annualised internal rate of return of the flows.
 *
 * References: Press, W. H. et al. (2007), *Numerical Recipes*, 3rd ed., section 9.4
 * (safeguarded Newton-Raphson, `rtsafe`).
 */

import { MetricsError } from '../exceptions';
import { annualize, modifiedDietz } from './dietz';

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
  /** Iteration limit for the root finder (default: 100) */
  maxIterations?: number;
  /** Convergence tolerance on the rate, relative to `1 + |r|` (default: 1e-10) */
  tolerance?: number;
}

const SECONDS_PER_YEAR = 365.25 * 86400;

// Rates at which the NPV is evaluated, from near total loss to +1e8 %.
const RATE_GRID = [
  -0.999999, -0.99999, -0.9999, -0.999, -0.99, -0.9, -0.75, -0.5, -0.25, 0.0,
  0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0, 1e3, 1e4, 1e6,
];
const GUESS = 0.1; // of several IRRs, the one nearest this rate is returned

const dot = (a: number[], b: number[]): number => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

/** NPV of the flows at `rate` and its derivative with respect to the rate. */
function npv(rate: number, amounts: number[], years: number[]): [number, number] {
  const discount = years.map((t) => Math.pow(1 + rate, -t));
  return [dot(amounts, discount), -dot(amounts.map((a, k) => a * years[k]), discount) / (1 + rate)];
}

/** Newton-Raphson kept inside `[a, b]`, bisecting when a step leaves or stalls. */
function solveBracketed(
  amounts: number[],
  years: number[],
  a: number,
  fa: number,
  b: number,
  maxIterations: number,
  tolerance: number
): number {
  let [lo, hi] = fa < 0 ? [a, b] : [b, a]; // NPV(lo) < 0 < NPV(hi)
  let x = Math.min(a, b) < 0.1 && 0.1 < Math.max(a, b) ? 0.1 : 0.5 * (a + b);
  let stepOld = Math.abs(b - a);
  let step = stepOld;
  let [f, df] = npv(x, amounts, years);
  for (let it = 0; it < maxIterations; it++) {
    const newtonOk =
      Number.isFinite(f) &&
      Number.isFinite(df) &&
      df !== 0 &&
      ((x - hi) * df - f) * ((x - lo) * df - f) < 0 && // Newton stays in bracket
      Math.abs(2 * f) <= Math.abs(stepOld * df); // and converges at least as fast as halving
    stepOld = step;
    if (newtonOk) {
      step = f / df;
      x -= step;
    } else {
      step = 0.5 * (hi - lo);
      x = lo + step;
    }
    if (Math.abs(step) <= tolerance * (1 + Math.abs(x))) return x;
    [f, df] = npv(x, amounts, years);
    if (f === 0) return x;
    if (f < 0) lo = x;
    else hi = x;
  }
  return x;
}

/** `sum_k c_k exp(-t_k u)` times a positive factor that keeps it finite. */
function expSum(c: number[], t: number[], u: number): number {
  const e = t.map((tk) => -tk * u);
  let m = -Infinity;
  for (const v of e) if (v > m) m = v;
  return dot(c, e.map((v) => Math.exp(v - m)));
}

function bisect(c: number[], t: number[], a: number, b: number): number {
  let fa = expSum(c, t, a);
  for (let it = 0; it < 200; it++) {
    const mid = 0.5 * (a + b);
    if (!(a < mid && mid < b)) break;
    const fm = expSum(c, t, mid);
    if (fm === 0) return mid;
    if (fm < 0 === fa < 0) {
      a = mid;
      fa = fm;
    } else {
      b = mid;
    }
  }
  return 0.5 * (a + b);
}

const crosses = (fa: number, fb: number): boolean => (fa < 0 && 0 < fb) || (fb < 0 && 0 < fa);

/**
 * Points of `(lo, hi)` that leave at most one root of `h(u) = sum_k c_k exp(-t_k u)`
 * between consecutive ones; `t` strictly increasing. Descartes' rule bounds the roots
 * by the sign changes of `c`; by Rolle, the derivative of `exp(tau u) h(u)` (with
 * `tau` inside a sign change) has a root between any two roots of `h`, and one sign
 * change fewer, so its roots, found the same way, separate those of `h`.
 */
function rootSeparators(c: number[], t: number[], lo: number, hi: number): number[] {
  const levels: [number[], number[]][] = [];
  for (;;) {
    const flips: number[] = [];
    for (let k = 0; k + 1 < c.length; k++) if (Math.sign(c[k + 1]) !== Math.sign(c[k])) flips.push(k);
    if (flips.length < 2) break; // at most one root below: the next level has none
    const k = flips[0];
    const tau = 0.5 * (t[k] + t[k + 1]);
    let next = c.map((ck, i) => ck * (tau - t[i]));
    let peak = 0;
    for (const v of next) if (Math.abs(v) > peak) peak = Math.abs(v);
    next = next.map((v) => v / peak); // a positive scale: keeps the coefficients in range
    const keep = next.map((v) => v !== 0);
    t = t.filter((_, i) => keep[i]);
    c = next.filter((_, i) => keep[i]);
    levels.push([c, t]);
  }

  let roots: number[] = [];
  for (let level = levels.length - 1; level >= 0; level--) {
    const [lc, lt] = levels[level];
    const points = [lo, ...roots, hi];
    const values = points.map((u) => expSum(lc, lt, u));
    const next = points.slice(1, -1).filter((_, i) => values[i + 1] === 0);
    for (let i = 0; i + 1 < points.length; i++) {
      if (crosses(values[i], values[i + 1])) next.push(bisect(lc, lt, points[i], points[i + 1]));
    }
    roots = next.sort((x, y) => x - y);
  }
  return roots;
}

/**
 * Money-Weighted Return (MWR): the annualised internal rate of return of the flows,
 * `r` with `sum_k CF_k (1 + r)^(-t_k) = 0`, `t_k` in years of 365.25 days after the
 * earliest flow.
 *
 * Every IRR between -99.9999% and +1e8% a year is found and the one nearest 10% is
 * returned (flows that change sign more than once can have several). In
 * `u = log(1 + r)` the NPV is a sum of exponentials with at most as many roots as its
 * flows have sign changes (Descartes' rule); the extrema separating the roots are
 * located first from the derivative's roots, so two close roots are never missed. The
 * NPV is then evaluated at those points and on a fixed grid of rates, and each sign
 * change is solved by Newton-Raphson with a bracketing safeguard (`rtsafe`).
 *
 * When no sign change is found (every flow has the same sign, nothing is received, the
 * IRR is beyond +1e8%, a double root, or roots where the NPV overflows), the result is
 * the Modified Dietz return of the flows over their span, annualised (-1 for a total
 * loss, NaN when the average invested capital is not positive).
 *
 * @param cashFlows - Array of { date: Date, amount: number }, any order.
 *   - amount: negative = outflow (investment), positive = inflow (withdrawal or final value)
 * @param options - { maxIterations?: number, tolerance?: number }
 * @returns MWR as annualized decimal. 0 for fewer than two flows. With every flow on
 *   the same date, `received / invested - 1` (0 if nothing was invested). 0 when the
 *   flows cancel on every date (every rate is an IRR).
 * @throws MetricsError if an amount is not finite.
 * @throws TypeError if a date is not a valid Date.
 *
 * @example
 * ```ts
 * mwr([
 *   { date: new Date('2023-01-01'), amount: -100 },
 *   { date: new Date('2023-07-01'), amount: -50 },
 *   { date: new Date('2024-01-01'), amount: 165 },
 * ]); // 0.120574
 * ```
 */
export function mwr(cashFlows: MwrCashFlow[], options?: MwrOptions): number {
  const { maxIterations = 100, tolerance = 1e-10 } = options ?? {};
  for (const f of cashFlows) {
    if (!(f.date instanceof Date) || Number.isNaN(f.date.getTime())) {
      throw new TypeError('dates must be valid Date values');
    }
  }
  if (!cashFlows.every((f) => Number.isFinite(f.amount))) {
    throw new MetricsError('amounts must be finite');
  }
  if (cashFlows.length < 2) return 0;

  const sorted = [...cashFlows].sort((a, b) => a.date.getTime() - b.date.getTime());
  const first = sorted[0].date.getTime();
  const cf = sorted.map((f) => f.amount);
  const years = sorted.map((f) => (f.date.getTime() - first) / 1000 / SECONDS_PER_YEAR);
  const span = years[years.length - 1];
  if (span === 0) {
    let invested = 0;
    let received = 0;
    for (const a of cf) {
      if (a < 0) invested -= a;
      else if (a > 0) received += a;
    }
    return invested === 0 ? 0 : received / invested - 1;
  }

  // Merge flows on the same date: the root isolation needs distinct times.
  const times: number[] = [];
  const merged: number[] = [];
  for (let k = 0; k < cf.length; k++) {
    if (times.length && times[times.length - 1] === years[k]) merged[merged.length - 1] += cf[k];
    else {
      times.push(years[k]);
      merged.push(0 + cf[k]);
    }
  }
  const nz = merged.map((m) => m !== 0);
  if (!nz.some(Boolean)) return 0; // the flows cancel on every date: every rate is a root
  const lo = Math.log1p(RATE_GRID[0]);
  const hi = Math.log1p(RATE_GRID[RATE_GRID.length - 1]);
  const separators = rootSeparators(
    merged.filter((_, i) => nz[i]),
    times.filter((_, i) => nz[i]),
    lo,
    hi
  );
  const rates = [...new Set([...RATE_GRID, ...separators.map(Math.expm1)])].sort((a, b) => a - b);

  const values = rates.map((r) => npv(r, cf, years)[0]);
  const roots = rates.filter((_, i) => values[i] === 0);
  for (let i = 0; i + 1 < rates.length; i++) {
    const [fa, fb] = [values[i], values[i + 1]];
    if (Number.isFinite(fa) && Number.isFinite(fb) && crosses(fa, fb)) {
      roots.push(solveBracketed(cf, years, rates[i], fa, rates[i + 1], maxIterations, tolerance));
    }
  }
  if (roots.length) {
    let best = roots[0];
    for (const r of roots) if (Math.abs(r - GUESS) < Math.abs(best - GUESS)) best = r;
    return best;
  }

  // No IRR: Modified Dietz of the flows (the account starts and ends at 0; investing
  // is a deposit, so the flows into it are -cf), annualised.
  const spanDays = span * 365.25;
  const total = modifiedDietz(0, 0, cf.map((a) => -a), years.map((y) => y * 365.25), spanDays);
  return Number.isNaN(total) ? total : annualize(total, spanDays);
}
