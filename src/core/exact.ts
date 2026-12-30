/** Exact binary64 arithmetic for historical risk thresholds. */
type Ratio = [bigint, bigint];
const one = 1n << 1074n;

// Represent each input as an integer multiple of the least positive binary64.
function units(view: DataView, value: number): bigint {
  view.setFloat64(0, value);
  const bits = view.getBigUint64(0);
  const exponent = (bits >> 52n) & 2047n;
  const fraction = bits & ((1n << 52n) - 1n);
  const magnitude = exponent
    ? ((1n << 52n) + fraction) << (exponent - 1n)
    : fraction;
  return value < 0 ? -magnitude : magnitude;
}

function less(a: Ratio, b: Ratio): boolean {
  return a[0] * b[1] < b[0] * a[1];
}

// Convert a nonnegative unit fraction only at the API boundary. Round to
// nearest, ties to even, without first converting huge integers to Number.
function weight([num, den]: Ratio): number {
  if (num === 0n) return 0;
  let bits = den.toString(2).length - num.toString(2).length;
  if ((num << BigInt(bits)) < den) bits++;
  const shift = Math.min(1074, 52 + bits);
  const scaled = num << BigInt(shift);
  const quotient = scaled / den;
  const twice = (scaled % den) * 2n;
  const up = twice > den || (twice === den && quotient % 2n === 1n);
  return Number(quotient + (up ? 1n : 0n)) * 2 ** -shift;
}

export function stressInterval(
  base: Float64Array, stress: Float64Array, budget: number, confidence: number,
  candidates?: readonly number[],
): [number, number] | null {
  const view = new DataView(new ArrayBuffer(8));
  const m = BigInt(base.length), n = BigInt(stress.length);
  const p = units(view, confidence);
  const q = one - p;
  const target = units(view, budget);
  // Include the exact endpoint cutoffs even when trying a small candidate set.
  const hints = candidates && [...new Set([
    base[Number(m * p / one)], stress[Number(n * p / one)], ...candidates,
  ])].sort((a, b) => b - a);
  let lo: Ratio = [0n, 1n], hi: Ratio = [1n, 1n];
  let leftOK = true, rightOK = true;
  let i = base.length, j = stress.length, k = 0;
  let sx = 0n, sy = 0n;
  while (hints ? k < hints.length : i > 0 || j > 0) {
    const t = hints ? hints[k++] : Math.max(i ? base[i-1] : -Infinity, j ? stress[j-1] : -Infinity);
    while (i && base[i-1] > t) sx += units(view, base[--i]);
    while (j && stress[j-1] > t) sy += units(view, stress[--j]);
    const u = units(view, t);
    const aboveX = m - BigInt(i), aboveY = n - BigInt(j);
    const gap = (u - target) * q;
    // Exact residuals at weights 0 and 1, with a common positive denominator.
    const a = (gap * m + (sx - aboveX * u) * one) * n;
    const b = (gap * n + (sy - aboveY * u) * one) * m;
    if (a < 0n && b < 0n) return null;
    while (i && base[i-1] === t) { i--; sx += u; }
    while (j && stress[j-1] === t) { j--; sy += u; }
    if (a < 0n || b < 0n) {
      const root: Ratio = a < 0n ? [-a, b - a] : [a, a - b];
      if ((a < 0n && less(lo, root)) || (b < 0n && less(root, hi))) {
        let supported = true;
        if (hints) {
          // A binding cutoff must straddle the requested tail probability.
          const x = (root[1] - root[0]) * n, y = root[0] * m;
          const mass = q * m * n * root[1];
          supported = (x * aboveX + y * aboveY) * one <= mass &&
            mass <= (x * (m - BigInt(i)) + y * (n - BigInt(j))) * one;
        }
        if (a < 0n) { lo = root; leftOK = supported; }
        else { hi = root; rightOK = supported; }
        if (less(hi, lo)) return null;
      }
    }
    // Once both tails are full, no lower cutoff can tighten the interval.
    if ((m - BigInt(i)) * one >= m * q && (n - BigInt(j)) * one >= n * q) break;
  }
  if (!leftOK || !rightOK) return stressInterval(base, stress, budget, confidence);
  return [weight(lo), weight(hi)];
}

export type Relation = -1 | 0 | 1;

/** Compare a nonconstant, finite sample with a finite annualized threshold. */
export function sharpeRelation(values: ArrayLike<number>, threshold: number): Relation {
  const view = new DataView(new ArrayBuffer(8));
  let total = 0n, squares = 0n;
  for (let i = 0; i < values.length; i++) {
    const x = units(view, values[i]);
    total += x;
    if (threshold) squares += x * x;
  }
  const direction = total < 0n ? -1 : total > 0n ? 1 : 0;
  const target = Math.sign(threshold);
  if (direction !== target || !direction) {
    return direction < target ? -1 : direction > target ? 1 : 0;
  }
  // The common scale cancels in S² / (nQ - S²). The threshold uses it once more.
  const n = BigInt(values.length), t = units(view, threshold);
  const left = 252n * (n - 1n) * total * total * one * one;
  const right = n * (n * squares - total * total) * t * t;
  if (left === right) return 0;
  return (left > right) === (direction > 0) ? 1 : -1;
}
