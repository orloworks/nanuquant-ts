/**
 * Normal distribution functions for nanuquant.
 *
 * Provides approximations for normal distribution functions without external dependencies.
 */

// W. J. Cody (1969), "Rational Chebyshev approximations for the error function",
// Math. Comp. 23(107): 631-637; coefficients from his CALERF routine, written as the
// shortest decimals that parse to the same doubles.
const ERF_A = [
  3.1611237438705655, 113.86415415105016, 377.485237685302,
  3209.3775891384694, 0.18577770618460315,
];
const ERF_B = [
  23.601290952344122, 244.02463793444417, 1282.6165260773723,
  2844.236833439171,
];
const ERF_C = [
  0.5641884969886701, 8.883149794388377, 66.11919063714163,
  298.6351381974001, 881.952221241769, 1712.0476126340707,
  2051.0783778260716, 1230.3393547979972, 2.1531153547440383e-8,
];
const ERF_D = [
  15.744926110709835, 117.6939508913125, 537.1811018620099,
  1621.3895745666903, 3290.7992357334597, 4362.619090143247,
  3439.3676741437216, 1230.3393548037495,
];
const ERF_P = [
  0.30532663496123236, 0.36034489994980445, 0.12578172611122926,
  0.016083785148742275, 0.0006587491615298378, 0.016315387137302097,
];
const ERF_Q = [
  2.568520192289822, 1.8729528499234673, 0.5279051029514285,
  0.06051834131244132, 0.0023352049762686918,
];
const ONE_OVER_SQRT_PI = 0.5641895835477563;

/**
 * Complementary error function, erfc(x) = 1 - erf(x).
 *
 * W. J. Cody's rational Chebyshev approximation (absolute error ~1e-16; relative
 * error ~1e-15 in the tails, where 1 - erf(x) would lose all digits).
 */
function erfc(x: number): number {
  const y = Math.abs(x);
  let result: number;
  if (y <= 0.46875) {
    const ysq = y > 1.11e-16 ? y * y : 0;
    let num = ERF_A[4] * ysq;
    let den = ysq;
    for (let i = 0; i < 3; i++) {
      num = (num + ERF_A[i]) * ysq;
      den = (den + ERF_B[i]) * ysq;
    }
    return 1 - (x * (num + ERF_A[3])) / (den + ERF_B[3]);
  }
  if (y <= 4) {
    let num = ERF_C[8] * y;
    let den = y;
    for (let i = 0; i < 7; i++) {
      num = (num + ERF_C[i]) * y;
      den = (den + ERF_D[i]) * y;
    }
    result = (num + ERF_C[7]) / (den + ERF_D[7]);
  } else if (y >= 26.543) {
    result = 0; // below the smallest double
  } else {
    const ysq = 1 / (y * y);
    let num = ERF_P[5] * ysq;
    let den = ysq;
    for (let i = 0; i < 4; i++) {
      num = (num + ERF_P[i]) * ysq;
      den = (den + ERF_Q[i]) * ysq;
    }
    result = (ONE_OVER_SQRT_PI - (ysq * (num + ERF_P[4])) / (den + ERF_Q[4])) / y;
  }
  if (result !== 0) {
    // exp(-y^2) split as exp(-r^2) * exp(-(y - r)(y + r)), r = y rounded down to 1/16,
    // so the large exponent is computed without cancellation.
    const r = Math.floor(y * 16) / 16;
    result *= Math.exp(-r * r) * Math.exp(-(y - r) * (y + r));
  }
  return x < 0 ? 2 - result : result;
}

/**
 * Standard normal cumulative distribution function (CDF).
 *
 * Computed as erfc(-x / sqrt(2)) / 2 with W. J. Cody's rational Chebyshev erfc.
 * Absolute error below 1e-15 (checked against scipy on [-10, 10]); the lower tail
 * keeps its relative precision.
 *
 * @param x - Value to evaluate.
 * @returns P(Z <= x) for standard normal Z.
 */
export function normCdf(x: number): number {
  return 0.5 * erfc(-x / Math.SQRT2);
}

/**
 * Standard normal probability density function (PDF).
 *
 * @param x - Value to evaluate.
 * @returns PDF value at x.
 */
export function normPdf(x: number): number {
  return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
}

/**
 * Standard normal quantile function (inverse CDF / percent point function).
 *
 * Uses Abramowitz and Stegun rational approximation (equation 26.2.23).
 * Accuracy: approximately 4.5×10^-4
 *
 * @param p - Probability value (0 < p < 1).
 * @param mean - Mean of the distribution. Default: 0.
 * @param std - Standard deviation of the distribution. Default: 1.
 * @returns The value x such that P(X <= x) = p.
 */
export function normPpf(p: number, mean: number = 0, std: number = 1): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  if (p === 0.5) return mean;

  // Use rational approximation for standard normal
  const sign = p < 0.5 ? -1 : 1;
  const p2 = p < 0.5 ? p : 1 - p;

  // Coefficients for rational approximation
  const c0 = 2.515517;
  const c1 = 0.802853;
  const c2 = 0.010328;
  const d1 = 1.432788;
  const d2 = 0.189269;
  const d3 = 0.001308;

  const t = Math.sqrt(-2 * Math.log(p2));
  const z =
    t -
    (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t);

  return mean + sign * z * std;
}

/**
 * Higher accuracy normal quantile function using Acklam's algorithm.
 *
 * Acklam's rational approximation (relative error ~1.15×10^-9) refined by one
 * Halley step on {@link normCdf}, which brings it to near machine precision.
 *
 * @param p - Probability value (0 < p < 1).
 * @param mean - Mean of the distribution. Default: 0.
 * @param std - Standard deviation of the distribution. Default: 1.
 * @returns The value x such that P(X <= x) = p.
 */
export function normPpfAccurate(
  p: number,
  mean: number = 0,
  std: number = 1
): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  if (p === 0.5) return mean;

  // Coefficients in rational approximations
  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
    1.383577518672690e2, -3.066479806614716e1, 2.506628277459239e0,
  ];

  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
    6.680131188771972e1, -1.328068155288572e1,
  ];

  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838e0,
    -2.549732539343734e0, 4.374664141464968e0, 2.938163982698783e0,
  ];

  const d = [
    7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996e0,
    3.754408661907416e0,
  ];

  // Define break-points
  const pLow = 0.02425;
  const pHigh = 1 - pLow;

  let q: number;
  let r: number;
  let z: number;

  if (p < pLow) {
    // Rational approximation for lower region
    q = Math.sqrt(-2 * Math.log(p));
    z =
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p <= pHigh) {
    // Rational approximation for central region
    q = p - 0.5;
    r = q * q;
    z =
      ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) *
        q) /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    // Rational approximation for upper region
    q = Math.sqrt(-2 * Math.log(1 - p));
    z =
      -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }

  // One Halley step. Above the median the residual uses the upper tail,
  // Phi(z) - p = (1 - p) - Phi(-z), so it keeps its digits near p = 1.
  const e = p < 0.5 ? normCdf(z) - p : 1 - p - normCdf(-z);
  const u = e * Math.sqrt(2 * Math.PI) * Math.exp((z * z) / 2);
  z = z - u / (1 + (z * u) / 2);

  return mean + z * std;
}
