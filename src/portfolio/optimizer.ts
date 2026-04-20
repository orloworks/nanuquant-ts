/**
 * Nelder-Mead simplex optimizer for portfolio weight optimization.
 * Zero external dependencies — runs in CF Worker V8 isolates.
 *
 * Search space: N-1 free variables mapped to N weights via softmax transform,
 * ensuring positive weights summing to 1.0. Min/max weight constraints are
 * enforced via penalty terms.
 */

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type OptimizationObjective =
  | "max_return"
  | "max_sharpe"
  | "min_drawdown"
  | "min_volatility"
  | "max_calmar";

export const OBJECTIVE_LABELS: Record<OptimizationObjective, string> = {
  max_return: "Max Return",
  max_sharpe: "Max Sharpe",
  min_drawdown: "Min Drawdown",
  min_volatility: "Min Volatility",
  max_calmar: "Max Calmar",
};

export interface OptimizerConfig {
  maxIterations: number; // default 500
  tolerance: number; // default 1e-8
  initialStep: number; // default 0.05
  restarts: number; // default 4
  seed?: number; // Deterministic seed for reproducible restarts
}

export interface OptimizeWeightsResult {
  weights: number[]; // Optimal weights summing to 1.0
  objectiveValue: number; // Best objective value found
  converged: boolean; // True if tolerance reached, false if hit maxIterations
  iterations: number; // Total iterations across all restarts
  nanCount: number; // Number of times objective returned non-finite values
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (LCG)
// ---------------------------------------------------------------------------

/** Simple linear congruential generator — deterministic, no Math.random. */
function createLcg(seed: number): () => number {
  let state = seed >>> 0; // Ensure unsigned 32-bit
  return () => {
    // Numerical Recipes LCG parameters
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 0x100000000; // [0, 1)
  };
}

// ---------------------------------------------------------------------------
// Softmax transform: N-1 free vars → N weights summing to 1
// ---------------------------------------------------------------------------

function softmax(x: number[]): number[] {
  const n = x.length + 1;
  // Last element implicitly 0 (the "pivot")
  const vals = new Array(n);
  let maxVal = 0; // pivot value
  for (let i = 0; i < x.length; i++) {
    if (x[i] > maxVal) maxVal = x[i];
    vals[i] = x[i];
  }
  vals[n - 1] = 0;

  let sumExp = 0;
  for (let i = 0; i < n; i++) {
    vals[i] = Math.exp(vals[i] - maxVal);
    sumExp += vals[i];
  }
  for (let i = 0; i < n; i++) {
    vals[i] /= sumExp;
  }
  return vals;
}

// ---------------------------------------------------------------------------
// Penalty for weight constraint violations
// ---------------------------------------------------------------------------

function constraintPenalty(
  weights: number[],
  minWeight: number,
  maxWeight: number,
): number {
  let penalty = 0;
  const scale = 1000; // penalty coefficient
  for (let i = 0; i < weights.length; i++) {
    if (weights[i] < minWeight) {
      const violation = minWeight - weights[i];
      penalty += scale * violation * violation;
    }
    if (weights[i] > maxWeight) {
      const violation = weights[i] - maxWeight;
      penalty += scale * violation * violation;
    }
  }
  return penalty;
}

// ---------------------------------------------------------------------------
// Nelder-Mead simplex optimizer (single run)
// ---------------------------------------------------------------------------

interface NelderMeadResult {
  point: number[];
  value: number;
  converged: boolean;
  iterations: number;
}

function nelderMead(
  fn: (x: number[]) => number,
  start: number[],
  initialStep: number,
  maxIterations: number,
  tolerance: number,
): NelderMeadResult {
  const dim = start.length;
  const n = dim + 1; // number of simplex vertices

  // Nelder-Mead parameters
  const alpha = 1.0; // reflection
  const gamma = 2.0; // expansion
  const rho = 0.5; // contraction
  const sigma = 0.5; // shrink

  // Initialize simplex: start + perturbations along each axis
  const simplex: number[][] = new Array(n);
  const values: number[] = new Array(n);

  simplex[0] = start.slice();
  values[0] = fn(start);

  for (let i = 0; i < dim; i++) {
    const vertex = start.slice();
    vertex[i] += initialStep;
    simplex[i + 1] = vertex;
    values[i + 1] = fn(vertex);
  }

  let iterations = 0;
  let converged = false;

  for (; iterations < maxIterations; iterations++) {
    // Sort vertices by function value
    const indices = Array.from({ length: n }, (_, i) => i);
    indices.sort((a, b) => values[a] - values[b]);

    const sorted: number[][] = new Array(n);
    const sortedVals: number[] = new Array(n);
    for (let i = 0; i < n; i++) {
      sorted[i] = simplex[indices[i]];
      sortedVals[i] = values[indices[i]];
    }
    for (let i = 0; i < n; i++) {
      simplex[i] = sorted[i];
      values[i] = sortedVals[i];
    }

    // Check convergence: range of values across simplex
    const range = values[n - 1] - values[0];
    if (range < tolerance) {
      converged = true;
      break;
    }

    // Centroid of all but worst vertex
    const centroid = new Array(dim).fill(0);
    for (let i = 0; i < n - 1; i++) {
      for (let j = 0; j < dim; j++) {
        centroid[j] += simplex[i][j];
      }
    }
    for (let j = 0; j < dim; j++) centroid[j] /= n - 1;

    const worst = simplex[n - 1];

    // Reflection
    const reflected = new Array(dim);
    for (let j = 0; j < dim; j++) {
      reflected[j] = centroid[j] + alpha * (centroid[j] - worst[j]);
    }
    const fReflected = fn(reflected);

    if (fReflected < values[n - 2] && fReflected >= values[0]) {
      // Accept reflection
      simplex[n - 1] = reflected;
      values[n - 1] = fReflected;
      continue;
    }

    if (fReflected < values[0]) {
      // Expansion
      const expanded = new Array(dim);
      for (let j = 0; j < dim; j++) {
        expanded[j] = centroid[j] + gamma * (reflected[j] - centroid[j]);
      }
      const fExpanded = fn(expanded);

      if (fExpanded < fReflected) {
        simplex[n - 1] = expanded;
        values[n - 1] = fExpanded;
      } else {
        simplex[n - 1] = reflected;
        values[n - 1] = fReflected;
      }
      continue;
    }

    // Contraction
    const contracted = new Array(dim);
    if (fReflected < values[n - 1]) {
      // Outside contraction
      for (let j = 0; j < dim; j++) {
        contracted[j] = centroid[j] + rho * (reflected[j] - centroid[j]);
      }
    } else {
      // Inside contraction
      for (let j = 0; j < dim; j++) {
        contracted[j] = centroid[j] + rho * (worst[j] - centroid[j]);
      }
    }
    const fContracted = fn(contracted);

    if (fContracted < Math.min(fReflected, values[n - 1])) {
      simplex[n - 1] = contracted;
      values[n - 1] = fContracted;
      continue;
    }

    // Shrink: contract all vertices toward best
    const best = simplex[0];
    for (let i = 1; i < n; i++) {
      for (let j = 0; j < dim; j++) {
        simplex[i][j] = best[j] + sigma * (simplex[i][j] - best[j]);
      }
      values[i] = fn(simplex[i]);
    }
  }

  return {
    point: simplex[0],
    value: values[0],
    converged,
    iterations,
  };
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

const DEFAULT_CONFIG: OptimizerConfig = {
  maxIterations: 500,
  tolerance: 1e-8,
  initialStep: 0.05,
  restarts: 4,
  seed: 42,
};

/**
 * Find weight vectors that optimize a given objective function using
 * Nelder-Mead simplex with multiple random restarts.
 *
 * @param objectiveFn - Takes a weight vector (summing to 1), returns scalar (lower is better)
 * @param n - Number of assets (weights)
 * @param constraints - Min/max weight per asset
 * @param config - Optional partial config overrides
 * @returns Optimal weights and metadata
 */
export function optimizeWeights(
  objectiveFn: (weights: number[]) => number,
  n: number,
  constraints: { minWeight: number; maxWeight: number },
  config?: Partial<OptimizerConfig>,
): OptimizeWeightsResult {
  const cfg: OptimizerConfig = { ...DEFAULT_CONFIG, ...config };
  const dim = n - 1; // free variables (softmax pivot)

  if (n < 1) {
    throw new Error("optimizeWeights requires n >= 1");
  }
  if (n === 1) {
    const w = [1.0];
    return {
      weights: w,
      objectiveValue: objectiveFn(w),
      converged: true,
      iterations: 0,
      nanCount: 0,
    };
  }

  // Wrap objective: softmax transform + penalty + NaN guard
  let nanCount = 0;
  const NAN_SENTINEL = 1e12;
  const wrappedFn = (x: number[]): number => {
    const weights = softmax(x);
    const penalty = constraintPenalty(
      weights,
      constraints.minWeight,
      constraints.maxWeight,
    );
    const value = objectiveFn(weights) + penalty;
    if (!Number.isFinite(value)) {
      nanCount++;
      return NAN_SENTINEL;
    }
    return value;
  };

  const rng = createLcg(cfg.seed ?? 42);

  let bestResult: NelderMeadResult | null = null;
  let totalIterations = 0;
  let anyConverged = false;

  for (let r = 0; r < cfg.restarts; r++) {
    // Generate random start in softmax-space
    const start = new Array(dim);
    if (r === 0) {
      // First restart: start at equal weights (all zeros in softmax space)
      for (let i = 0; i < dim; i++) start[i] = 0;
    } else {
      for (let i = 0; i < dim; i++) {
        start[i] = (rng() - 0.5) * 2; // [-1, 1]
      }
    }

    const result = nelderMead(
      wrappedFn,
      start,
      cfg.initialStep,
      cfg.maxIterations,
      cfg.tolerance,
    );
    totalIterations += result.iterations;
    if (result.converged) anyConverged = true;

    if (bestResult === null || result.value < bestResult.value) {
      bestResult = result;
    }
  }

  const finalWeights = softmax(bestResult!.point);

  // If the best objective is the NaN sentinel, the optimizer never found a valid result
  const hitSentinel = bestResult!.value >= NAN_SENTINEL;

  return {
    weights: finalWeights,
    objectiveValue: bestResult!.value,
    converged: hitSentinel ? false : anyConverged,
    iterations: totalIterations,
    nanCount,
  };
}
