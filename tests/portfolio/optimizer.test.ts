import { describe, it, expect } from "vitest";
import {
  OBJECTIVE_LABELS,
  optimizeWeights,
} from "../../src/portfolio/optimizer";
import type { OptimizationObjective } from "../../src/portfolio/optimizer";

function sumWeights(w: number[]): number {
  return w.reduce((a, b) => a + b, 0);
}

describe("optimizer", () => {
  // -----------------------------------------------------------------------
  // Type and label coverage
  // -----------------------------------------------------------------------

  describe("OptimizationObjective", () => {
    it("OBJECTIVE_LABELS has exactly 11 values", () => {
      const keys = Object.keys(OBJECTIVE_LABELS);
      expect(keys).toHaveLength(11);
    });

    it("covers all 11 objective types", () => {
      const expected: OptimizationObjective[] = [
        "max_return",
        "max_sharpe",
        "min_drawdown",
        "min_volatility",
        "max_calmar",
        "max_smart_sharpe",
        "max_smart_sortino",
        "max_serenity",
        "min_avg_drawdown",
        "min_ulcer",
        "min_drawdown_days",
      ];
      for (const key of expected) {
        expect(OBJECTIVE_LABELS[key]).toBeDefined();
        expect(typeof OBJECTIVE_LABELS[key]).toBe("string");
        expect(OBJECTIVE_LABELS[key].length).toBeGreaterThan(0);
      }
    });

    it("labels are human-readable", () => {
      expect(OBJECTIVE_LABELS.max_return).toBe("Max Return");
      expect(OBJECTIVE_LABELS.max_sharpe).toBe("Max Sharpe");
      expect(OBJECTIVE_LABELS.min_drawdown).toBe("Min Drawdown");
      expect(OBJECTIVE_LABELS.min_volatility).toBe("Min Volatility");
      expect(OBJECTIVE_LABELS.max_calmar).toBe("Max Calmar");
    });
  });

  // -----------------------------------------------------------------------
  // Weight constraints
  // -----------------------------------------------------------------------

  describe("weight constraints", () => {
    it("returns weights summing to 1.0 (within 1e-6)", () => {
      const result = optimizeWeights(
        (w) => -w.reduce((a, b) => a + b, 0), // trivial objective
        3,
        { minWeight: 0, maxWeight: 1 },
        { maxIterations: 200, restarts: 2, seed: 123 },
      );
      expect(Math.abs(sumWeights(result.weights) - 1.0)).toBeLessThan(1e-6);
    });

    it("all returned weights are non-negative", () => {
      const result = optimizeWeights(
        (w) => w[0] * w[0] + w[1] * w[1], // min variance-like
        3,
        { minWeight: 0, maxWeight: 1 },
        { maxIterations: 300, restarts: 2, seed: 42 },
      );
      for (const w of result.weights) {
        expect(w).toBeGreaterThanOrEqual(-1e-9); // softmax guarantees positive
      }
    });

    it("all returned weights respect min/max constraints", () => {
      const result = optimizeWeights(
        (w) => -w[0], // try to maximize first weight
        4,
        { minWeight: 0.1, maxWeight: 0.5 },
        { maxIterations: 500, restarts: 4, seed: 99 },
      );
      for (const w of result.weights) {
        expect(w).toBeGreaterThanOrEqual(0.1 - 0.01); // small tolerance
        expect(w).toBeLessThanOrEqual(0.5 + 0.01);
      }
    });
  });

  // -----------------------------------------------------------------------
  // Convergence
  // -----------------------------------------------------------------------

  describe("convergence", () => {
    it("converged is true when tolerance reached", () => {
      // Simple quadratic — easy to converge
      const result = optimizeWeights(
        (w) => {
          let sum = 0;
          for (const wi of w) sum += (wi - 1 / w.length) ** 2;
          return sum;
        },
        3,
        { minWeight: 0, maxWeight: 1 },
        { maxIterations: 1000, tolerance: 1e-6, restarts: 2, seed: 42 },
      );
      expect(result.converged).toBe(true);
    });

    it("converged is false when maxIterations hit", () => {
      // Very tight tolerance with very few iterations
      const result = optimizeWeights(
        (w) => Math.sin(w[0] * 100) + Math.cos(w[1] * 100), // oscillatory
        3,
        { minWeight: 0, maxWeight: 1 },
        { maxIterations: 2, tolerance: 1e-20, restarts: 1, seed: 7 },
      );
      expect(result.converged).toBe(false);
    });
  });

  // -----------------------------------------------------------------------
  // Optimization quality
  // -----------------------------------------------------------------------

  describe("optimization quality", () => {
    it("optimizing for negative Sharpe on 2-asset case finds non-equal-weight solution", () => {
      // Asset 0: high return, high vol. Asset 1: low return, low vol.
      // Sharpe-optimal should tilt toward asset 1 (better risk-adjusted).
      const returns0 = 0.1; // 10% return
      const returns1 = 0.04; // 4% return
      const vol0 = 0.25; // 25% vol
      const vol1 = 0.05; // 5% vol

      const result = optimizeWeights(
        (w) => {
          const portReturn = w[0] * returns0 + w[1] * returns1;
          const portVol = Math.sqrt((w[0] * vol0) ** 2 + (w[1] * vol1) ** 2); // assumes zero correlation
          return portVol > 0 ? -portReturn / portVol : 0; // negative Sharpe (lower is better)
        },
        2,
        { minWeight: 0, maxWeight: 1 },
        { maxIterations: 500, restarts: 4, seed: 42 },
      );

      expect(Math.abs(sumWeights(result.weights) - 1.0)).toBeLessThan(1e-6);
      // Should NOT be equal weight (0.5, 0.5)
      expect(Math.abs(result.weights[0] - 0.5)).toBeGreaterThan(0.05);
    });

    it("optimizing for negative variance finds minimum-variance portfolio", () => {
      // 2-asset case with known analytical solution.
      // Cov matrix: [[0.04, 0.01], [0.01, 0.09]]
      // Min-var weight for asset 0: (σ22 - σ12) / (σ11 + σ22 - 2σ12)
      const s11 = 0.04,
        s12 = 0.01,
        s22 = 0.09;
      const analyticalW0 = (s22 - s12) / (s11 + s22 - 2 * s12);
      // analyticalW0 = (0.09 - 0.01) / (0.04 + 0.09 - 0.02) = 0.08/0.11 ≈ 0.7273

      const result = optimizeWeights(
        (w) => {
          // Portfolio variance
          return w[0] ** 2 * s11 + 2 * w[0] * w[1] * s12 + w[1] ** 2 * s22;
        },
        2,
        { minWeight: 0, maxWeight: 1 },
        { maxIterations: 500, restarts: 4, seed: 42 },
      );

      expect(Math.abs(sumWeights(result.weights) - 1.0)).toBeLessThan(1e-6);
      expect(result.weights[0]).toBeCloseTo(analyticalW0, 1); // within 0.05
    });

    it("multiple restarts produce consistent results (within 5%)", () => {
      // Run optimizer with different seeds, check consistency
      const objectiveFn = (w: number[]): number => {
        // Simple quadratic bowl
        let val = 0;
        for (let i = 0; i < w.length; i++) {
          val += (w[i] - (i + 1) / ((w.length * (w.length + 1)) / 2)) ** 2;
        }
        return val;
      };

      const results = [];
      for (let seed = 1; seed <= 5; seed++) {
        const r = optimizeWeights(
          objectiveFn,
          3,
          { minWeight: 0, maxWeight: 1 },
          {
            maxIterations: 500,
            restarts: 4,
            seed,
          },
        );
        results.push(r.objectiveValue);
      }

      // All results should be within 5% of each other
      const maxVal = Math.max(...results);
      const minVal = Math.min(...results);
      // For near-zero objectives, use absolute tolerance
      if (maxVal > 0.01) {
        expect((maxVal - minVal) / maxVal).toBeLessThan(0.05);
      } else {
        expect(maxVal - minVal).toBeLessThan(0.001);
      }
    });
  });

  // -----------------------------------------------------------------------
  // Performance
  // -----------------------------------------------------------------------

  describe("performance", () => {
    it("completes in <2s for 5 assets", () => {
      const start = performance.now();
      const result = optimizeWeights(
        (w) => {
          // Non-trivial objective: variance with cross terms
          let val = 0;
          for (let i = 0; i < w.length; i++) {
            for (let j = 0; j < w.length; j++) {
              val += w[i] * w[j] * (i === j ? 0.04 : 0.01);
            }
          }
          return val;
        },
        5,
        { minWeight: 0.05, maxWeight: 0.5 },
        { maxIterations: 500, restarts: 4, seed: 42 },
      );
      const elapsed = performance.now() - start;

      expect(elapsed).toBeLessThan(2000);
      expect(Math.abs(sumWeights(result.weights) - 1.0)).toBeLessThan(1e-6);
    });
  });

  // -----------------------------------------------------------------------
  // Edge cases
  // -----------------------------------------------------------------------

  describe("edge cases", () => {
    it("handles n=1 (single asset)", () => {
      const result = optimizeWeights((w) => -w[0], 1, {
        minWeight: 0,
        maxWeight: 1,
      });
      expect(result.weights).toEqual([1.0]);
      expect(result.converged).toBe(true);
      expect(result.iterations).toBe(0);
    });

    it("deterministic with same seed", () => {
      const cfg = { maxIterations: 300, restarts: 3, seed: 777 } as const;
      const obj = (w: number[]) => w[0] ** 2 + w[1] ** 2 + w[2] ** 2;

      const r1 = optimizeWeights(obj, 3, { minWeight: 0, maxWeight: 1 }, cfg);
      const r2 = optimizeWeights(obj, 3, { minWeight: 0, maxWeight: 1 }, cfg);

      expect(r1.weights).toEqual(r2.weights);
      expect(r1.objectiveValue).toEqual(r2.objectiveValue);
      expect(r1.iterations).toEqual(r2.iterations);
    });
  });
});
