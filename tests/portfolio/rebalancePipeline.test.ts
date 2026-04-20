import { describe, it, expect } from "vitest";
import {
  computeRebalanceWeights,
  renormalize,
  DEFAULT_PIPELINE_CONFIG,
  PipelineConfig,
  PipelineData,
} from "../../src/portfolio/rebalancePipeline";

function sumWeights(w: number[]): number {
  return w.reduce((a, b) => a + b, 0);
}

const makeSeries = (seed: number, n: number) =>
  Array.from({ length: n }, (_, i) => Math.sin(i * seed + seed) * 0.015);

describe("rebalancePipeline", () => {
  const n = 100;
  const data: PipelineData = {
    returnSeries: [makeSeries(0.1, n), makeSeries(0.5, n), makeSeries(1.0, n)],
    currentWeights: [0.33, 0.33, 0.34],
  };

  describe("renormalize", () => {
    it("normalizes to sum 1", () => {
      expect(sumWeights(renormalize([2, 3, 5]))).toBeCloseTo(1, 10);
    });

    it("handles all zeros", () => {
      const w = renormalize([0, 0, 0]);
      expect(sumWeights(w)).toBeCloseTo(1, 10);
    });
  });

  describe("computeRebalanceWeights", () => {
    it("final weights sum to 1", () => {
      const result = computeRebalanceWeights(DEFAULT_PIPELINE_CONFIG, data);
      expect(sumWeights(result.finalWeights)).toBeCloseTo(1, 6);
    });

    it("base weights sum to 1", () => {
      const result = computeRebalanceWeights(DEFAULT_PIPELINE_CONFIG, data);
      expect(sumWeights(result.baseWeights)).toBeCloseTo(1, 6);
    });

    it("equal weight method → base weights are 1/n", () => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "equal_weight",
      };
      const result = computeRebalanceWeights(config, data);
      for (const w of result.baseWeights) {
        expect(w).toBeCloseTo(1 / 3, 10);
      }
    });

    it("respects min/max weight constraints", () => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        minWeight: 0.1,
        maxWeight: 0.5,
      };
      const result = computeRebalanceWeights(config, data);
      for (const w of result.finalWeights) {
        expect(w).toBeGreaterThanOrEqual(0.1 - 1e-9);
        expect(w).toBeLessThanOrEqual(0.5 + 1e-9);
      }
    });

    it("drift gate: no change → shouldRebalance = false", () => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "equal_weight",
        driftThreshold: 0.05,
      };
      const firstRun = computeRebalanceWeights(config, data);
      const eqData = {
        ...data,
        currentWeights: firstRun.finalWeights,
      };
      const result = computeRebalanceWeights(config, eqData);
      expect(result.maxDrift).toBeLessThan(0.001);
      expect(result.shouldRebalance).toBe(false);
    });

    it("drift gate: big change → shouldRebalance = true", () => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        driftThreshold: 0.01,
      };
      const skewedData = {
        ...data,
        currentWeights: [0.9, 0.05, 0.05],
      };
      const result = computeRebalanceWeights(config, skewedData);
      expect(result.shouldRebalance).toBe(true);
    });

    it("all allocation methods work", () => {
      const methods: PipelineConfig["allocationMethod"][] = [
        "equal_weight",
        "inverse_volatility",
        "risk_parity",
        "hrp",
        "custom",
      ];
      for (const method of methods) {
        const config: PipelineConfig = {
          ...DEFAULT_PIPELINE_CONFIG,
          allocationMethod: method,
        };
        const d =
          method === "custom"
            ? { ...data, targetWeights: [0.5, 0.3, 0.2] }
            : data;
        const result = computeRebalanceWeights(config, d);
        expect(sumWeights(result.finalWeights)).toBeCloseTo(1, 4);
      }
    });

    it("EWMA half-life produces different weights for risk_parity", () => {
      const base: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "risk_parity",
        covarianceMethod: "ewma",
      };
      const r1 = computeRebalanceWeights({ ...base, ewmaHalfLife: 21 }, data);
      const r2 = computeRebalanceWeights({ ...base, ewmaHalfLife: 126 }, data);
      expect(sumWeights(r1.finalWeights)).toBeCloseTo(1, 6);
      expect(sumWeights(r2.finalWeights)).toBeCloseTo(1, 6);
      // Different half-lives must produce different base weights
      const diff = r1.baseWeights.reduce(
        (s, w, i) => s + Math.abs(w - r2.baseWeights[i]),
        0,
      );
      expect(diff).toBeGreaterThan(0.001);
    });

    it("EWMA half-life produces different weights for hrp", () => {
      const base: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "hrp",
        covarianceMethod: "ewma",
      };
      const r1 = computeRebalanceWeights({ ...base, ewmaHalfLife: 21 }, data);
      const r2 = computeRebalanceWeights({ ...base, ewmaHalfLife: 126 }, data);
      expect(sumWeights(r1.finalWeights)).toBeCloseTo(1, 6);
      expect(sumWeights(r2.finalWeights)).toBeCloseTo(1, 6);
      // Different half-lives must produce different base weights
      const diff = r1.baseWeights.reduce(
        (s, w, i) => s + Math.abs(w - r2.baseWeights[i]),
        0,
      );
      expect(diff).toBeGreaterThan(0.001);
    });

    it("EWMA has no effect on equal_weight", () => {
      const base: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "equal_weight",
        covarianceMethod: "ewma",
        ewmaHalfLife: 21,
      };
      const r1 = computeRebalanceWeights(base, data);
      const r2 = computeRebalanceWeights({ ...base, ewmaHalfLife: 126 }, data);
      for (let i = 0; i < r1.finalWeights.length; i++) {
        expect(r1.finalWeights[i]).toBeCloseTo(r2.finalWeights[i], 10);
      }
    });

    it("EWMA has no effect on inverse_volatility", () => {
      const base: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "inverse_volatility",
        covarianceMethod: "ewma",
        ewmaHalfLife: 21,
      };
      const r1 = computeRebalanceWeights(base, data);
      const r2 = computeRebalanceWeights({ ...base, ewmaHalfLife: 126 }, data);
      for (let i = 0; i < r1.finalWeights.length; i++) {
        expect(r1.finalWeights[i]).toBeCloseTo(r2.finalWeights[i], 10);
      }
    });

    it("pipeline result has no trust or correlation fields", () => {
      const result = computeRebalanceWeights(DEFAULT_PIPELINE_CONFIG, data);
      expect(result).not.toHaveProperty("trustMultipliers");
      expect(result).not.toHaveProperty("corrMultipliers");
      expect(result).not.toHaveProperty("trustHaircuts");
      expect(result).not.toHaveProperty("correlationResult");
    });

    it("N=1 strategy returns weight [1.0]", () => {
      const singleData: PipelineData = {
        returnSeries: [makeSeries(0.1, n)],
        currentWeights: [1.0],
      };
      for (const method of [
        "equal_weight",
        "inverse_volatility",
        "risk_parity",
        "hrp",
      ] as const) {
        const config: PipelineConfig = {
          ...DEFAULT_PIPELINE_CONFIG,
          allocationMethod: method,
        };
        const result = computeRebalanceWeights(config, singleData);
        expect(result.finalWeights).toHaveLength(1);
        expect(result.finalWeights[0]).toBeCloseTo(1.0, 6);
      }
    });

    it("identical strategies produce valid weights (degenerate covariance)", () => {
      const series = makeSeries(0.3, n);
      const degenerateData: PipelineData = {
        returnSeries: [series, [...series], [...series]],
        currentWeights: [0.33, 0.33, 0.34],
      };
      // Should not throw or produce NaN
      const result = computeRebalanceWeights(
        DEFAULT_PIPELINE_CONFIG,
        degenerateData,
      );
      expect(sumWeights(result.finalWeights)).toBeCloseTo(1, 6);
      for (const w of result.finalWeights) {
        expect(Number.isFinite(w)).toBe(true);
      }
    });

    it("impossible constraint (maxWeight < 1/N) warns and produces best-effort", () => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "equal_weight",
        minWeight: 0.05,
        maxWeight: 0.3, // 3 strategies × 0.30 = 0.90 < 1.0 → impossible
      };
      const result = computeRebalanceWeights(config, data);
      // Should still sum to 1 (best effort)
      expect(sumWeights(result.finalWeights)).toBeCloseTo(1, 6);
      // Should emit a warning about infeasible constraints
      expect(result.warnings.length).toBeGreaterThan(0);
      expect(
        result.warnings.some(
          (w) => w.includes("constraint") || w.includes("satisfiable"),
        ),
      ).toBe(true);
    });

    it("custom method → base weights match targetWeights (renormalized)", () => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "custom",
      };
      const customData: PipelineData = {
        ...data,
        targetWeights: [0.5, 0.3, 0.2],
      };
      const result = computeRebalanceWeights(config, customData);
      expect(result.baseWeights[0]).toBeCloseTo(0.5, 6);
      expect(result.baseWeights[1]).toBeCloseTo(0.3, 6);
      expect(result.baseWeights[2]).toBeCloseTo(0.2, 6);
      expect(sumWeights(result.finalWeights)).toBeCloseTo(1, 6);
    });

    it("custom method → respects min/max constraints", () => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "custom",
        minWeight: 0.1,
        maxWeight: 0.5,
      };
      const customData: PipelineData = {
        ...data,
        targetWeights: [0.8, 0.1, 0.1],
      };
      const result = computeRebalanceWeights(config, customData);
      for (const w of result.finalWeights) {
        expect(w).toBeGreaterThanOrEqual(0.1 - 1e-6);
        expect(w).toBeLessThanOrEqual(0.5 + 1e-6);
      }
      expect(sumWeights(result.finalWeights)).toBeCloseTo(1, 6);
    });

    it("custom method → drift gate triggers when constrained weights differ from current", () => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "custom",
        driftThreshold: 0.05,
      };
      const customData: PipelineData = {
        ...data,
        currentWeights: [0.9, 0.05, 0.05],
        targetWeights: [0.4, 0.3, 0.3],
      };
      const result = computeRebalanceWeights(config, customData);
      expect(result.shouldRebalance).toBe(true);
    });

    it("custom method → throws when targetWeights missing", () => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "custom",
      };
      expect(() => computeRebalanceWeights(config, data)).toThrow(
        /Custom allocation requires targetWeights/,
      );
    });

    it("custom method → throws when targetWeights length mismatches", () => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "custom",
      };
      const badData = { ...data, targetWeights: [0.5, 0.5] }; // 2 weights for 3 strategies
      expect(() => computeRebalanceWeights(config, badData)).toThrow(
        /Custom allocation requires targetWeights of length 3/,
      );
    });

    it("custom method → renormalizes non-summing-to-1 targetWeights", () => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        allocationMethod: "custom",
      };
      const customData: PipelineData = {
        ...data,
        targetWeights: [50, 30, 20], // sum = 100, not 1
      };
      const result = computeRebalanceWeights(config, customData);
      expect(result.baseWeights[0]).toBeCloseTo(0.5, 6);
      expect(result.baseWeights[1]).toBeCloseTo(0.3, 6);
      expect(result.baseWeights[2]).toBeCloseTo(0.2, 6);
    });
  });
});
