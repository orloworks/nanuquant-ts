import { describe, it, expect } from "vitest";
import {
  computeRebalanceWeights,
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

  it("all allocation methods work", () => {
    const methods: PipelineConfig["allocationMethod"][] = [
      "equal_weight",
      "inverse_volatility",
      "risk_parity",
      "hrp",
      "win_rate_recency",
      "sharpe_tilt",
      "sortino_tilt",
      "calmar_tilt",
      "custom",
    ];
    for (const method of methods) {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        cashVolThreshold: 0.01,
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

  it("tilt methods × tiltMode produce valid weights with backtestReturns", () => {
    const tiltMethods = ["sharpe_tilt", "sortino_tilt", "calmar_tilt"] as const;
    const modes = ["live", "delta", "ratio"] as const;
    const dataWithBacktest: PipelineData = {
      ...data,
      backtestReturns: [
        makeSeries(0.2, n),
        makeSeries(0.6, n),
        makeSeries(1.1, n),
      ],
    };
    for (const method of tiltMethods) {
      for (const mode of modes) {
        const config: PipelineConfig = {
          ...DEFAULT_PIPELINE_CONFIG,
          cashVolThreshold: 0.01,
          allocationMethod: method,
          tiltMode: mode,
          tiltStrength: 0.5,
        };
        const result = computeRebalanceWeights(config, dataWithBacktest);
        expect(sumWeights(result.finalWeights)).toBeCloseTo(1, 6);
        expect(result.usedAbsoluteFallback).toHaveLength(3);
        expect(result.excludedByBacktestSign).toHaveLength(3);
        expect(
          result.finalWeights.every(
            (w) =>
              w >= DEFAULT_PIPELINE_CONFIG.minWeight - 1e-4 &&
              w <= DEFAULT_PIPELINE_CONFIG.maxWeight + 1e-4,
          ),
        ).toBe(true);
      }
    }
  });

  it("tiltStrength = 0 makes tilt methods match HRP baseline", () => {
    const tiltMethods = ["sharpe_tilt", "sortino_tilt", "calmar_tilt"] as const;
    const hrpConfig: PipelineConfig = {
      ...DEFAULT_PIPELINE_CONFIG,
      cashVolThreshold: 0.01,
      allocationMethod: "hrp",
    };
    const hrpResult = computeRebalanceWeights(hrpConfig, data);
    for (const method of tiltMethods) {
      const tiltConfig: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        cashVolThreshold: 0.01,
        allocationMethod: method,
        tiltStrength: 0,
      };
      const tiltResult = computeRebalanceWeights(tiltConfig, data);
      for (let i = 0; i < tiltResult.baseWeights.length; i++) {
        expect(tiltResult.baseWeights[i]).toBeCloseTo(
          hrpResult.baseWeights[i],
          4,
        );
      }
    }
  });
});
describe("rebalancePipeline — cash-like sleeves", () => {
  const n = 120;
  const risky = [makeSeries(0.1, n), makeSeries(0.5, n), makeSeries(1.0, n)];
  // ~0.03% a year: a parked symphony with tiny noise.
  const cash = Array.from(
    { length: n },
    (_, i) => 0.0001 + Math.sin(i * 3.7) * 1e-6,
  );
  const data: PipelineData = {
    returnSeries: [...risky, cash],
    currentWeights: [0.25, 0.25, 0.25, 0.25],
  };

  it.each([
    "hrp",
    "sharpe_tilt",
    "sortino_tilt",
    "calmar_tilt",
    "win_rate_recency",
  ] as const)(
    "%s keeps a cash sleeve at the minimum weight instead of letting the tilt hand it the allocation",
    (method) => {
      const config: PipelineConfig = {
        ...DEFAULT_PIPELINE_CONFIG,
        cashVolThreshold: 0.01,
        allocationMethod: method,
        tiltStrength: 0.5,
      };
      const result = computeRebalanceWeights(config, data);
      expect(result.finalWeights[3]).toBeCloseTo(
        DEFAULT_PIPELINE_CONFIG.minWeight,
        6,
      );
    },
  );

  it("annualizes the cash test at the pipeline's periodsPerYear", () => {
    // ~0.7% a year on weekly data: cash at 52 periods, but ~1.5% (not cash) at 252.
    const weekly = Array.from({ length: n }, (_, i) =>
      i % 2 === 0 ? 0.0007 : -0.0007,
    );
    const d: PipelineData = { ...data, returnSeries: [...risky, weekly] };
    const base = {
      ...DEFAULT_PIPELINE_CONFIG,
      cashVolThreshold: 0.01,
      allocationMethod: "hrp" as const,
    };
    const atWeekly = computeRebalanceWeights(
      { ...base, periodsPerYear: 52 },
      d,
    );
    expect(atWeekly.finalWeights[3]).toBeCloseTo(base.minWeight, 6);
    const atDaily = computeRebalanceWeights(
      { ...base, periodsPerYear: 252 },
      d,
    );
    expect(atDaily.finalWeights[3]).toBeGreaterThan(base.minWeight + 0.01);
  });
});
