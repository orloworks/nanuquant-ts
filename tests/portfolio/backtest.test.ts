import { describe, it, expect } from "vitest";
import {
  runRebalanceBacktest,
  RebalanceBacktestConfig,
} from "../../src/portfolio/backtest";
import { DEFAULT_PIPELINE_CONFIG } from "../../src/portfolio/rebalancePipeline";

const makeSeries = (seed: number, n: number) =>
  Array.from({ length: n }, (_, i) => Math.sin(i * seed + seed) * 0.01);

describe("walk-forward backtest", () => {
  const T = 300;
  const strategyReturns = [
    makeSeries(0.1, T),
    makeSeries(0.5, T),
    makeSeries(1.0, T),
  ];
  const backtestReturns = [
    makeSeries(0.1, T),
    makeSeries(0.5, T),
    makeSeries(1.0, T),
  ];

  const baseConfig: RebalanceBacktestConfig = {
    ...DEFAULT_PIPELINE_CONFIG,
    lookbackDays: 60,
    rebalanceFrequency: "quarterly",
    transactionCostBps: 5,
    initialCapital: 100000,
  };

  it("returns valid portfolio curve", () => {
    const result = runRebalanceBacktest(
      baseConfig,
      strategyReturns,
      backtestReturns,
    );
    // Warm-up period (lookbackDays) is excluded from metrics
    const measured = T - baseConfig.lookbackDays;
    expect(result.portfolioCurve.length).toBe(measured + 1); // +1 for initial point
    expect(result.portfolioReturns.length).toBe(measured);
  });

  it("computes finite summary metrics", () => {
    const result = runRebalanceBacktest(
      baseConfig,
      strategyReturns,
      backtestReturns,
    );
    expect(Number.isFinite(result.sharpe)).toBe(true);
    expect(Number.isFinite(result.calmar)).toBe(true);
    expect(Number.isFinite(result.maxDrawdown)).toBe(true);
    expect(Number.isFinite(result.totalReturn)).toBe(true);
    expect(Number.isFinite(result.volatility)).toBe(true);
  });

  it("zero transaction cost → no cost deducted", () => {
    const noCostConfig = { ...baseConfig, transactionCostBps: 0 };
    const result = runRebalanceBacktest(
      noCostConfig,
      strategyReturns,
      backtestReturns,
    );
    expect(result.totalCost).toBe(0);
  });

  it("higher transaction cost → higher total cost", () => {
    const lowCost = runRebalanceBacktest(
      { ...baseConfig, transactionCostBps: 1 },
      strategyReturns,
      backtestReturns,
    );
    const highCost = runRebalanceBacktest(
      { ...baseConfig, transactionCostBps: 50 },
      strategyReturns,
      backtestReturns,
    );
    expect(highCost.totalCost).toBeGreaterThanOrEqual(lowCost.totalCost);
  });

  it("single strategy → trivially correct", () => {
    const single = [makeSeries(0.1, T)];
    const singleBt = [makeSeries(0.1, T)];
    const result = runRebalanceBacktest(baseConfig, single, singleBt);
    const measured = T - baseConfig.lookbackDays;
    expect(result.portfolioReturns.length).toBe(measured);
    // Post-warm-up returns should match the single strategy
    for (let i = 0; i < measured; i++) {
      expect(result.portfolioReturns[i]).toBeCloseTo(
        single[0][i + baseConfig.lookbackDays],
        8,
      );
    }
  });

  it("records rebalance events when drift exceeds threshold", () => {
    // Use low drift threshold to ensure rebalancing actually triggers
    const config: RebalanceBacktestConfig = {
      ...baseConfig,
      rebalanceFrequency: "monthly",
      driftThreshold: 0.001,
    };
    const result = runRebalanceBacktest(
      config,
      strategyReturns,
      backtestReturns,
    );
    expect(result.rebalanceCount).toBeGreaterThanOrEqual(1);
    expect(result.rebalanceEvents.length).toBe(result.rebalanceCount);
    for (const evt of result.rebalanceEvents) {
      expect(Number.isFinite(evt.turnover)).toBe(true);
      expect(Number.isFinite(evt.cost)).toBe(true);
    }
  });

  it("weight history starts with initial weights", () => {
    const result = runRebalanceBacktest(
      baseConfig,
      strategyReturns,
      backtestReturns,
    );
    expect(result.weightHistory.length).toBeGreaterThanOrEqual(1);
    const initialWeights = result.weightHistory[0].weights;
    expect(initialWeights.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
  });

  it("pipeline detail has 3 steps when rebalancing occurs", () => {
    // Use monthly frequency + low drift threshold to ensure rebalancing happens
    const config: RebalanceBacktestConfig = {
      ...baseConfig,
      rebalanceFrequency: "monthly",
      driftThreshold: 0.001,
    };
    const result = runRebalanceBacktest(
      config,
      strategyReturns,
      backtestReturns,
    );
    expect(result.lastPipelineDetail).not.toBeNull();
    expect(result.lastPipelineDetail!.steps.length).toBe(3);
    expect(result.lastPipelineDetail!.steps[0].step).toContain("Allocate");
    expect(result.lastPipelineDetail!.steps[1].step).toContain("Constrain");
    expect(result.lastPipelineDetail!.steps[2].step).toContain("Drift");
  });

  it("warnings array is present in result", () => {
    const result = runRebalanceBacktest(
      baseConfig,
      strategyReturns,
      backtestReturns,
    );
    expect(Array.isArray(result.warnings)).toBe(true);
  });

  it("custom allocation uses targetWeights as initial and rebalance target", () => {
    const customConfig: RebalanceBacktestConfig = {
      ...baseConfig,
      allocationMethod: "custom",
      targetWeights: [0.6, 0.3, 0.1],
      rebalanceFrequency: "monthly",
    };
    const result = runRebalanceBacktest(
      customConfig,
      strategyReturns,
      backtestReturns,
    );
    // Initial weights should match targetWeights
    expect(result.weightHistory[0].weights[0]).toBeCloseTo(0.6, 6);
    expect(result.weightHistory[0].weights[1]).toBeCloseTo(0.3, 6);
    expect(result.weightHistory[0].weights[2]).toBeCloseTo(0.1, 6);
    // Should produce valid results
    expect(Number.isFinite(result.sharpe)).toBe(true);
    const measured = T - customConfig.lookbackDays;
    expect(result.portfolioCurve.length).toBe(measured + 1);
  });

  it("custom allocation without targetWeights throws", () => {
    const customConfig: RebalanceBacktestConfig = {
      ...baseConfig,
      allocationMethod: "custom",
      // no targetWeights
    };
    expect(() =>
      runRebalanceBacktest(customConfig, strategyReturns, backtestReturns),
    ).toThrow(/Custom allocation requires targetWeights/);
  });
});
