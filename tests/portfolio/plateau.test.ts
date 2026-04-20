import { describe, it, expect } from "vitest";
import {
  generateGrid,
  runPlateauSweep,
  PlateauSweepConfig,
} from "../../src/portfolio/plateau";

describe("plateau detection", () => {
  const makeSeries = (seed: number, n: number) =>
    Array.from({ length: n }, (_, i) => Math.sin(i * seed + seed) * 0.01);

  describe("generateGrid", () => {
    it("produces correct grid size for non-cov methods", () => {
      const sweep: PlateauSweepConfig = {
        methods: ["equal_weight", "inverse_volatility"],
        lookbacks: [63, 126],
        frequencies: ["monthly", "quarterly"],
        maxWeights: [0.5],
        driftThresholds: [0.05],
        ewmaHalfLifes: [21, 42, 63, 126],
      };
      const grid = generateGrid(sweep);
      // equal_weight: lookback-independent → 1 lookback × 2 freqs × 1 maxW × 1 drift × 1 halfLife = 2
      // inverse_vol: 2 lookbacks × 2 freqs × 1 maxW × 1 drift × 1 halfLife = 4
      // Total = 6
      expect(grid.length).toBe(6);
    });

    it("expands EWMA half-lifes only for cov-aware methods", () => {
      const sweep: PlateauSweepConfig = {
        methods: ["equal_weight", "risk_parity"],
        lookbacks: [63],
        frequencies: ["monthly"],
        maxWeights: [0.5],
        driftThresholds: [0.05],
        ewmaHalfLifes: [21, 42, 63, 126],
      };
      const grid = generateGrid(sweep);
      // equal_weight: 1 halfLife = 1
      // risk_parity: 4 halfLifes = 4
      // Total = 5
      expect(grid.length).toBe(5);
    });

    it("produces correct 288-config default grid", () => {
      const sweep: PlateauSweepConfig = {
        methods: ["equal_weight", "inverse_volatility", "risk_parity", "hrp"],
        lookbacks: [63, 126, 252],
        frequencies: ["monthly", "quarterly"],
        maxWeights: [0.4, 0.5, 0.6],
        driftThresholds: [0.03, 0.05, 0.08],
        ewmaHalfLifes: [21, 42, 63, 126],
      };
      const grid = generateGrid(sweep);
      // equal_weight: lookback-independent → 1 lookback × 2 freqs × 3 maxW × 3 drift × 1 halfLife = 18
      // inverse_vol: 3 lookbacks × 2 freqs × 3 maxW × 3 drift × 1 halfLife = 54
      // risk_parity: 3 lookbacks × 2 freqs × 3 maxW × 3 drift × 4 halfLifes = 216
      // hrp: same as risk_parity = 216
      // Total = 18 + 54 + 216 + 216 = 504
      expect(grid.length).toBe(504);
    });

    it("respects maxGridPoints cap", () => {
      const sweep: PlateauSweepConfig = {
        methods: ["equal_weight", "inverse_volatility", "risk_parity", "hrp"],
        lookbacks: [63, 126, 252],
        frequencies: ["monthly", "quarterly"],
        maxWeights: [0.4, 0.5, 0.6],
        driftThresholds: [0.03, 0.05, 0.08],
        ewmaHalfLifes: [21, 42, 63, 126],
        maxGridPoints: 10,
      };
      const grid = generateGrid(sweep);
      expect(grid.length).toBeLessThanOrEqual(10);
    });
  });

  describe("runPlateauSweep", () => {
    const T = 200;
    const strategyReturns = [makeSeries(0.1, T), makeSeries(0.5, T)];
    const backtestReturns = [makeSeries(0.1, T), makeSeries(0.5, T)];

    const smallSweep: PlateauSweepConfig = {
      methods: ["equal_weight", "inverse_volatility"],
      lookbacks: [60],
      frequencies: ["quarterly"],
      maxWeights: [0.6],
      driftThresholds: [0.05],
      ewmaHalfLifes: [63],
    };

    it("returns grid with correct size", () => {
      const result = runPlateauSweep(
        smallSweep,
        strategyReturns,
        backtestReturns,
      );
      expect(result.grid.length).toBe(2); // 2 methods
    });

    it("robustness score is in [0, 1]", () => {
      const result = runPlateauSweep(
        smallSweep,
        strategyReturns,
        backtestReturns,
      );
      expect(result.robustnessScore).toBeGreaterThanOrEqual(0);
      expect(result.robustnessScore).toBeLessThanOrEqual(1);
    });

    it("plateau width is in [0, 1]", () => {
      const result = runPlateauSweep(
        smallSweep,
        strategyReturns,
        backtestReturns,
      );
      expect(result.plateauWidth).toBeGreaterThanOrEqual(0);
      expect(result.plateauWidth).toBeLessThanOrEqual(1);
    });

    it("has sensitivity by dimension", () => {
      const result = runPlateauSweep(
        smallSweep,
        strategyReturns,
        backtestReturns,
      );
      expect(result.sensitivityByDimension).toBeDefined();
      expect(typeof result.sensitivityByDimension.method).toBe("number");
    });

    it("bestPoint has highest sharpe", () => {
      const result = runPlateauSweep(
        smallSweep,
        strategyReturns,
        backtestReturns,
      );
      const maxSharpe = Math.max(...result.grid.map((g) => g.sharpe));
      expect(result.bestPoint.sharpe).toBe(maxSharpe);
    });

    it("grid params include new dimensions", () => {
      const result = runPlateauSweep(
        smallSweep,
        strategyReturns,
        backtestReturns,
      );
      const p = result.grid[0].params;
      expect(p).toHaveProperty("maxWeight");
      expect(p).toHaveProperty("driftThreshold");
      expect(p).toHaveProperty("ewmaHalfLife");
      expect(p).not.toHaveProperty("trust");
      expect(p).not.toHaveProperty("correlation");
      expect(p).not.toHaveProperty("kelly");
    });
  });
});
