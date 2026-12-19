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
    it("never exceeds maxGridPoints when small methods are raised to one point", () => {
      const sweep: PlateauSweepConfig = {
        gridMode: "sample",
        methods: ["hrp", "equal_weight", "custom"],
        lookbacks: [63, 126, 252, 504],
        frequencies: ["monthly", "quarterly"],
        maxWeights: [0.4, 0.5, 0.6],
        driftThresholds: [0.03, 0.05, 0.08],
        ewmaHalfLifes: [21],
        transactionCosts: [5, 10, 20],
        maxGridPoints: 3,
      };
      const grid = generateGrid(sweep);
      expect(grid).toHaveLength(3);
      expect(new Set(grid.map((c) => c.allocationMethod)).size).toBe(3);
    });

    it("expands EWMA half-lifes for the tilts, whose HRP baseline uses the covariance", () => {
      const sweep: PlateauSweepConfig = {
        gridMode: "sample",
        methods: [
          "win_rate_recency",
          "sharpe_tilt",
          "sortino_tilt",
          "calmar_tilt",
        ],
        lookbacks: [63],
        frequencies: ["monthly"],
        maxWeights: [0.5],
        driftThresholds: [0.05],
        ewmaHalfLifes: [21, 42, 63, 126],
        covarianceMethod: "ewma",
      };
      expect(generateGrid(sweep).length).toBe(16);
    });

    it("does not sweep half-lifes when the covariance is not EWMA (they would not change the weights)", () => {
      const sweep: PlateauSweepConfig = {
        gridMode: "sample",
        methods: ["risk_parity", "hrp"],
        lookbacks: [63],
        frequencies: ["monthly"],
        maxWeights: [0.5],
        driftThresholds: [0.05],
        ewmaHalfLifes: [21, 42, 63, 126],
      };
      expect(generateGrid(sweep).length).toBe(2);
      expect(
        generateGrid({ ...sweep, covarianceMethod: "sample" }).length,
      ).toBe(2);
    });

    it("samples a huge grid without building it", () => {
      // 2M lookbacks × 2 × 3 × 3 = 36M combinations: enumerating them first would
      // exhaust a Worker's memory before the cap applied.
      const lookbacks = Array.from({ length: 2_000_000 }, (_, i) => 30 + i);
      const sweep: PlateauSweepConfig = {
        gridMode: "sample",
        methods: ["inverse_volatility"],
        lookbacks,
        frequencies: ["monthly", "quarterly"],
        maxWeights: [0.4, 0.5, 0.6],
        driftThresholds: [0.03, 0.05, 0.08],
        ewmaHalfLifes: [63],
        maxGridPoints: 50,
      };
      const grid = generateGrid(sweep);
      expect(grid).toHaveLength(50);
      const keys = grid.map(
        (c) =>
          `${c.lookbackDays}|${c.rebalanceFrequency}|${c.maxWeight}|${c.driftThreshold}`,
      );
      expect(new Set(keys).size).toBe(50);
    });

    it("visits every value of an inner dimension when sampling a capped grid", () => {
      // 40 points capped at 20: a stride of 2 over the innermost dimension
      // (4 half-lives) would only ever pick half-lives 21 and 63.
      const sweep: PlateauSweepConfig = {
        gridMode: "sample",
        methods: ["risk_parity"],
        lookbacks: [63],
        frequencies: ["monthly"],
        maxWeights: [0.3, 0.4, 0.5, 0.6, 0.7],
        driftThresholds: [0.03, 0.05],
        ewmaHalfLifes: [21, 42, 63, 126],
        covarianceMethod: "ewma",
        maxGridPoints: 20,
      };
      const grid = generateGrid(sweep);
      expect(grid).toHaveLength(20);
      expect(new Set(grid.map((c) => c.ewmaHalfLife)).size).toBe(4);
      // Reproducible
      expect(generateGrid(sweep)).toEqual(grid);
    });

    it("samples a capped grid across every method instead of cutting it off", () => {
      const sweep: PlateauSweepConfig = {
        gridMode: "sample",
        methods: ["equal_weight", "inverse_volatility", "risk_parity", "hrp"],
        lookbacks: [63, 126, 252],
        frequencies: ["monthly", "quarterly"],
        maxWeights: [0.4, 0.5, 0.6],
        driftThresholds: [0.03, 0.05, 0.08],
        ewmaHalfLifes: [21, 42, 63, 126],
        maxGridPoints: 100,
      };
      const methods = new Set(
        generateGrid(sweep).map((c) => c.allocationMethod),
      );
      expect([...methods].sort()).toEqual(
        ["equal_weight", "hrp", "inverse_volatility", "risk_parity"].sort(),
      );
    });

    it("keeps a small method in a capped grid dominated by a large one", () => {
      // equal_weight has 1 point and hrp 3,000; a uniform sample of 100 would miss
      // equal_weight about 97% of the time.
      const sweep: PlateauSweepConfig = {
        gridMode: "sample",
        methods: ["equal_weight", "hrp"],
        lookbacks: Array.from({ length: 300 }, (_, i) => 30 + i),
        frequencies: ["monthly"],
        maxWeights: [0.5],
        driftThresholds: [0.05],
        ewmaHalfLifes: Array.from({ length: 10 }, (_, i) => 10 + i * 10),
        covarianceMethod: "ewma",
        maxGridPoints: 100,
      };
      const grid = generateGrid(sweep);
      expect(grid).toHaveLength(100);
      const counts = new Map<string, number>();
      for (const c of grid) {
        counts.set(
          c.allocationMethod,
          (counts.get(c.allocationMethod) ?? 0) + 1,
        );
      }
      expect(counts.get("equal_weight")).toBe(1);
      expect(counts.get("hrp")).toBe(99);
    });
  });

  describe("runPlateauSweep", () => {
    const T = 200;
    const strategyReturns = [makeSeries(0.1, T), makeSeries(0.5, T)];
    const backtestReturns = [makeSeries(0.1, T), makeSeries(0.5, T)];

    const smallSweep: PlateauSweepConfig = {
      gridMode: "sample",
      methods: ["equal_weight", "inverse_volatility"],
      lookbacks: [60],
      frequencies: ["quarterly"],
      maxWeights: [0.6],
      driftThresholds: [0.05],
      ewmaHalfLifes: [63],
    };

    it("reports grid coverage", () => {
      const result = runPlateauSweep(
        smallSweep,
        strategyReturns,
        backtestReturns,
      );
      expect(result.totalGridPoints).toBe(2);
      expect(result.sampled).toBe(false);
      expect(result.failures).toEqual([]);
    });

    it("records failed combinations with the reason instead of dropping them", () => {
      // No strategies: every backtest throws.
      const result = runPlateauSweep(smallSweep, [], []);
      expect(result.grid).toEqual([]);
      expect(result.failures).toHaveLength(2);
      for (const f of result.failures) {
        expect(f.error.length).toBeGreaterThan(0);
        expect(f.params).toHaveProperty("method");
      }
    });

    it("maxDrawdownLimit decides which points can be best", () => {
      const strict = runPlateauSweep(
        { ...smallSweep, maxDrawdownLimit: 0 },
        strategyReturns,
        backtestReturns,
      );
      // No point has a drawdown above 0, so the whole grid is searched.
      const maxSharpe = Math.max(...strict.grid.map((g) => g.sharpe));
      expect(strict.bestPoint.sharpe).toBe(maxSharpe);
    });
  });
});
