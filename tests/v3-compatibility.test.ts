import { describe, expect, it } from "vitest";
import {
  cashAwareHrp,
  currentDrawdown,
  currentDrawdownFromReturns,
  DEFAULT_PIPELINE_CONFIG,
  generateGrid,
  hrp,
  logReturns,
  simpleReturns,
  maxDrawdownDuration,
  monthlyReturns,
  monthlyReturnsMatrix,
  periodReturns,
  rollingCalmar,
  rollingMaxDrawdown,
  rollingWinRate,
  runPlateauSweep,
  runRebalanceBacktest,
  runWalkForward,
  tiltAllocate,
  twr,
  twrWithDiagnostics,
  type PlateauSweepConfig,
  type RebalanceBacktestConfig,
} from "../src";

const returns = [1, 2].map((k) =>
  Array.from({ length: 180 }, (_, i) => 0.001 + 0.01 * k * Math.sin(i * k)),
);
const config: RebalanceBacktestConfig = {
  ...DEFAULT_PIPELINE_CONFIG,
  lookbackDays: 63,
  rebalanceFrequency: "monthly",
  transactionCostBps: 5,
  initialCapital: 100000,
  driftThreshold: 0,
};
const sweep: PlateauSweepConfig = {
  methods: ["hrp"],
  lookbacks: [63],
  frequencies: ["monthly"],
  maxWeights: [0.9],
  driftThresholds: [0],
  ewmaHalfLifes: [21, 63],
};

describe("public API compatibility", () => {
  it("keeps legacy HRP, grid order and two-argument backtests", () => {
    const x = [-0.01, 0.01, -0.01, 0.01];
    const pair = [x, x.map((r) => r * 2)];
    expect(hrp(pair)[0]).toBeCloseTo(2 / 3, 12);
    expect(cashAwareHrp(pair)[0]).toBeCloseTo(0.8, 12);
    expect(hrp(pair, undefined, 252)).toEqual(cashAwareHrp(pair));
    expect(generateGrid(sweep).map((c) => c.ewmaHalfLife)).toEqual([21, 63]);
    expect(runPlateauSweep(sweep, returns).grid).toHaveLength(2);
    expect(runRebalanceBacktest(config, returns)).toStrictEqual(
      runRebalanceBacktest(config, returns, []),
    );
  });

  it("keeps the price indicator and exposes the latest drawdown of returns separately", () => {
    expect(currentDrawdown([100, 80])).toEqual([0, 0.2]);
    expect(currentDrawdownFromReturns([-0.2, NaN])).toBeCloseTo(-0.2);
    expect(rollingMaxDrawdown([-1.2, -1.2], { rollingPeriod: 2 })[1]).toBe(-1);
    expect(rollingCalmar([-1.2, -1.2], { rollingPeriod: 2 })[1]).toBe(-1);
  });

  it("retains flat days and drops missing log returns by default", () => {
    expect(rollingWinRate([0, 0.01], { rollingPeriod: 2 })[1]).toBe(0.5);
    expect(logReturns([0, NaN])).toEqual([0]);
    const entries = [{ value: 100 }, { value: 0 }];
    expect(twr(entries)).toBe(-1);
    expect(twrWithDiagnostics(entries).diagnostics.quality).toBe(
      "insufficient",
    );
  });

  it("uses UTC by default and supports local calendar boundaries", () => {
    const dates = [
      new Date("2025-01-01T00:00:00Z"),
      new Date("2025-01-02T12:00:00Z"),
    ];
    expect([...monthlyReturns([0.1, 0.2], dates).keys()]).toEqual(["2025-1"]);
    const local = { utc: false };
    const first = dates[0];
    const key = `${first.getFullYear()}-${first.getMonth() + 1}`;
    expect([...monthlyReturns([0.1, 0.2], dates, local).keys()][0]).toBe(key);
    expect(monthlyReturnsMatrix([0.1, 0.2], dates, local).data.has(key)).toBe(
      true,
    );
    expect(
      periodReturns([0.1, 0.2], dates, { ...local, referenceDate: first }).MTD,
    ).toBeCloseTo(0.1);
  });

  it("scores only aligned windows for relative tilts and passes baselines through sweeps", () => {
    const tilt = {
      ...config,
      allocationMethod: "sharpe_tilt",
      tiltMode: "delta",
    } as const;
    const baseline = returns.map((row) => row.map((r) => r + 0.003));
    expect(() => runRebalanceBacktest(tilt, returns)).toThrow(/aligned/);
    expect(() =>
      runRebalanceBacktest(tilt, returns, [baseline[0], []]),
    ).toThrow(/aligned/);
    const result = runRebalanceBacktest(tilt, returns, baseline);
    expect(result.usedAbsoluteFallback).toEqual([false, false]);
    expect(result.weightHistory).not.toEqual(
      runRebalanceBacktest(tilt, returns, returns).weightHistory,
    );
    const future = baseline.map((row) => row.map((r, i) => (i < 100 ? r : -r)));
    expect(
      runRebalanceBacktest(tilt, returns, future).weightHistory[1],
    ).toEqual(result.weightHistory[1]);
    const relative: PlateauSweepConfig = {
      ...sweep,
      methods: ["sharpe_tilt"],
      tiltMode: "delta",
      gridMode: "sample",
    };
    expect(runPlateauSweep(relative, returns).failures).toHaveLength(1);
    expect(runPlateauSweep(relative, returns, baseline).grid).toHaveLength(1);
  });

  it("keeps excluded cash out of a tilt when every live score is negative", () => {
    expect(
      tiltAllocate([-1, -2, 0], {
        baseline: [0.5, 0.5, 0],
        tiltStrength: 1,
        perStrategyExcluded: [false, false, true],
      }).weights,
    ).toEqual([0.5, 0.5, 0]);
  });

  it("rejects non-finite steps before constructing walk-forward windows", () => {
    expect(() =>
      runWalkForward(returns, () => [0.5, 0.5], {
        trainDays: 100,
        testDays: 20,
        stepDays: NaN,
      }),
    ).toThrow(/integer/);
  });
});

it("preserves unary callbacks and the allocation types of v3 callers", () => {
  const rows = [[0.01, -0.02]];
  expect(rows.map(logReturns)).toEqual([logReturns(rows[0])]);
  expect(rows.map(simpleReturns)).toEqual([simpleReturns(rows[0])]);
  expect(rows.map(maxDrawdownDuration)).toEqual([-1]);
  const legacyMethod: "equal_weight" | "inverse_volatility" | "risk_parity" | "hrp" | "custom" =
    DEFAULT_PIPELINE_CONFIG.allocationMethod;
  expect(legacyMethod).toBe("inverse_volatility");
  const methods: "hrp"[] = generateGrid({ ...sweep, methods: ["hrp"] }).map(c => c.allocationMethod);
  expect(methods).toEqual(["hrp", "hrp"]);
});
