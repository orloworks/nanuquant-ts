/**
 * Tests targeting specific coverage gaps across nanuquant modules.
 * Covers: normal.ts, exceptions.ts, config.ts, validation.ts,
 * distribution.ts, timeseries.ts, utils.ts, performance.ts, portfolio/index.ts
 */

import { describe, it, expect, afterEach } from "vitest";

// ── stats/normal.ts ──
import {
  normCdf,
  normPdf,
  normPpf,
  normPpfAccurate,
} from "../src/stats/normal";

describe("stats/normal", () => {
  describe("normCdf", () => {
    it("CDF at 0 is 0.5", () => {
      expect(normCdf(0)).toBeCloseTo(0.5, 7);
    });

    it("CDF at large positive is ~1", () => {
      expect(normCdf(5)).toBeCloseTo(1, 6);
    });

    it("CDF at large negative is ~0", () => {
      expect(normCdf(-5)).toBeCloseTo(0, 6);
    });

    it("CDF(1.96) ≈ 0.975", () => {
      expect(normCdf(1.96)).toBeCloseTo(0.975, 3);
    });

    it("CDF(-x) + CDF(x) = 1 (symmetry)", () => {
      expect(normCdf(-1.5) + normCdf(1.5)).toBeCloseTo(1, 7);
    });
  });

  describe("normPdf", () => {
    it("PDF at 0 is 1/sqrt(2π)", () => {
      expect(normPdf(0)).toBeCloseTo(1 / Math.sqrt(2 * Math.PI), 10);
    });

    it("PDF is symmetric", () => {
      expect(normPdf(-2)).toBeCloseTo(normPdf(2), 10);
    });

    it("PDF decays for large values", () => {
      expect(normPdf(5)).toBeLessThan(normPdf(0));
    });
  });

  describe("normPpf", () => {
    it("PPF(0.5) = mean", () => {
      expect(normPpf(0.5)).toBe(0);
      expect(normPpf(0.5, 10, 2)).toBe(10);
    });

    it("PPF(0) = -Infinity", () => {
      expect(normPpf(0)).toBe(-Infinity);
    });

    it("PPF(1) = Infinity", () => {
      expect(normPpf(1)).toBe(Infinity);
    });

    it("PPF(0.975) ≈ 1.96", () => {
      expect(normPpf(0.975)).toBeCloseTo(1.96, 1);
    });

    it("PPF with custom mean and std", () => {
      const result = normPpf(0.5, 100, 15);
      expect(result).toBe(100);
    });

    it("PPF in lower tail (p < 0.5)", () => {
      const result = normPpf(0.025);
      expect(result).toBeCloseTo(-1.96, 1);
    });
  });

  describe("normPpfAccurate", () => {
    it("PPF(0.5) = mean", () => {
      expect(normPpfAccurate(0.5)).toBe(0);
      expect(normPpfAccurate(0.5, 5, 2)).toBe(5);
    });

    it("PPF(0) = -Infinity", () => {
      expect(normPpfAccurate(0)).toBe(-Infinity);
    });

    it("PPF(1) = Infinity", () => {
      expect(normPpfAccurate(1)).toBe(Infinity);
    });

    it("central region: PPF(0.975) ≈ 1.96", () => {
      expect(normPpfAccurate(0.975)).toBeCloseTo(1.96, 3);
    });

    it("lower tail region (p < 0.02425)", () => {
      const result = normPpfAccurate(0.01);
      expect(result).toBeCloseTo(-2.326, 2);
    });

    it("upper tail region (p > 0.97575)", () => {
      const result = normPpfAccurate(0.99);
      expect(result).toBeCloseTo(2.326, 2);
    });

    it("with custom mean and std", () => {
      const result = normPpfAccurate(0.01, 100, 15);
      expect(result).toBeLessThan(100);
      expect(Number.isFinite(result)).toBe(true);
    });

    it("is more accurate than normPpf", () => {
      // At p=0.975, true z ≈ 1.95996
      const accurate = normPpfAccurate(0.975);
      const basic = normPpf(0.975);
      const trueValue = 1.959964;
      expect(Math.abs(accurate - trueValue)).toBeLessThan(
        Math.abs(basic - trueValue),
      );
    });
  });
});

// ── exceptions.ts ──
import {
  MetricsError,
  EmptySeriesError,
  InsufficientDataError,
  BenchmarkMismatchError,
  InvalidFrequencyError,
} from "../src/exceptions";

describe("exceptions", () => {
  it("MetricsError has correct name and message", () => {
    const err = new MetricsError("test error");
    expect(err.name).toBe("MetricsError");
    expect(err.message).toBe("test error");
    expect(err instanceof Error).toBe(true);
  });

  it("EmptySeriesError has default message", () => {
    const err = new EmptySeriesError();
    expect(err.name).toBe("EmptySeriesError");
    expect(err.message).toBe("Returns series is empty");
    expect(err instanceof MetricsError).toBe(true);
  });

  it("EmptySeriesError accepts custom message", () => {
    const err = new EmptySeriesError("custom msg");
    expect(err.message).toBe("custom msg");
  });

  it("InsufficientDataError stores required/actual/metric", () => {
    const err = new InsufficientDataError(10, 3, "sharpe");
    expect(err.name).toBe("InsufficientDataError");
    expect(err.required).toBe(10);
    expect(err.actual).toBe(3);
    expect(err.metric).toBe("sharpe");
    expect(err.message).toContain("10");
    expect(err.message).toContain("3");
    expect(err.message).toContain("sharpe");
    expect(err instanceof MetricsError).toBe(true);
  });

  it("BenchmarkMismatchError stores lengths", () => {
    const err = new BenchmarkMismatchError(100, 50);
    expect(err.name).toBe("BenchmarkMismatchError");
    expect(err.strategyLen).toBe(100);
    expect(err.benchmarkLen).toBe(50);
    expect(err.message).toContain("100");
    expect(err.message).toContain("50");
    expect(err instanceof MetricsError).toBe(true);
  });

  it("InvalidFrequencyError has default message", () => {
    const err = new InvalidFrequencyError();
    expect(err.name).toBe("InvalidFrequencyError");
    expect(err.message).toBe("Cannot determine data frequency");
    expect(err instanceof MetricsError).toBe(true);
  });

  it("InvalidFrequencyError accepts custom message", () => {
    const err = new InvalidFrequencyError("bad freq");
    expect(err.message).toBe("bad freq");
  });
});

// ── config.ts ──
import {
  MetricsConfig,
  getConfig,
  setConfig,
  resetConfig,
} from "../src/config";

describe("config", () => {
  afterEach(() => {
    resetConfig();
  });

  it("default config has expected values", () => {
    const config = getConfig();
    expect(config.riskFreeRate).toBe(0);
    expect(config.periodsPerYear).toBe(252);
    expect(config.frequency).toBe("D");
    expect(config.varConfidence).toBe(0.95);
    expect(config.rollingWindow).toBe(252);
    expect(config.mar).toBe(0);
    expect(config.ddof).toBe(1);
  });

  it("setConfig replaces global config", () => {
    const custom = new MetricsConfig({
      riskFreeRate: 0.05,
      periodsPerYear: 52,
    });
    setConfig(custom);
    const config = getConfig();
    expect(config.riskFreeRate).toBe(0.05);
    expect(config.periodsPerYear).toBe(52);
  });

  it("resetConfig restores defaults", () => {
    setConfig(new MetricsConfig({ riskFreeRate: 0.1 }));
    resetConfig();
    expect(getConfig().riskFreeRate).toBe(0);
  });

  it("MetricsConfig constructor uses provided options", () => {
    const config = new MetricsConfig({
      riskFreeRate: 0.03,
      periodsPerYear: 12,
      frequency: "M",
      varConfidence: 0.99,
      rollingWindow: 60,
      mar: 0.01,
      ddof: 0,
    });
    expect(config.riskFreeRate).toBe(0.03);
    expect(config.periodsPerYear).toBe(12);
    expect(config.frequency).toBe("M");
    expect(config.varConfidence).toBe(0.99);
    expect(config.rollingWindow).toBe(60);
    expect(config.mar).toBe(0.01);
    expect(config.ddof).toBe(0);
  });
});

// ── validation.ts ──
import {
  validateReturns,
  validateMinLength,
  validateBenchmarkMatch,
  validatePositive,
  validateProbability,
} from "../src/core/validation";

describe("validation", () => {
  it("validateReturns drops NaN by default", () => {
    expect(validateReturns([1, NaN, 3])).toEqual([1, 3]);
  });

  it("validateReturns keeps NaN when dropNaN=false", () => {
    const result = validateReturns([1, NaN, 3], { dropNaN: false });
    expect(result.length).toBe(3);
    expect(Number.isNaN(result[1])).toBe(true);
  });

  it("validateReturns throws on empty", () => {
    expect(() => validateReturns([])).toThrow();
  });

  it("validateReturns allows empty when specified", () => {
    expect(validateReturns([], { allowEmpty: true })).toEqual([]);
  });

  it("validateMinLength throws when too short", () => {
    expect(() => validateMinLength([1, 2], 5, "test")).toThrow();
  });

  it("validateMinLength passes when sufficient", () => {
    expect(() => validateMinLength([1, 2, 3], 3)).not.toThrow();
  });

  it("validateBenchmarkMatch throws on length mismatch", () => {
    expect(() => validateBenchmarkMatch([1, 2], [1])).toThrow();
  });

  it("validateBenchmarkMatch passes on matching length", () => {
    expect(() => validateBenchmarkMatch([1, 2], [3, 4])).not.toThrow();
  });

  it("validatePositive throws for zero", () => {
    expect(() => validatePositive(0, "value")).toThrow("must be positive");
  });

  it("validatePositive throws for negative", () => {
    expect(() => validatePositive(-1, "value")).toThrow("must be positive");
  });

  it("validatePositive passes for positive", () => {
    expect(() => validatePositive(1)).not.toThrow();
  });

  it("validateProbability throws below 0", () => {
    expect(() => validateProbability(-0.1, "p")).toThrow("between 0 and 1");
  });

  it("validateProbability throws above 1", () => {
    expect(() => validateProbability(1.1, "p")).toThrow("between 0 and 1");
  });

  it("validateProbability passes for valid values", () => {
    expect(() => validateProbability(0)).not.toThrow();
    expect(() => validateProbability(0.5)).not.toThrow();
    expect(() => validateProbability(1)).not.toThrow();
  });
});

// ── distribution.ts (outlierIQR functions) ──
import { outliersIqr, removeOutliersIqr } from "../src/core/distribution";

describe("distribution IQR functions", () => {
  const data = [0.01, 0.02, 0.01, 0.02, 0.015, 0.5, -0.5]; // 0.5 and -0.5 are outliers

  it("outliersIqr finds outliers", () => {
    const result = outliersIqr(data);
    expect(result.length).toBeGreaterThan(0);
    // The extreme values should be in outliers
    expect(result).toContain(0.5);
    expect(result).toContain(-0.5);
  });

  it("outliersIqr returns empty for empty input", () => {
    expect(outliersIqr([])).toEqual([]);
  });

  it("outliersIqr returns empty for uniform data", () => {
    expect(outliersIqr([1, 1, 1, 1])).toEqual([]);
  });

  it("removeOutliersIqr removes outliers", () => {
    const result = removeOutliersIqr(data);
    expect(result.length).toBeLessThan(data.length);
    expect(result).not.toContain(0.5);
    expect(result).not.toContain(-0.5);
  });

  it("removeOutliersIqr returns empty for empty input", () => {
    expect(removeOutliersIqr([])).toEqual([]);
  });

  it("removeOutliersIqr keeps all uniform data", () => {
    expect(removeOutliersIqr([1, 1, 1, 1])).toEqual([1, 1, 1, 1]);
  });
});

// ── timeseries.ts (distribution + monthlyReturnsMatrix) ──
import { distribution, monthlyReturnsMatrix } from "../src/core/timeseries";

describe("timeseries coverage", () => {
  // Generate 100 days of returns with dates
  const n = 100;
  const baseDate = new Date("2023-01-02");
  const dates = Array.from({ length: n }, (_, i) => {
    const d = new Date(baseDate);
    d.setDate(d.getDate() + i);
    return d;
  });
  const returns = Array.from({ length: n }, (_, i) => Math.sin(i * 0.1) * 0.01);

  describe("distribution", () => {
    it("returns all period stats", () => {
      const result = distribution(returns, dates);
      expect(result.Daily).toBeDefined();
      expect(result.Weekly).toBeDefined();
      expect(result.Monthly).toBeDefined();
      expect(result.Quarterly).toBeDefined();
      expect(result.Yearly).toBeDefined();
    });

    it("daily stats have correct count", () => {
      const result = distribution(returns, dates);
      expect(result.Daily!.count).toBe(n);
    });

    it("returns empty object for empty input", () => {
      const result = distribution([], []);
      expect(result).toEqual({});
    });

    it("throws for mismatched lengths", () => {
      expect(() => distribution([0.01], [new Date(), new Date()])).toThrow();
    });

    it("with compounded=false uses sum aggregation", () => {
      const result = distribution(returns, dates, { compounded: false });
      expect(result.Daily).toBeDefined();
      expect(Number.isFinite(result.Daily!.mean)).toBe(true);
    });
  });

  describe("monthlyReturnsMatrix", () => {
    it("returns valid matrix structure", () => {
      const result = monthlyReturnsMatrix(returns, dates);
      expect(result.months.length).toBeGreaterThan(0);
      expect(result.years.length).toBeGreaterThan(0);
      expect(result.data.size).toBeGreaterThan(0);
    });

    it("returns empty for empty input", () => {
      const result = monthlyReturnsMatrix([], []);
      expect(result.months).toEqual([]);
      expect(result.years).toEqual([]);
      expect(result.data.size).toBe(0);
    });

    it("throws for mismatched lengths", () => {
      expect(() =>
        monthlyReturnsMatrix([0.01], [new Date(), new Date()]),
      ).toThrow();
    });

    it("with compounded=false", () => {
      const result = monthlyReturnsMatrix(returns, dates, {
        compounded: false,
      });
      expect(result.data.size).toBeGreaterThan(0);
    });
  });
});

// ── utils.ts (uncovered utility functions) ──
import {
  compoundReturns,
  logReturns,
  simpleReturns,
  filter,
  count,
} from "../src/core/utils";

describe("utils coverage", () => {
  it("compoundReturns produces cumulative series", () => {
    const result = compoundReturns([0.1, 0.05, -0.02]);
    expect(result.length).toBe(3);
    expect(result[0]).toBeCloseTo(0.1, 10);
    expect(result[1]).toBeCloseTo(1.1 * 1.05 - 1, 10);
    expect(result[2]).toBeCloseTo(1.1 * 1.05 * 0.98 - 1, 10);
  });

  it("logReturns converts simple to log", () => {
    const result = logReturns([0.1, -0.05]);
    expect(result[0]).toBeCloseTo(Math.log(1.1), 10);
    expect(result[1]).toBeCloseTo(Math.log(0.95), 10);
  });

  it("simpleReturns converts log to simple", () => {
    const logs = [Math.log(1.1), Math.log(0.95)];
    const result = simpleReturns(logs);
    expect(result[0]).toBeCloseTo(0.1, 10);
    expect(result[1]).toBeCloseTo(-0.05, 10);
  });

  it("logReturns and simpleReturns are inverses", () => {
    const original = [0.05, -0.03, 0.12, -0.08];
    const roundTrip = simpleReturns(logReturns(original));
    for (let i = 0; i < original.length; i++) {
      expect(roundTrip[i]).toBeCloseTo(original[i], 10);
    }
  });

  it("filter selects matching elements", () => {
    expect(filter([1, 2, 3, 4, 5], (x) => x > 3)).toEqual([4, 5]);
    expect(filter([], () => true)).toEqual([]);
  });

  it("count counts matching elements", () => {
    expect(count([1, 2, 3, 4, 5], (x) => x > 3)).toBe(2);
    expect(count([1, 2, 3], (x) => x > 10)).toBe(0);
    expect(count([], () => true)).toBe(0);
  });
});

// ── performance.ts (benchmarkCorrelation edge cases) ──
import { benchmarkCorrelation } from "../src/core/performance";

describe("performance coverage", () => {
  it("benchmarkCorrelation returns 0 for empty arrays", () => {
    expect(benchmarkCorrelation([], [])).toBe(0);
  });

  it("benchmarkCorrelation returns 0 for single element", () => {
    expect(benchmarkCorrelation([0.01], [0.02])).toBe(0);
  });

  it("benchmarkCorrelation returns 0 for constant series", () => {
    expect(benchmarkCorrelation([0.01, 0.01, 0.01], [0.02, 0.03, 0.04])).toBe(
      0,
    );
  });

  it("benchmarkCorrelation returns 1 for identical series", () => {
    const data = [0.01, -0.02, 0.03, -0.01, 0.02];
    expect(benchmarkCorrelation(data, data)).toBeCloseTo(1, 6);
  });

  it("benchmarkCorrelation returns -1 for negated series", () => {
    const data = [0.01, -0.02, 0.03, -0.01, 0.02];
    const negated = data.map((x) => -x);
    expect(benchmarkCorrelation(data, negated)).toBeCloseTo(-1, 6);
  });
});

// ── portfolio/index.ts (barrel export) ──
import * as portfolio from "../src/portfolio/index";

describe("portfolio/index barrel export", () => {
  it("exports matrix functions", () => {
    expect(typeof portfolio.matCreate).toBe("function");
    expect(typeof portfolio.cholesky).toBe("function");
  });

  it("exports covariance functions", () => {
    expect(typeof portfolio.sampleCovMatrix).toBe("function");
    expect(typeof portfolio.shrinkCovMatrix).toBe("function");
    expect(typeof portfolio.ewmaCovMatrix).toBe("function");
  });

  it("exports allocation functions", () => {
    expect(typeof portfolio.equalWeight).toBe("function");
    expect(typeof portfolio.inverseVolatility).toBe("function");
    expect(typeof portfolio.riskParity).toBe("function");
    expect(typeof portfolio.hrp).toBe("function");
  });

  it("exports pipeline functions", () => {
    expect(typeof portfolio.renormalize).toBe("function");
    expect(typeof portfolio.computeRebalanceWeights).toBe("function");
    expect(portfolio.DEFAULT_PIPELINE_CONFIG).toBeDefined();
  });

  it("exports backtest functions", () => {
    expect(typeof portfolio.runRebalanceBacktest).toBe("function");
  });

  it("exports plateau functions", () => {
    expect(typeof portfolio.generateGrid).toBe("function");
    expect(typeof portfolio.runPlateauSweep).toBe("function");
  });

  it("exports trust haircut functions", () => {
    expect(typeof portfolio.interpolateBands).toBe("function");
    expect(typeof portfolio.computeTrustMultiplier).toBe("function");
    expect(portfolio.TRUST_BAND_PRESETS).toBeDefined();
  });

  it("exports correlation reducer", () => {
    expect(typeof portfolio.computeCorrelationMultipliers).toBe("function");
  });
});
