/**
 * Edge-case parity with Python nanuquant (post-0.3.0 main). The random fixtures
 * have no zeros, gaps or ruin, so these pin the behaviour changes directly.
 * Expected values were computed with the Python library.
 */
import { describe, it, expect } from "vitest";
import {
  toDrawdownSeries,
  maxDrawdown,
  drawdownDetails,
  cumulativeReturns,
  winRate,
  avgReturn,
  kellyCriterion,
  geometricMean,
  expectedReturn,
  omega,
  greeks,
  benchmarkCorrelation,
  rollingVolatility,
  rollingSortino,
  rollingBeta,
  cornishFisherVar,
  entropicVar,
  historicalCvar,
  InsufficientDataError,
  MetricsError,
} from "../src/index.js";
import { readFileSync } from "fs";

const close = (actual: number[], expected: (number | null)[]) => {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((e, i) => {
    if (e === null) expect(actual[i]).toBeNaN();
    else expect(actual[i]).toBeCloseTo(e, 12);
  });
};

describe("python parity: drawdown from starting capital", () => {
  it("first-period loss is a drawdown", () => {
    close(toDrawdownSeries([-0.05, -0.05]), [-0.05, -0.0975]);
    close(toDrawdownSeries([-0.1, 0.05]), [-0.1, -0.055]);
    expect(maxDrawdown([-0.05, -0.05])).toBeCloseTo(-0.0975, 12);
  });
  it("ruin stays at -1, gaps stay positional", () => {
    close(toDrawdownSeries([0.1, -1.5, 0.2, NaN, 0.3]), [0, -1, -1, -1, -1]);
    close(toDrawdownSeries([0.1, NaN, -0.2, 0.05]), [0, null, -0.2, -0.16]);
    // maxDrawdown runs its own loop: ruin (wealth < 0 or exactly 0) must still pin it at -1.
    expect(maxDrawdown([0.1, -1.5, 0.2])).toBe(-1);
    expect(maxDrawdown([-1, 0.5])).toBe(-1);
  });
  it("drawdownDetails: inception peak is -1, gaps not counted", () => {
    const d = drawdownDetails([-0.1, 0.05, NaN, 0.1, -0.02, 0.01]);
    expect(d).toHaveLength(2);
    expect(d[0]).toMatchObject({ peakIndex: -1, troughIndex: 0, recoveryIndex: 3, recoveryDuration: 2 });
    expect(d[0].depth).toBeCloseTo(-0.1, 12);
    expect(d[1]).toMatchObject({ peakIndex: 3, troughIndex: 4, recoveryIndex: -1, recoveryDuration: -1 });
    expect(d[1].depth).toBeCloseTo(-0.02, 12);
  });
});

describe("python parity: returns", () => {
  it("cumulativeReturns is positional", () => {
    close(cumulativeReturns([0.1, NaN, -0.2, 0.05]), [0.1, null, -0.12, -0.076]);
  });
  it("winRate and avgReturn exclude zeros by default", () => {
    const r = [0.01, -0.02, 0, 0.03, -0.01];
    expect(winRate(r)).toBeCloseTo(0.5, 12);
    expect(winRate(r, { excludeZeros: false })).toBeCloseTo(0.4, 12);
    const a = [0.01, 0.02, 0, -0.01, 0.03];
    expect(avgReturn(a)).toBeCloseTo(0.0125, 12);
    expect(avgReturn(a, { excludeZeros: false })).toBeCloseTo(0.01, 12);
  });
});

describe("python parity: kelly, geometric mean, omega", () => {
  it("kelly follows the QuantStats formula", () => {
    expect(kellyCriterion([0.02, -0.01, 0.03, -0.01, 0.01])).toBeCloseTo(0.4, 12);
    expect(kellyCriterion([0.02, 0, -0.01, 0, 0.03, -0.01, 0.01])).toBeCloseTo(0.4, 12);
    expect(kellyCriterion([-0.01, -0.02])).toBe(-Infinity);
    expect(kellyCriterion([0.01, 0, 0.02])).toBe(1);
    expect(kellyCriterion([0, 0])).toBe(0);
  });
  it("geometricMean in log space", () => {
    expect(geometricMean([0.1, -1, 0.2])).toBe(-1);
    expect(geometricMean([-2, 0.5])).toBeNaN();
    expect(expectedReturn([0.01, 0.02, -0.01, 0.03])).toBeCloseTo(0.012391502401102738, 12);
  });
  it("omega with no losses is Infinity", () => {
    expect(omega([0.01, 0.02, 0.03])).toBe(Infinity);
  });
});

describe("python parity: paired metrics align on both-present rows", () => {
  const r = [0.02, NaN, -0.01, 0.03, 0.01, -0.02];
  const b = [0.01, 0.02, NaN, 0.02, 0, -0.01];
  it("beta and correlation", () => {
    expect(greeks(r, b).beta).toBeCloseTo(1.6, 12);
    expect(benchmarkCorrelation(r, b)).toBeCloseTo(0.956182887467515, 12);
  });
});

describe("python parity: rolling windows with gaps", () => {
  const r = [0.01, -0.02, NaN, 0.03, 0.01, -0.01, 0.02];
  it("volatility and sortino", () => {
    close(rollingVolatility(r, { rollingPeriod: 3 }), [null, null, null, null, null, 0.31749015732775077, 0.24248711305964274]);
    close(rollingSortino(r, { rollingPeriod: 3 }), [null, null, null, null, null, 27.49545416973504, 18.33030277982336]);
  });
  it("beta masks rows where either side is missing", () => {
    close(
      rollingBeta([0.01, -0.02, 0.015, 0.03, 0.01, -0.01, 0.02], [0.005, -0.01, NaN, 0.02, 0, -0.02, 0.01], { rollingPeriod: 3 }),
      [null, null, null, null, null, 1, 1]
    );
  });
});

describe("python parity: higher moments use population moments", () => {
  const { returns } = JSON.parse(readFileSync(new URL("./fixtures/inputs.json", import.meta.url), "utf8"));
  it("cornishFisherVar matches nanuquant.institutional.cornish_fisher_var", () => {
    expect(cornishFisherVar(returns)).toBeCloseTo(-0.032828845768897975, 14);
  });
});

describe("python parity: entropicVar", () => {
  const { returns } = JSON.parse(readFileSync(new URL("./fixtures/inputs.json", import.meta.url), "utf8"));
  it("matches nanuquant.institutional.entropic_var", () => {
    expect(entropicVar(returns, { confidence: 0.9 })).toBeCloseTo(-0.0435249279179963, 12);
    expect(entropicVar(returns)).toBeCloseTo(-0.04972333346119755, 12);
    expect(entropicVar(returns, { confidence: 0.99 })).toBeCloseTo(-0.061426961520566516, 12);
  });
  it("is beyond CVaR", () => {
    expect(entropicVar(returns)).toBeLessThan(historicalCvar(returns));
  });
  it("is the worst loss when 1 - confidence <= its share of observations", () => {
    expect(entropicVar([0.01, -0.02, 0.03, -0.05, 0, 0.01, -0.01, 0.02, -0.03, 0.04])).toBe(-0.05);
    expect(entropicVar(Array(10).fill(0.01))).toBe(0.01);
  });
  it("matches Python on large losses without overflow", () => {
    const r = Array.from({ length: 5 }, () => [0.5, -0.9, 0.3, -0.4, 0.2, 0.1, -0.2, 0.6, 0.7, -0.8]).flat();
    expect(entropicVar(r, { confidence: 0.85 })).toBeCloseTo(-0.8859779100883918, 12);
    expect(entropicVar([30, -0.9, 25, -0.4, 0.2, 0.1, -0.2, 0.6, 40, -0.8], { confidence: 0.8 })).toBeCloseTo(
      -0.8616675541462259,
      12
    );
  });
  it("validates like Python", () => {
    expect(() => entropicVar(returns.slice(0, 9))).toThrow(InsufficientDataError);
    expect(() => entropicVar(returns, { confidence: 1 })).toThrow(MetricsError);
  });
});
