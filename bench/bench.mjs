// Times nanuquant-ts on a returns series, for the Python repo's benchmarks/run_benchmarks.py.
// Usage: npm run build && node bench/bench.mjs <returns.json> [nRuns]
// Prints JSON {metric: {ms, value}}; metric names match the Python benchmark's labels.
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import * as nq from "../dist/index.mjs";

const [file, nRunsArg = "50"] = process.argv.slice(2);
const returns = JSON.parse(readFileSync(file, "utf8"));
const nRuns = Number(nRunsArg);

const metrics = {
  "comp (total return)": nq.comp,
  cagr: nq.cagr,
  avg_return: nq.avgReturn,
  avg_win: nq.avgWin,
  avg_loss: nq.avgLoss,
  best: nq.best,
  worst: nq.worst,
  win_rate: nq.winRate,
  profit_factor: nq.profitFactor,
  payoff_ratio: nq.payoffRatio,
  volatility: nq.volatility,
  "var (95%)": nq.varMetric,
  "cvar (95%)": nq.cvar,
  max_drawdown: nq.maxDrawdown,
  sharpe: nq.sharpe,
  sortino: nq.sortino,
  calmar: nq.calmar,
  omega: nq.omega,
  gain_to_pain_ratio: nq.gainToPainRatio,
  tail_ratio: nq.tailRatio,
  common_sense_ratio: nq.commonSenseRatio,
  kelly_criterion: nq.kellyCriterion,
  skewness: nq.skewness,
  kurtosis: nq.kurtosis,
};

const out = {};
for (const [name, fn] of Object.entries(metrics)) {
  let value;
  // Warm up so V8 has optimised the function, like a long-running process would.
  for (let i = 0; i < 20; i++) value = fn(returns);
  const times = [];
  for (let i = 0; i < nRuns; i++) {
    const t0 = performance.now();
    fn(returns);
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  const mid = times.length >> 1;
  const ms = times.length % 2 ? times[mid] : (times[mid - 1] + times[mid]) / 2;
  out[name] = { ms, value };
}
console.log(JSON.stringify(out));
