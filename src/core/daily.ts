/** Ordered daily comparison profile used by path replay. */
import {
  comp, cagr, avgReturn, avgWin, avgLoss, best, worst, winRate, profitFactor, payoffRatio,
} from './returns';
import { volatility, varMetric, cvar, maxDrawdown } from './risk';
import {
  sharpe, sortino, calmar, omega, gainToPainRatio, tailRatio, commonSenseRatio, kellyCriterion,
} from './performance';
import { skewness, kurtosis } from './distribution';

const metrics = {
  comp, cagr, avgReturn, avgWin, avgLoss, best, worst, winRate, profitFactor, payoffRatio,
  volatility, varMetric, cvar, maxDrawdown, sharpe, sortino, calmar, omega, gainToPainRatio,
  tailRatio, commonSenseRatio, kellyCriterion, skewness, kurtosis,
};

export function dailyMetrics(returns: number[]): Record<keyof typeof metrics, number> {
  const result = {} as Record<keyof typeof metrics, number>;
  for (const key of Object.keys(metrics) as (keyof typeof metrics)[]) {
    result[key] = metrics[key](returns);
  }
  return result;
}
