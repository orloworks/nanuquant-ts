import { EmptySeriesError, MetricsError } from '../exceptions';
import { type Relation, sharpeRelation } from './exact';
import { validateMinLength, validateReturns } from './validation';

export interface SharpeDecisionOptions {
  threshold?: number;
  comparison?: 'gt' | 'gte';
}

export interface SharpeDecision {
  /** Sign of annualized Sharpe minus the threshold. */
  relation: Relation | null;
  passed: boolean | null;
  reason: 'zero_variance' | null;
  observations: number;
  threshold: number;
  comparison: 'gt' | 'gte';
  method: 'constant' | 'exact_sum' | 'exact_moments' | 'blood_sum';
  periodsPerYear: 252;
  riskFreeRate: 0;
  ddof: 1;
}

export interface OosSharpeDecisions {
  decisions: SharpeDecision[];
  total: number;
  passedCount: number;
  undefinedCount: number;
  consistency: number;
}

function compare(data: number[], threshold: number): [Relation, SharpeDecision['method']] {
  return [sharpeRelation(data, threshold), threshold ? 'exact_moments' : 'exact_sum'];
}

/**
 * Compare annualized Sharpe exactly on the supplied binary64 values.
 * Use zero risk-free rate, 252 periods and sample variance independently
 * of global settings. Constant samples have an undefined verdict.
 */
export function sharpeDecision(
  returns: number[], options: SharpeDecisionOptions = {},
): SharpeDecision {
  if (!Array.isArray(returns)) throw new TypeError('Expected an array of returns');
  const { threshold = 0, comparison = 'gt' } = options;
  if (!Number.isFinite(threshold)) throw new MetricsError('Threshold must be finite');
  if (comparison !== 'gt' && comparison !== 'gte') {
    throw new MetricsError('Comparison must be gt or gte');
  }
  const data = validateReturns(returns, { dropNaN: false });
  validateMinLength(data, 2, 'sharpeDecision');
  if (!data.every(Number.isFinite)) {
    throw new MetricsError('Sharpe decisions require finite returns without gaps');
  }
  const spec = {
    observations: data.length, threshold, comparison, periodsPerYear: 252, riskFreeRate: 0, ddof: 1,
  } as const;
  if (data.every(x => x === data[0])) {
    return { ...spec, relation: null, passed: null, reason: 'zero_variance', method: 'constant' };
  }
  const [relation, method] = compare(data, threshold);
  const passed = comparison === 'gt' ? relation > 0 : relation >= 0;
  return { ...spec, relation, passed, reason: null, method };
}

/** Count passes over all raw out-of-sample windows, including undefined windows in the denominator. */
export function oosSharpeDecisions(
  windows: readonly number[][], options: SharpeDecisionOptions = {},
): OosSharpeDecisions {
  if (!Array.isArray(windows)) throw new TypeError('Expected an array of windows');
  if (!windows.length) throw new EmptySeriesError('Expected at least one out-of-sample window');
  const decisions = Array.from(windows, x => sharpeDecision(x, options));
  let passedCount = 0, undefinedCount = 0;
  for (const { passed } of decisions) {
    if (passed) passedCount++;
    if (passed === null) undefinedCount++;
  }
  const total = decisions.length;
  return { decisions, total, passedCount, undefinedCount, consistency: passedCount / total };
}
