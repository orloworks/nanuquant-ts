import { InsufficientDataError, MetricsError } from '../exceptions';
import { validateReturns } from './validation';

export interface HorizonRiskOptions {
  horizons: readonly number[];
  confidence?: number;
}

/** Losses are decimal fractions. Worst-window bounds are zero-based and end-exclusive. */
export interface HorizonRisk {
  horizon: number;
  confidence: number;
  validWindows: number;
  skippedWindows: number;
  expectedShortfall: number;
  cutoffLoss: number;
  tailMass: number;
  tailCount: number;
  worstLoss: number;
  worstStart: number;
  worstEnd: number;
}

function tailCount(total: number, confidence: number): number {
  // Avoid taking an extra cutoff observation when 20 * (1 - .95) rounds above 1.
  const count = total * (1 - confidence);
  const nearest = Math.round(count);
  return nearest > 0 && (total - nearest) / total === confidence ? nearest : count;
}

/** Internal probability consumption shared by equal and unequal scenario weights. */
export function weightedTail(
  losses: ArrayLike<number>, weights: readonly number[] | undefined, confidence: number,
): { expectedShortfall: number; cutoffLoss: number; shares: Float64Array } {
  const n = losses.length;
  let target: number;
  let cutoffLoss: number;
  if (weights === undefined) {
    target = tailCount(n, confidence);
    const sorted = Float64Array.from(losses).sort();
    cutoffLoss = sorted[n - Math.ceil(target)];
  } else {
    if (weights.length !== n || weights.some(w => !Number.isFinite(w) || w < 0)) {
      throw new MetricsError('Expected a nonnegative weight per scenario');
    }
    const maximum = weights.reduce((largest, w) => Math.max(largest, w), 0);
    if (maximum === 0) throw new MetricsError('Expected positive total mass');
    const scaled = weights.map(w => w / maximum);
    weights = scaled;
    const order = Array.from({ length: n }, (_, i) => i).filter(i => scaled[i] > 0);
    order.sort((a, b) => losses[b] - losses[a]);
    const total = order.reduce((sum, i) => sum + scaled[i], 0);
    target = total * (1 - confidence);
    let mass = 0;
    cutoffLoss = losses[order[0]];
    for (const i of order) {
      mass += weights[i];
      cutoffLoss = losses[i];
      // 0.05 fills a 95% tail even when 1 - 0.95 rounds slightly above it.
      if (mass >= target) break;
      if (1 - mass / total === confidence) {
        target = mass;
        break;
      }
    }
  }
  let above = 0;
  let tied = 0;
  let scale = Math.abs(cutoffLoss);
  for (let i = 0; i < n; i++) {
    const weight = weights?.[i] ?? 1;
    if (losses[i] > cutoffLoss && weight > 0) {
      above += weight;
      scale = Math.max(scale, Math.abs(losses[i]));
    } else if (losses[i] === cutoffLoss) tied += weight;
  }
  const fraction = (target - above) / tied;
  const shares = new Float64Array(n);
  let sum = 0;
  let correction = 0;
  for (let i = 0; i < n; i++) {
    if (losses[i] < cutoffLoss) continue;
    shares[i] = (weights?.[i] ?? 1) * (losses[i] === cutoffLoss ? fraction : 1) / target;
    if (scale === 0 || shares[i] === 0) continue;
    const term = losses[i] / scale * shares[i] - correction;
    const next = sum + term;
    correction = (next - sum) - term;
    sum = next;
  }
  const expectedShortfall = Math.min(1, Math.max(-1, sum)) * scale;
  return { expectedShortfall, cutoffLoss, shares };
}

/** Keep every original start position. A NaN marks a window crossing a gap. */
export function windowLosses(data: number[], h: number): Float64Array {
  const losses = new Float64Array(data.length - h + 1);
  let gap = -1;
  let ruin = -1;
  for (let i = 0; i < data.length; i++) {
    if (Number.isNaN(data[i])) gap = i;
    if (data[i] === -1) ruin = i;
    const start = i + 1 - h;
    if (start < 0) continue;
    if (gap >= start) losses[start] = NaN;
    else if (ruin >= start) losses[start] = 1;
    else if (h === 1) losses[start] = -data[i];
    else {
      let wealth = 1;
      for (let j = start; j <= i; j++) {
        wealth *= 1 + data[j];
        if (!Number.isFinite(wealth) || wealth < 2 ** -1022) {
          throw new MetricsError('Holding-period product overflow or underflow');
        }
      }
      losses[start] = 1 - wealth;
    }
  }
  return losses;
}

function horizonRow(data: number[], horizon: number, confidence: number): HorizonRisk {
  const losses = windowLosses(data, horizon);
  let worstStart = 0;
  let worstLoss = -Infinity;
  let validWindows = 0;
  for (let i = 0; i < losses.length; i++) {
    const loss = losses[i];
    if (Number.isNaN(loss)) continue;
    if (loss > worstLoss) {
      worstStart = i;
      worstLoss = loss;
    }
    losses[validWindows++] = loss;
  }
  if (!validWindows) throw new InsufficientDataError(1, 0, `complete windows of length ${horizon}`);
  const { expectedShortfall, cutoffLoss } = weightedTail(losses.subarray(0, validWindows), undefined, confidence);
  return {
    horizon, confidence, validWindows, skippedWindows: losses.length - validWindows,
    expectedShortfall, cutoffLoss, tailMass: 1 - confidence, tailCount: tailCount(validWindows, confidence),
    worstLoss, worstStart, worstEnd: worstStart + horizon,
  };
}

export function horizonInputs(returns: number[], options: HorizonRiskOptions) {
  if (!Array.isArray(returns)) throw new TypeError('Expected an array of returns');
  const data = validateReturns(returns, { dropNaN: false });
  if (!Array.isArray(options?.horizons) || !options.horizons.length) {
    throw new MetricsError('Expected a nonempty array of horizons');
  }
  const { horizons, confidence = 0.95 } = options;
  if (!Number.isFinite(confidence) || confidence <= 0 || confidence >= 1) {
    throw new MetricsError('Confidence must be strictly between 0 and 1');
  }
  const seen = new Set<number>();
  for (const h of horizons) {
    if (!Number.isSafeInteger(h) || h <= 0 || seen.has(h)) {
      throw new MetricsError('Horizons must be distinct positive integers');
    }
    seen.add(h);
  }
  for (const h of horizons) {
    if (h > data.length) throw new InsufficientDataError(h, data.length, 'horizonRisk');
  }
  for (const r of data) {
    if (r < -1 || r === Infinity) throw new MetricsError('Expected finite simple returns at or above -1, or gaps');
  }
  return { data, horizons, confidence };
}

/**
 * Empirical expected shortfall on overlapping compounded windows, in caller order.
 * Skip windows containing NaN. A return of -1 gives a complete loss. Include
 * only the necessary fraction of the cutoff group. Earliest worst window wins.
 */
export function horizonRisk(returns: number[], options: HorizonRiskOptions): HorizonRisk[] {
  const { data, horizons, confidence } = horizonInputs(returns, options);
  return horizons.map(h => horizonRow(data, h, confidence));
}
