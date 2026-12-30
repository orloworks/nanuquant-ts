/** Standalone Node experiment. The published library has no model dependencies. */
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import type { PathSummary } from 'nanuquant-ts';

type Engine = Pick<typeof import('nanuquant-ts'), 'counterexampleSearch' | 'pathSensitivity'>;
interface Proposal { order: number[]; rationale: string }
interface Response { model: string; returns_sha256: string; proposals: Proposal[] }

const instructions =
  'Return only JSON with model, returns_sha256 and proposals. Give each proposal ' +
  'a zero-based order and a short rationale. Use each original index exactly once. ' +
  'Move no index more than max_displacement places. Submit 1 to max_candidates ' +
  'distinct nonidentity orders. Seek a longer consecutive run below peak wealth ' +
  'while preserving all 24 daily metrics. Do not report scores.';

function fields(x: unknown, ...keys: string[]): asserts x is Record<string, unknown> {
  if (!x || typeof x !== 'object' || Array.isArray(x) ||
      Object.keys(x).length !== keys.length || !keys.every(k => Object.hasOwn(x, k))) {
    throw new Error(`Expected exactly ${keys.join(', ')}`);
  }
}

function positive(x: unknown): x is number {
  return typeof x === 'number' && Number.isSafeInteger(x) && x > 0;
}

export function prepare(input: unknown) {
  fields(input, 'returns', 'horizons', 'confidence', 'max_candidates', 'max_displacement');
  const { returns, horizons, confidence, max_candidates, max_displacement } = input;
  if (!Array.isArray(returns) || returns.length < 4 ||
      !returns.every(v => Number.isFinite(v) && v > -1) ||
      !returns.some(v => v < 0) || !returns.some(v => v > 0)) {
    throw new Error('Expected finite simple returns above -1 with a gain and a loss');
  }
  if (!Array.isArray(horizons) || !horizons.length || new Set(horizons).size !== horizons.length ||
      !horizons.every(h => positive(h) && h <= returns.length) ||
      typeof confidence !== 'number' || !(confidence > 0 && confidence < 1)) {
    throw new Error('Invalid horizons or confidence');
  }
  if (!positive(max_candidates) || !positive(max_displacement)) throw new Error('Invalid budget');
  const bytes = Buffer.alloc(8 * returns.length);
  returns.forEach((v, i) => bytes.writeDoubleLE(v, i * 8));
  return {
    returns: returns.slice() as number[], horizons: horizons.slice() as number[], confidence,
    max_candidates, max_displacement, returns_sha256: createHash('sha256').update(bytes).digest('hex'),
    instructions,
  };
}

function validate(request: ReturnType<typeof prepare>, response: unknown): asserts response is Response {
  fields(response, 'model', 'returns_sha256', 'proposals');
  if (response.returns_sha256 !== request.returns_sha256) throw new Error('Response belongs to different returns');
  if (typeof response.model !== 'string' || !response.model.trim()) throw new Error('Expected a model name');
  const proposals = response.proposals;
  if (!Array.isArray(proposals) || !proposals.length || proposals.length > request.max_candidates) {
    throw new Error('Expected a nonempty response within the candidate budget');
  }
  const n = request.returns.length;
  const seen = new Set([request.returns.map((_, i) => i).join()]);
  for (const item of proposals) {
    fields(item, 'order', 'rationale');
    if (typeof item.rationale !== 'string' || !item.rationale.trim()) throw new Error('Expected a rationale');
    const order = item.order;
    if (!Array.isArray(order) || order.length !== n ||
        !order.every(i => Number.isSafeInteger(i) && i >= 0 && i < n) ||
        new Set(order).size !== n || seen.has(order.join())) {
      throw new Error('Expected a distinct nonidentity permutation');
    }
    if (order.some((i, j) => Math.abs(i - j) > request.max_displacement)) {
      throw new Error('Displacement exceeds the limit');
    }
    seen.add(order.join());
  }
}

// The offline record uses Python field names in both languages.
function snake(key: string) {
  return key === 'varMetric' ? 'var' : key.replace(/[A-Z]/g, c => '_' + c.toLowerCase());
}
function named<T extends object>(obj: T): Record<string, T[keyof T]> {
  return Object.fromEntries(Object.entries(obj).map(([k, v]) => [snake(k), v]));
}
function summary(path: PathSummary) {
  return {
    metrics: named(path.metrics),
    deepest: path.deepest && named(path.deepest),
    longest_underwater: path.longestUnderwater,
    horizons: path.horizons.map(named),
  };
}

export function evaluate(input: unknown, response: unknown, api: Engine) {
  const request = prepare(input);
  validate(request, response);
  const { returns, horizons, confidence, max_candidates, max_displacement, returns_sha256 } = request;
  const opts = { horizons, confidence };
  const p5 = api.counterexampleSearch(returns, { ...opts, maxCandidates: Math.min(max_candidates, max_displacement) });
  const source = p5.moveIndex;
  function* moves(): Generator<Proposal> {
    for (let dest = source + 1; dest <= source + p5.attempts; dest++) {
      const order = returns.map((_, i) => i);
      order.splice(dest, 0, ...order.splice(source, 1));
      yield { order, rationale: `Delay index ${source} to ${dest}.` };
    }
  }

  let before: ReturnType<typeof summary> | undefined;
  function score(items: Iterable<Proposal>) {
    const candidates = [];
    const paths = new Set<string>();
    let accepted = 0;
    let best: number | null = null;
    for (const item of items) {
      const order = item.order.slice();
      const replay = api.pathSensitivity(returns, order, opts);
      before ??= summary(replay.before);
      const duration = replay.after.longestUnderwater;
      const matched = !replay.changedMetrics.length;
      if (matched) accepted++;
      const improved = matched && duration > replay.before.longestUnderwater;
      if (improved) {
        // Swapping equal returns can give different orders for the same path.
        paths.add(order.map(i => returns[i]).join());
        if (best === null || duration > candidates[best].after.longest_underwater) best = candidates.length;
      }
      candidates.push({
        returns_sha256, order, rationale: item.rationale,
        changed_metrics: replay.changedMetrics.map(snake), deltas: named(replay.deltas),
        after: summary(replay.after), improved,
      });
    }
    return { attempts: candidates.length, accepted, verified: paths.size, best, candidates };
  }

  const baseline = score(moves());
  const winner = baseline.best === null ? null : baseline.candidates[baseline.best].order;
  if (baseline.accepted !== p5.accepted || winner?.join() !== p5.order?.join()) {
    throw new Error('P5 and direct replay disagree');
  }
  const proposed = score(response.proposals);
  return {
    input: { returns, horizons, confidence, max_candidates, max_displacement },
    returns_sha256, model: response.model, before,
    baseline: { ...baseline, source, status: p5.status }, proposed,
    matched_attempts: baseline.attempts === proposed.attempts,
  };
}

// JSON.stringify loses the sign bit of -0. Keep the fingerprint replayable
// when this request or report is saved and opened by a different runtime.
export function serialize(result: ReturnType<typeof evaluate> | ReturnType<typeof prepare>): string {
  const x = 'input' in result ? result.input.returns : result.returns;
  if (!x.some(v => Object.is(v, -0))) return JSON.stringify(result, null, 2);
  const values = x.map(v => Object.is(v, -0) ? '-0.0' : String(v));
  return JSON.stringify(result).replace(JSON.stringify(x), '[' + values.join(',') + ']');
}

if (require.main === module) {
  const args = process.argv.slice(2);
  const blood = args.includes('--blood');
  const files = args.filter(x => x !== '--blood');
  if (files.length < 1 || files.length > 2) throw new Error('Expected case.json [response.json] [--blood]');
  const read = (file: string): unknown => JSON.parse(readFileSync(file, 'utf8'));
  const input = read(files[0]);
  const result = files.length === 1 ? prepare(input) :
    evaluate(input, read(files[1]), createRequire(__filename)(blood ? 'nanuquant-blood-ts' : 'nanuquant-ts'));
  console.log(serialize(result));
}
