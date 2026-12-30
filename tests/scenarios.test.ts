import { describe, expect, it } from 'vitest';
import * as nq from '../src/index';
import { evaluate, prepare, serialize } from '../experiments/scenarios';
import sample from '../experiments/example.json';
import reply from '../experiments/proposals.json';

describe('offline scenarios', () => {
  it('counts strict improvements and keeps the public replay of every proposal', () => {
    const original = structuredClone([sample, reply]);
    expect(prepare(sample).returns_sha256).toBe(reply.returns_sha256);
    const report = evaluate(sample, reply, nq);
    expect(evaluate(sample, reply, nq)).toEqual(report);
    expect(report.input).toEqual(sample);
    expect(report.model).toBe(reply.model);
    expect(report.baseline).toMatchObject({ accepted: 2, verified: 0, best: null });
    expect(report.proposed).toMatchObject({ verified: 2, best: 1 });
    report.proposed.candidates.forEach((row, i) => {
      expect(row).toMatchObject({ ...reply.proposals[i], returns_sha256: reply.returns_sha256 });
      const replay = nq.pathSensitivity(sample.returns, row.order, { horizons: [2, 1] });
      expect(row.after.metrics.sharpe).toBe(replay.after.metrics.sharpe);
      expect(row.deltas.var).toBe(replay.deltas.varMetric);
      expect(row.after.longest_underwater).toBe([3, 5][i]);
      expect(row.after.horizons[0].expected_shortfall).toBeCloseTo(0.028933, 12);
      expect(row.after.deepest?.open).toBe(Boolean(i));
    });
    expect(report.before?.longest_underwater).toBe(1);
    expect([sample, reply]).toEqual(original);
  });

  it('preserves signed zero when saving the original returns', () => {
    const input = { ...sample, returns: [0.125, -0, -0.25, 0.125] };
    const request = prepare(input);
    const batch = {
      model: 'test', returns_sha256: request.returns_sha256,
      proposals: [{ order: [1, 0, 2, 3], rationale: 'Swap gain and zero.' }],
    };
    expect(JSON.parse(serialize(request)).returns).toEqual(input.returns);
    expect(JSON.parse(serialize(evaluate(input, batch, nq))).input).toEqual(input);
  });

  it('counts all P5 improvements and rejects a change in daily metrics', () => {
    const x = { ...sample, returns: [-0.001, 0.0011, ...sample.returns.slice(2)] };
    const batch = structuredClone(reply);
    batch.returns_sha256 = prepare(x).returns_sha256;
    batch.proposals[0].order = [0, 1, 3, 4, 2, 5, 6, 7];
    const result = evaluate(x, batch, nq);
    expect(result.baseline).toMatchObject({ verified: 2, best: 1 });
    expect(result.proposed.verified).toBe(1);
    expect(result.proposed.candidates[0].changed_metrics).toEqual(['max_drawdown', 'calmar']);
  });

  it('validates the entire response before using either API', () => {
    for (const bad of [
      { order: [0, 1, 1, 3, 4, 5, 6, 7] }, { order: sample.returns.map((_, i) => i) },
      { order: [1, false, 2, 3, 4, 5, 6, 7] }, { order: [0, 2, 3, 4, 1, 5, 6, 7] },
      { order: [1, 0, 2, 3, 4, 5, 6, 8] }, { order: [1, 0] }, { rationale: ' ' },
      { verified: true }, { score: 100 }, { order: reply.proposals[1].order },
    ]) {
      const proposals = [{ ...reply.proposals[0], ...bad }, reply.proposals[1]];
      expect(() => evaluate(sample, { ...reply, proposals }, nq)).toThrow();
    }
    for (const bad of [
      { returns: [null, 0.01, 0.02, -0.01] }, { returns: [-1, 1, 1, 1] },
      { returns: [0.1, -0.1, NaN, 0.2] }, { horizons: [] }, { horizons: [1, 1] },
      { horizons: [9] }, { max_candidates: false }, { max_displacement: 0 }, { confidence: 1 },
    ]) expect(() => prepare({ ...sample, ...bad })).toThrow();
    for (const bad of [
      { returns_sha256: '0'.repeat(64) }, { max_candidates: 100 }, { model: '' },
      { proposals: [] }, { proposals: [...reply.proposals, ...reply.proposals] },
    ]) expect(() => evaluate(sample, { ...reply, ...bad }, nq)).toThrow();
  });

  it('counts distinct paths once even when equal gains are swapped', () => {
    const x = { ...sample, returns: [0.05, 0.002, -0.03, 0.032, 0.001, 0.001] };
    const proposals = [
      { order: [0, 1, 3, 2, 4, 5], rationale: 'Move the loss.' },
      { order: [0, 1, 3, 2, 5, 4], rationale: 'Also swap equal gains.' },
    ];
    const batch = { model: 'test', returns_sha256: prepare(x).returns_sha256, proposals };
    expect(evaluate(x, batch, nq).proposed).toMatchObject({ attempts: 2, accepted: 2, verified: 1, best: 0 });
  });

  it('honors both limits and snapshots the input and orders', () => {
    const x = structuredClone({ ...sample, max_displacement: 1 });
    const proposals = structuredClone([reply.proposals[1], { order: [1, 0, 2, 3, 4, 5, 6, 7], rationale: 'Swap gains.' }]);
    const result = evaluate(x, { ...reply, proposals }, nq);
    expect(result.baseline.attempts).toBe(1);
    expect(result.matched_attempts).toBe(false);
    x.returns[0] = 5;
    proposals[0].order[2] = 7;
    expect(result.input.returns[0]).toBe(0.05);
    expect(result.proposed.candidates[0].order[2]).toBe(3);
    expect(() => evaluate(x, { ...reply, proposals }, nq)).toThrow();
  });
});
