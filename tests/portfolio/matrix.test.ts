import { describe, it, expect } from 'vitest';
import {
  matCreate, matIdentity, matDiag, matGetDiag, matTrace,
  matTranspose, matScale, matAdd, matMultiply,
  cholesky, choleskySolve, matInverse,
} from '../../src/portfolio/matrix';

describe('matrix utilities', () => {
  it('creates zero matrix', () => {
    const m = matCreate(2, 3);
    expect(m).toEqual([[0, 0, 0], [0, 0, 0]]);
  });

  it('creates identity matrix', () => {
    const I = matIdentity(3);
    expect(I[0]).toEqual([1, 0, 0]);
    expect(I[1]).toEqual([0, 1, 0]);
    expect(I[2]).toEqual([0, 0, 1]);
  });

  it('creates diagonal matrix and extracts diagonal', () => {
    const D = matDiag([2, 3, 5]);
    expect(D[0][0]).toBe(2);
    expect(D[1][1]).toBe(3);
    expect(D[2][2]).toBe(5);
    expect(D[0][1]).toBe(0);
    expect(matGetDiag(D)).toEqual([2, 3, 5]);
  });

  it('computes trace', () => {
    const A = [[1, 2], [3, 4]];
    expect(matTrace(A)).toBe(5);
  });

  it('transposes matrix', () => {
    const A = [[1, 2, 3], [4, 5, 6]];
    const T = matTranspose(A);
    expect(T).toEqual([[1, 4], [2, 5], [3, 6]]);
  });

  it('scales matrix', () => {
    const A = [[1, 2], [3, 4]];
    expect(matScale(A, 2)).toEqual([[2, 4], [6, 8]]);
  });

  it('adds matrices', () => {
    const A = [[1, 2], [3, 4]];
    const B = [[5, 6], [7, 8]];
    expect(matAdd(A, B)).toEqual([[6, 8], [10, 12]]);
  });

  it('multiplies matrices', () => {
    const A = [[1, 2], [3, 4]];
    const B = [[5, 6], [7, 8]];
    expect(matMultiply(A, B)).toEqual([[19, 22], [43, 50]]);
  });

  it('multiplies A × I = A', () => {
    const A = [[1, 2], [3, 4]];
    const I = matIdentity(2);
    expect(matMultiply(A, I)).toEqual(A);
  });

  describe('cholesky decomposition', () => {
    it('decomposes 2x2 positive-definite matrix', () => {
      const A = [[4, 2], [2, 3]];
      const L = cholesky(A);
      // L × Lᵀ ≈ A (with ridge)
      const LLt = matMultiply(L, matTranspose(L));
      expect(LLt[0][0]).toBeCloseTo(A[0][0], 4);
      expect(LLt[0][1]).toBeCloseTo(A[0][1], 4);
      expect(LLt[1][1]).toBeCloseTo(A[1][1], 4);
    });

    it('decomposes 3x3 positive-definite matrix', () => {
      const A = [[4, 2, 1], [2, 5, 3], [1, 3, 6]];
      const L = cholesky(A);
      const LLt = matMultiply(L, matTranspose(L));
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          expect(LLt[i][j]).toBeCloseTo(A[i][j], 4);
        }
      }
    });
  });

  describe('choleskySolve', () => {
    it('solves Ax = b', () => {
      const A = [[4, 2], [2, 3]];
      const b = [8, 7];
      const L = cholesky(A);
      const x = choleskySolve(L, b);
      // Verify: A × x ≈ b
      const Ax = matMultiply(A, x.map(v => [v]));
      expect(Ax[0][0]).toBeCloseTo(b[0], 4);
      expect(Ax[1][0]).toBeCloseTo(b[1], 4);
    });
  });

  describe('matInverse', () => {
    it('A × A⁻¹ = I', () => {
      const A = [[4, 2], [2, 3]];
      const Ainv = matInverse(A);
      const product = matMultiply(A, Ainv);
      const I = matIdentity(2);
      for (let i = 0; i < 2; i++) {
        for (let j = 0; j < 2; j++) {
          expect(product[i][j]).toBeCloseTo(I[i][j], 4);
        }
      }
    });

    it('works for 3x3', () => {
      const A = [[4, 2, 1], [2, 5, 3], [1, 3, 6]];
      const Ainv = matInverse(A);
      const product = matMultiply(A, Ainv);
      const I = matIdentity(3);
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          expect(product[i][j]).toBeCloseTo(I[i][j], 4);
        }
      }
    });
  });
});
