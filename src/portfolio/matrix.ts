/**
 * Small matrix utilities for portfolio optimization.
 * All matrices are number[][] (row-major). Designed for n ≤ 20.
 */

export function matCreate(rows: number, cols: number, fill = 0): number[][] {
  return Array.from({ length: rows }, () => new Array(cols).fill(fill));
}

export function matIdentity(n: number): number[][] {
  const m = matCreate(n, n);
  for (let i = 0; i < n; i++) m[i][i] = 1;
  return m;
}

export function matDiag(v: number[]): number[][] {
  const n = v.length;
  const m = matCreate(n, n);
  for (let i = 0; i < n; i++) m[i][i] = v[i];
  return m;
}

export function matGetDiag(A: number[][]): number[] {
  const n = Math.min(A.length, A[0]?.length ?? 0);
  const d: number[] = [];
  for (let i = 0; i < n; i++) d.push(A[i][i]);
  return d;
}

export function matTrace(A: number[][]): number {
  let t = 0;
  const n = Math.min(A.length, A[0]?.length ?? 0);
  for (let i = 0; i < n; i++) t += A[i][i];
  return t;
}

export function matTranspose(A: number[][]): number[][] {
  const rows = A.length;
  const cols = A[0]?.length ?? 0;
  const T = matCreate(cols, rows);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      T[j][i] = A[i][j];
    }
  }
  return T;
}

export function matScale(A: number[][], s: number): number[][] {
  return A.map(row => row.map(v => v * s));
}

export function matAdd(A: number[][], B: number[][]): number[][] {
  return A.map((row, i) => row.map((v, j) => v + B[i][j]));
}

export function matMultiply(A: number[][], B: number[][]): number[][] {
  const m = A.length;
  const n = B[0].length;
  const p = B.length;
  const C = matCreate(m, n);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let k = 0; k < p; k++) s += A[i][k] * B[k][j];
      C[i][j] = s;
    }
  }
  return C;
}

/**
 * Cholesky decomposition: A = L × Lᵀ.
 * Auto-applies relative ridge if matrix is near-singular.
 */
export function cholesky(A: number[][]): number[][] {
  const n = A.length;
  const L = matCreate(n, n);

  // Copy and apply relative ridge for numerical stability
  const M = A.map(row => [...row]);
  const ridge = 1e-8 * matTrace(M) / n;
  for (let i = 0; i < n; i++) M[i][i] += ridge;

  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = 0;
      for (let k = 0; k < j; k++) s += L[i][k] * L[j][k];
      if (i === j) {
        const diag = M[i][i] - s;
        if (diag <= 0) {
          throw new Error(`Cholesky failed: matrix not positive definite at index ${i}`);
        }
        L[i][j] = Math.sqrt(diag);
      } else {
        L[i][j] = (M[i][j] - s) / L[j][j];
      }
    }
  }
  return L;
}

/** Solve Lx = b where L is lower triangular. */
function forwardSubstitute(L: number[][], b: number[]): number[] {
  const n = b.length;
  const x = new Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < i; j++) s += L[i][j] * x[j];
    x[i] = (b[i] - s) / L[i][i];
  }
  return x;
}

/** Solve Uᵀx = b where U is upper triangular (Lᵀ). */
function backSubstitute(Lt: number[][], b: number[]): number[] {
  const n = b.length;
  const x = new Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = 0;
    for (let j = i + 1; j < n; j++) s += Lt[j][i] * x[j];
    x[i] = (b[i] - s) / Lt[i][i];
  }
  return x;
}

/** Solve Ax = b via Cholesky decomposition. */
export function choleskySolve(L: number[][], b: number[]): number[] {
  const y = forwardSubstitute(L, b);
  return backSubstitute(L, y);
}

/** Matrix inverse via Cholesky (symmetric positive-definite only). */
export function matInverse(A: number[][]): number[][] {
  const n = A.length;
  const L = cholesky(A);
  const inv = matCreate(n, n);
  for (let j = 0; j < n; j++) {
    const e = new Array(n).fill(0);
    e[j] = 1;
    const col = choleskySolve(L, e);
    for (let i = 0; i < n; i++) inv[i][j] = col[i];
  }
  return inv;
}
