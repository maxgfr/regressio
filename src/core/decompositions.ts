import {
  engineCholesky,
  engineEigenvalues,
  engineForwardSubstitution,
  engineQR,
  engineSolveTriangular,
  engineSVD,
  isWasmActive,
} from "./engine";
import { Matrix } from "./matrix";
import { norm2 } from "./scale";

// ---------------------------------------------------------------------------
// QR Decomposition (Householder reflections)
// ---------------------------------------------------------------------------

export interface QRResult {
  Q: Matrix;
  R: Matrix;
}

/**
 * QR decomposition via Householder reflections.
 * For m×n matrix A (m ≥ n), produces Q (m×m orthogonal) and R (m×n upper triangular)
 * such that A = Q·R.
 */
export function qrDecomposition(A: Matrix): QRResult {
  const m = A.rows;
  const n = A.cols;

  // WASM fast path
  if (isWasmActive()) {
    const wasmResult = engineQR(A.data, m, n);
    if (wasmResult) {
      return {
        Q: new Matrix(m, m, wasmResult.Q),
        R: new Matrix(m, n, wasmResult.R),
      };
    }
  }

  const R = A.clone();
  const Q = Matrix.identity(m);
  const minMN = Math.min(m, n);

  for (let k = 0; k < minMN; k++) {
    // Extract column k from row k downward
    const x = new Float64Array(m - k);
    for (let i = 0; i < m - k; i++) {
      x[i] = R.get(k + i, k);
    }

    const xNorm = norm2(x);

    if (xNorm === 0) continue;

    // alpha = -sign(x[0]) * ||x||
    const alpha = x[0]! >= 0 ? -xNorm : xNorm;

    // v = x - alpha * e1
    const v = new Float64Array(x);
    v[0] -= alpha;

    // Normalize v
    const vNorm = norm2(v);
    for (let i = 0; i < v.length; i++) {
      v[i] /= vNorm;
    }

    // Apply reflection to R[k:, k:]: R -= 2 * v * (v^T * R)
    for (let j = k; j < n; j++) {
      let dot = 0;
      for (let i = 0; i < v.length; i++) {
        dot += v[i]! * R.get(k + i, j);
      }
      for (let i = 0; i < v.length; i++) {
        R.set(k + i, j, R.get(k + i, j) - 2 * v[i]! * dot);
      }
    }

    // Apply reflection to Q[:, k:]: Q -= 2 * (Q * v) * v^T
    for (let i = 0; i < m; i++) {
      let dot = 0;
      for (let j = 0; j < v.length; j++) {
        dot += Q.get(i, k + j) * v[j]!;
      }
      for (let j = 0; j < v.length; j++) {
        Q.set(i, k + j, Q.get(i, k + j) - 2 * dot * v[j]!);
      }
    }
  }

  return { Q, R };
}

/** Back-substitution for upper triangular system Rx = b. */
export function backSubstitution(R: Matrix, b: Matrix): Matrix {
  const n = R.cols;

  for (let i = 0; i < n; i++) {
    if (R.get(i, i) === 0) {
      throw new Error("Matrix is singular or near-singular (zero diagonal in R)");
    }
  }

  // WASM fast path
  if (isWasmActive()) {
    const bFlat = new Float64Array(n);
    for (let i = 0; i < n; i++) bFlat[i] = b.get(i, 0);
    const wasmResult = engineSolveTriangular(R.data, bFlat, n);
    if (wasmResult) {
      return Matrix.columnVector(Array.from(wasmResult));
    }
  }

  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = b.get(i, 0);
    for (let j = i + 1; j < n; j++) {
      sum -= R.get(i, j) * x[j]!;
    }
    x[i] = sum / R.get(i, i);
  }
  return Matrix.columnVector(Array.from(x));
}

/** Solve Ax = b via QR: x = R⁻¹(Q^T b). */
export function solveQR(Q: Matrix, R: Matrix, b: Matrix): Matrix {
  const Qtb = Q.transpose().multiply(b);
  // R is m×n, we only need the top n×n part
  const n = R.cols;
  const Rsq = R.submatrix(0, n, 0, n);
  const bTop = Qtb.submatrix(0, n, 0, 1);
  return backSubstitution(Rsq, bTop);
}

// ---------------------------------------------------------------------------
// Cholesky Decomposition
// ---------------------------------------------------------------------------

export interface CholeskyResult {
  L: Matrix;
}

/**
 * Cholesky decomposition: A = L·L^T for symmetric positive-definite A.
 * Returns lower triangular L.
 */
export function choleskyDecomposition(A: Matrix): CholeskyResult {
  if (A.rows !== A.cols) {
    throw new Error("Cholesky: matrix must be square");
  }
  const n = A.rows;

  // WASM fast path
  if (isWasmActive()) {
    const wasmResult = engineCholesky(A.data, n);
    if (wasmResult) {
      if (wasmResult.length === 0) throw new Error("Cholesky: matrix is not positive-definite");
      return { L: new Matrix(n, n, wasmResult) };
    }
  }

  const L = Matrix.zeros(n, n);

  for (let j = 0; j < n; j++) {
    let sum = 0;
    for (let k = 0; k < j; k++) {
      sum += L.get(j, k) * L.get(j, k);
    }
    const diag = A.get(j, j) - sum;
    if (!(diag > 0)) {
      throw new Error("Cholesky: matrix is not positive-definite");
    }
    L.set(j, j, Math.sqrt(diag));

    for (let i = j + 1; i < n; i++) {
      let s = 0;
      for (let k = 0; k < j; k++) {
        s += L.get(i, k) * L.get(j, k);
      }
      L.set(i, j, (A.get(i, j) - s) / L.get(j, j));
    }
  }

  return { L };
}

/** Forward substitution for lower triangular system Ly = b. */
export function forwardSubstitution(L: Matrix, b: Matrix): Matrix {
  const n = L.rows;

  if (isWasmActive()) {
    const bFlat = new Float64Array(n);
    for (let i = 0; i < n; i++) bFlat[i] = b.get(i, 0);
    const wasmResult = engineForwardSubstitution(L.data, bFlat, n);
    if (wasmResult) {
      return Matrix.columnVector(Array.from(wasmResult));
    }
  }

  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let sum = b.get(i, 0);
    for (let j = 0; j < i; j++) {
      sum -= L.get(i, j) * y[j]!;
    }
    y[i] = sum / L.get(i, i);
  }
  return Matrix.columnVector(Array.from(y));
}

/** Solve Ax = b via Cholesky where A = LL^T. Solves Ly = b then L^T x = y. */
export function solveCholesky(L: Matrix, b: Matrix): Matrix {
  const y = forwardSubstitution(L, b);
  return backSubstitution(L.transpose(), y);
}

// ---------------------------------------------------------------------------
// SVD (Singular Value Decomposition)
// One-sided Jacobi method for A = U·S·V^T
// ---------------------------------------------------------------------------

export interface SVDResult {
  U: Matrix;
  S: number[];
  V: Matrix;
}

/**
 * SVD via one-sided Jacobi rotations.
 * A = U·diag(S)·V^T where U is m×k, S has k singular values, V is n×k (k = min(m,n)).
 */
export function svd(A: Matrix): SVDResult {
  const m = A.rows;
  const n = A.cols;
  const k = Math.min(m, n);

  // WASM fast path
  if (isWasmActive()) {
    const wasmResult = engineSVD(A.data, m, n);
    if (wasmResult) {
      return {
        U: new Matrix(m, k, wasmResult.U),
        S: Array.from(wasmResult.S),
        V: new Matrix(n, k, wasmResult.V),
      };
    }
  }

  // Work on a copy: we'll iteratively orthogonalize the columns. The rotations use squares of the
  // entries, which overflow or vanish unless the largest one is brought to 1 first.
  const unit = A.data.reduce((max, value) => Math.max(max, Math.abs(value)), 0) || 1;
  const W = new Matrix(
    m,
    n,
    A.data.map((value) => value / unit),
  );
  const V = Matrix.identity(n);

  const maxIter = 100;
  const tol = 1e-12;

  for (let iter = 0; iter < maxIter; iter++) {
    let converged = true;

    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        // Compute 2x2 subproblem: W^T W columns p,q
        let app = 0;
        let aqq = 0;
        let apq = 0;
        for (let i = 0; i < m; i++) {
          const wp = W.get(i, p);
          const wq = W.get(i, q);
          app += wp * wp;
          aqq += wq * wq;
          apq += wp * wq;
        }

        if (Math.abs(apq) <= tol * Math.sqrt(app) * Math.sqrt(aqq)) continue;
        converged = false;

        // Jacobi rotation angle
        const tau = (aqq - app) / (2 * apq);
        // tau = 0 (columns of equal norm) is a 45° rotation, not none
        const t = (tau < 0 ? -1 : 1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        // Rotate columns p, q in W
        for (let i = 0; i < m; i++) {
          const wp = W.get(i, p);
          const wq = W.get(i, q);
          W.set(i, p, c * wp - s * wq);
          W.set(i, q, s * wp + c * wq);
        }

        // Accumulate V
        for (let i = 0; i < n; i++) {
          const vp = V.get(i, p);
          const vq = V.get(i, q);
          V.set(i, p, c * vp - s * vq);
          V.set(i, q, s * vp + c * vq);
        }
      }
    }

    if (converged) break;
  }

  // The k largest of the n column norms are the singular values: for a wide matrix the
  // rotations may leave them in any column.
  const norms: number[] = [];
  for (let j = 0; j < n; j++) {
    const column = new Float64Array(m);
    for (let i = 0; i < m; i++) column[i] = W.get(i, j);
    norms.push(norm2(column));
  }
  const order = norms
    .map((_, j) => j)
    .sort((a, b) => norms[b]! - norms[a]!)
    .slice(0, k);
  const sortedS = order.map((j) => norms[j]! * unit);
  const sortedU = Matrix.zeros(m, k);
  const sortedV = Matrix.zeros(n, k);
  for (let j = 0; j < k; j++) {
    const source = order[j]!;
    const norm = norms[source]!;
    for (let i = 0; i < m; i++) {
      sortedU.set(i, j, norm > 0 ? W.get(i, source) / norm : 0);
    }
    for (let i = 0; i < n; i++) {
      sortedV.set(i, j, V.get(i, source));
    }
  }

  return { U: sortedU, S: sortedS, V: sortedV };
}

/** Solve Ax = b via SVD: x = V·S⁻¹·U^T·b, with threshold for near-zero singular values. */
export function solveSVD(U: Matrix, S: number[], V: Matrix, b: Matrix): Matrix {
  const threshold = 1e-10 * (S[0] ?? 1);
  const Utb = U.transpose().multiply(b);
  const n = V.cols;
  const x = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const si = i < S.length ? S[i]! : 0;
    if (si > threshold) {
      const coeff = Utb.get(i, 0) / si;
      for (let j = 0; j < n; j++) {
        x[j] += V.get(j, i) * coeff;
      }
    }
  }

  return Matrix.columnVector(Array.from(x));
}

// ---------------------------------------------------------------------------
// Eigenvalues (for symmetric matrices, via Jacobi rotations)
// ---------------------------------------------------------------------------

/**
 * Compute eigenvalues of a symmetric matrix (cyclic Jacobi rotations).
 * Returns eigenvalues sorted in descending order.
 */
export function eigenvalues(A: Matrix): number[] {
  if (A.rows !== A.cols) {
    throw new Error("Eigenvalues: matrix must be square");
  }
  const n = A.rows;
  if (n === 0) return [];
  if (n === 1) return [A.get(0, 0)];

  // WASM fast path
  if (isWasmActive()) {
    const wasmResult = engineEigenvalues(A.data, n);
    if (wasmResult) {
      return Array.from(wasmResult);
    }
  }

  // Cyclic Jacobi: each rotation zeroes one off-diagonal entry; convergence is quadratic and every
  // threshold is relative to the entries it is compared with, so the scale of A does not matter.
  const T = A.clone();
  const maxSweeps = 60;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let rotated = false;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const off = T.get(p, q);
        const dp = T.get(p, p);
        const dq = T.get(q, q);
        if (Math.abs(off) <= Number.EPSILON * Math.sqrt(Math.abs(dp)) * Math.sqrt(Math.abs(dq))) {
          continue;
        }
        const theta = (dq - dp) / (2 * off);
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.hypot(theta, 1));
        if (dp + t * off === dp && dq + t * off === dq) {
          continue;
        }
        rotated = true;
        const c = 1 / Math.hypot(t, 1);
        const s = t * c;
        T.set(p, p, dp - t * off);
        T.set(q, q, dq + t * off);
        T.set(p, q, 0);
        T.set(q, p, 0);
        for (let k = 0; k < n; k++) {
          if (k === p || k === q) continue;
          const kp = T.get(k, p);
          const kq = T.get(k, q);
          const newP = c * kp - s * kq;
          const newQ = s * kp + c * kq;
          T.set(k, p, newP);
          T.set(p, k, newP);
          T.set(k, q, newQ);
          T.set(q, k, newQ);
        }
      }
    }
    if (!rotated) break;
  }

  const eigs = Array.from({ length: n }, (_, i) => T.get(i, i));
  return eigs.sort((a, b) => b - a);
}
