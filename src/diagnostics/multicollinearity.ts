import { invertUpperTriangular, reduceDesign, svd } from "../core/decompositions";
import { engineCorrelationMatrix, engineVIF } from "../core/engine";
import { Matrix } from "../core/matrix";
import { isConstantColumn } from "../preprocessing/scaling";
import type { DataMatrix } from "../types";

/**
 * Compute Variance Inflation Factor for each feature.
 * VIF_j = 1 / (1 - R²_j) where R²_j is from regressing x_j on all other x's.
 * Equivalently, VIF_j = (C⁻¹)_{jj} where C is the correlation matrix. C itself is not formed: it
 * squares the data, so its rounding error hides the difference between an exact combination of
 * features, which gives Infinity for all of them, and a near one.
 * VIF > 10 signals multicollinearity.
 */
export function vif(X: DataMatrix): number[] {
  const n = X.length;
  const p = X[0]!.length;
  if (p < 2) return [1];

  // WASM fast path — same computation in Rust
  const xFlat = new Float64Array(n * p);
  for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) xFlat[i * p + j] = X[i]![j]!;
  const wasmResult = engineVIF(xFlat, n, p);
  if (wasmResult) return Array.from(wasmResult);

  // TypeScript fallback — for the design [1, X] = Q·R, VIF_j is the squared norm of row j of R⁻¹
  // times that of column j of R without the intercept row, the centered sum of squares of x_j.
  // A constant feature is part of the intercept and inflates nothing.
  const varying = Array.from({ length: p }, (_, j) => j).filter((j) => !isConstantColumn(X, j));
  const design = Matrix.fromArray(X.map((row) => [1, ...varying.map((j) => row[j]!)]));
  let R: Matrix;
  try {
    R = reduceDesign(design).R;
  } catch {
    return new Array<number>(p).fill(Infinity);
  }
  const rows = invertUpperTriangular(R).toArray();
  const columns = R.transpose().toArray();
  const result = new Array<number>(p).fill(1);
  varying.forEach((feature, i) => {
    result[feature] = (Math.hypot(...rows[i + 1]!) * Math.hypot(...columns[i + 1]!.slice(1))) ** 2;
  });
  return result;
}

/**
 * Compute pairwise Pearson correlation matrix.
 * Returns p×p matrix of correlations.
 */
export function correlationMatrix(X: DataMatrix): number[][] {
  const n = X.length;
  const p = X[0]!.length;

  // WASM fast path
  const xFlat = new Float64Array(n * p);
  for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) xFlat[i * p + j] = X[i]![j]!;
  const wasmResult = engineCorrelationMatrix(xFlat, n, p);
  if (wasmResult) {
    const corr: number[][] = [];
    for (let j1 = 0; j1 < p; j1++) {
      const row: number[] = [];
      for (let j2 = 0; j2 < p; j2++) {
        row.push(wasmResult[j1 * p + j2]!);
      }
      corr.push(row);
    }
    return corr;
  }

  // TypeScript fallback
  const means: number[] = [];
  for (let j = 0; j < p; j++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += X[i]![j]!;
    means.push(sum / n);
  }

  const stds: number[] = [];
  for (let j = 0; j < p; j++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const diff = X[i]![j]! - means[j]!;
      sum += diff * diff;
    }
    stds.push(isConstantColumn(X, j) ? 0 : Math.sqrt(sum / n));
  }

  const corr: number[][] = [];
  for (let j1 = 0; j1 < p; j1++) {
    const row: number[] = [];
    for (let j2 = 0; j2 < p; j2++) {
      if (j1 === j2) {
        row.push(1);
      } else if (stds[j1] === 0 || stds[j2] === 0) {
        row.push(0);
      } else {
        let sum = 0;
        for (let i = 0; i < n; i++) {
          sum += ((X[i]![j1]! - means[j1]!) / stds[j1]!) * ((X[i]![j2]! - means[j2]!) / stds[j2]!);
        }
        row.push(sum / n);
      }
    }
    corr.push(row);
  }

  return corr;
}

/**
 * Compute the condition number of X: κ = σ_max / σ_min.
 * κ > 30 signals potential numerical instability from multicollinearity.
 */
export function conditionNumber(X: DataMatrix): number {
  const A = Matrix.fromArray(X);
  const { S } = svd(A);
  const sMax = S[0] ?? 1;
  const sMin = S[S.length - 1] ?? 0;
  // Below rounding error of the largest one, a singular value is zero.
  const roundingError = Math.max(A.rows, A.cols) * Number.EPSILON * sMax;
  return sMin > roundingError ? sMax / sMin : Infinity;
}
