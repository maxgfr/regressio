import { svd } from "../core/decompositions";
import { LinearDesign } from "../core/design";
import { engineCorrelationMatrix, engineVIF } from "../core/engine";
import { Matrix } from "../core/matrix";
import { scaleColumns } from "../core/scale";
import { normalizeModelInput } from "../models/input-validation";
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
  normalizeModelInput(X);
  const n = X.length;
  const p = X[0]!.length;
  if (p < 2) return [1];

  // WASM fast path — same computation in Rust
  const xFlat = new Float64Array(n * p);
  for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) xFlat[i * p + j] = X[i]![j]!;
  const wasmResult = engineVIF(xFlat, n, p);
  if (wasmResult) return Array.from(wasmResult);

  // TypeScript fallback. A constant feature is part of the intercept and inflates nothing.
  const { scales } = scaleColumns(X, true);
  const varying = scales.map((_, j) => j).filter((j) => scales[j]! > 0);
  const result = new Array<number>(p).fill(1);
  try {
    const design = new LinearDesign(
      X.map((row) => varying.map((j) => row[j]!)),
      { fitIntercept: true },
    );
    design.varianceInflation().forEach((value, i) => {
      result[varying[i]!] = value;
    });
  } catch {
    return new Array<number>(p).fill(Infinity);
  }
  return result;
}

/**
 * Compute pairwise Pearson correlation matrix.
 * Returns p×p matrix of correlations.
 */
export function correlationMatrix(X: DataMatrix): number[][] {
  normalizeModelInput(X);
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
  const { columns } = scaleColumns(X, true);
  return columns.map((a, j1) =>
    columns.map((b, j2) =>
      j1 === j2 ? 1 : a.reduce((sum, value, i) => sum + value * b[i]!, 0) / n,
    ),
  );
}

/**
 * Compute the condition number of X: κ = σ_max / σ_min.
 * κ > 30 signals potential numerical instability from multicollinearity.
 */
export function conditionNumber(X: DataMatrix): number {
  normalizeModelInput(X);
  const A = Matrix.fromArray(X);
  const { S } = svd(A);
  const sMax = S[0] ?? 1;
  const sMin = S[S.length - 1] ?? 0;
  // Below rounding error of the largest one, a singular value is zero.
  const roundingError = Math.max(A.rows, A.cols) * Number.EPSILON * sMax;
  return sMin > roundingError ? sMax / sMin : Infinity;
}
