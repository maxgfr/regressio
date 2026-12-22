import type { DataMatrix, DataVector } from "../types";
import { type Mean, meanOf, norm2, scaleColumns } from "./scale";

/** The features do not determine the coefficients. */
export class SingularDesignError extends Error {
  /** How far over the limit of 1 the design is (see {@link LinearDesign}). */
  readonly dependence: number;

  constructor(dependence: number = Number.POSITIVE_INFINITY) {
    super("Matrix is singular or near-singular (constant or collinear features)");
    this.dependence = dependence;
  }
}

/**
 * A fitted linear predictor. `coefficients` and `intercept` are the ones of the features as given;
 * predictions are computed around the means instead, because the intercept of features that are far
 * from zero is a large number that has lost the digits of the small ones.
 */
export interface LinearFit {
  coefficients: number[];
  intercept: number;
  means: Mean[];
  /** Prediction at the mean of the features. */
  level: number;
}

/** `coefficients` are per unit of the features, `level` is the prediction at their means. */
export function linearFit(coefficients: number[], means: Mean[], level: number): LinearFit {
  let intercept = level;
  coefficients.forEach((b, j) => {
    intercept -= b * means[j]!.center;
  });
  coefficients.forEach((b, j) => {
    intercept -= b * means[j]!.offset;
  });
  if (![intercept, ...coefficients].every(Number.isFinite)) {
    throw new Error("The coefficients are too large for a number: rescale the features or y");
  }
  return { coefficients, intercept, means, level };
}

export function predictLinear(
  { coefficients, means, level }: LinearFit,
  X: DataMatrix,
): DataVector {
  return X.map((row) => {
    let sum = level;
    for (let j = 0; j < coefficients.length; j++) {
      const { center, offset } = means[j]!;
      sum += coefficients[j]! * (row[j]! - center - offset);
    }
    return sum;
  });
}

/**
 * Rounding error of the factorization, relative to the norm of a column. Each projection sums n
 * products, so it grows with n: up to about 0.4·n·ε for a full set of dummies.
 */
function factorizationError(n: number): number {
  return Math.max(1e-12, 10 * n * Number.EPSILON);
}

export interface DesignOptions {
  fitIntercept: boolean;
  weights?: DataVector;
  /** Ridge penalty on the squared coefficients. */
  penalty?: number;
}

/**
 * Least squares on the columns of X, centered when there is an intercept and scaled to unit norm,
 * by Householder reflections. The n×n matrix Q is never formed.
 *
 * The constructor throws when X does not determine the coefficients: fewer rows than parameters, a
 * constant feature, or a feature that is a combination of the others. The last two cannot be told
 * from a tiny pivot, whose size depends on the order of the columns. What is asked instead is
 * whether columns that differ from these ones by rounding error could be dependent. With at most
 * η_j of error in column j that takes Σ η_j·‖row j of R⁻¹‖ ≥ 1, a sum that does not depend on the
 * order, the units or the origin of the features.
 */
export class LinearDesign {
  /** Σ η_j·‖row j of R⁻¹‖: the design is accepted below 1. */
  readonly dependence: number;
  private readonly fitIntercept: boolean;
  private readonly weights: DataVector | undefined;
  private readonly total: number;
  private readonly means: Mean[];
  /** Features that are not constant: the others only reach this point under a penalty. */
  private readonly active: number[];
  /** Norm of each active column before scaling. */
  private readonly units: number[];
  private readonly reflectors: Float64Array[] = [];
  /** Upper triangular, by column: `R[j][i]`, i ≤ j. */
  private readonly R: number[][] = [];
  /** R⁻¹ by row: `inverse[i][j]`, zero for j < i. */
  private readonly inverse: number[][];

  constructor(X: DataMatrix, { fitIntercept, weights, penalty = 0 }: DesignOptions) {
    const n = X.length;
    const p = X[0]!.length;
    // An observation of weight zero takes no part in the fit.
    const used = weights ? weights.filter((w) => w > 0).length : n;
    const parameters = p + (fitIntercept ? 1 : 0);
    if (used < (penalty > 0 ? 1 : parameters)) {
      throw new Error(`Not enough observations: ${used} rows for ${parameters} parameters`);
    }
    this.fitIntercept = fitIntercept;
    this.weights = weights;
    this.total = weights ? weights.reduce((sum, w) => sum + w, 0) : n;

    const { columns, means, scales, noise } = scaleColumns(X, fitIntercept, weights);
    this.means = means;
    this.active = scales.map((_, j) => j).filter((j) => scales[j]! > 0);
    if (this.active.length < p && !(penalty > 0)) throw new SingularDesignError();

    // A ridge penalty is one more observation per feature: √penalty for it, 0 for the others and y.
    const k = this.active.length;
    const rows = penalty > 0 ? n + k : n;
    const root = Math.sqrt(this.total);
    this.units = this.active.map((j) => Math.hypot(scales[j]! * root, Math.sqrt(penalty)));
    const design = this.active.map((j, a) => {
      const column = new Float64Array(rows);
      const ratio = scales[j]! / this.units[a]!;
      for (let i = 0; i < n; i++) {
        column[i] = columns[j]![i]! * ratio * (weights ? Math.sqrt(weights[i]!) : 1);
      }
      if (penalty > 0) column[n + a] = Math.sqrt(penalty) / this.units[a]!;
      return column;
    });

    for (let j = 0; j < k; j++) {
      const below = design[j]!.subarray(j);
      const norm = norm2(below);
      if (!(norm > 0)) throw new SingularDesignError();
      const alpha = below[0]! >= 0 ? -norm : norm;
      const v = Float64Array.from(below);
      v[0] -= alpha;
      const vNorm = norm2(v);
      for (let i = 0; i < v.length; i++) v[i] /= vNorm;
      this.reflectors.push(v);
      for (let c = j + 1; c < k; c++) reflect(v, design[c]!.subarray(j));
      this.R.push([...design[j]!.subarray(0, j), alpha]);
    }

    this.inverse = invertUpperTriangular(this.R);
    this.dependence = this.active.reduce((sum, j, a) => {
      const error = factorizationError(n) + (noise[j]! * root) / this.units[a]!;
      return sum + error * norm2(this.inverse[a]!);
    }, 0);
    if (!(this.dependence < 1)) throw new SingularDesignError(this.dependence);
  }

  /** Coefficients that minimise Σ w·(y − ŷ)² + penalty·Σ b². */
  fit(y: DataVector): LinearFit {
    const n = y.length;
    const mean = this.fitIntercept ? meanOf(y, this.weights) : { center: 0, offset: 0 };
    const k = this.active.length;
    const rhs = new Float64Array(k > 0 ? Math.max(n, this.reflectors[0]!.length) : n);
    for (let i = 0; i < n; i++) {
      rhs[i] =
        (y[i]! - mean.center - mean.offset) * (this.weights ? Math.sqrt(this.weights[i]!) : 1);
    }
    this.reflectors.forEach((v, j) => {
      reflect(v, rhs.subarray(j));
    });

    const coefficients = new Array<number>(this.means.length).fill(0);
    const scaled = new Float64Array(k);
    for (let i = k - 1; i >= 0; i--) {
      let sum = rhs[i]!;
      for (let j = i + 1; j < k; j++) sum -= this.R[j]![i]! * scaled[j]!;
      scaled[i] = sum / this.R[i]![i]!;
      coefficients[this.active[i]!] = scaled[i]! / this.units[i]!;
    }
    return linearFit(coefficients, this.means, mean.center + mean.offset);
  }

  /**
   * One row per parameter (the intercept first): the covariance of two of them is σ² times the dot
   * product of their rows.
   */
  parameterRows(): number[][] {
    const slopes = this.inverse.map((row, a) => row.map((value) => value / this.units[a]!));
    if (!this.fitIntercept) return slopes;
    const intercept = [1 / Math.sqrt(this.total)];
    for (let c = 0; c < this.active.length; c++) {
      let sum = 0;
      slopes.forEach((row, a) => {
        const { center, offset } = this.means[this.active[a]!]!;
        sum -= row[c]! * (center + offset);
      });
      intercept.push(sum);
    }
    return [intercept, ...slopes.map((row) => [0, ...row])];
  }

  /** x₀ᵀ(XᵀWX)⁻¹x₀, intercept included: the variance of the prediction at x₀, over σ². */
  leverage(row: number[]): number {
    const z: number[] = [];
    let h = this.fitIntercept ? 1 / this.total : 0;
    for (let a = 0; a < this.active.length; a++) {
      const j = this.active[a]!;
      const { center, offset } = this.means[j]!;
      let sum = (row[j]! - center - offset) / this.units[a]!;
      for (let c = 0; c < a; c++) sum -= this.R[a]![c]! * z[c]!;
      z.push(sum / this.R[a]![a]!);
      h += z[a]! * z[a]!;
    }
    return h;
  }

  /** 1 / (1 − R²) of the regression of each feature on the others. */
  varianceInflation(): number[] {
    return this.inverse.map((row) => norm2(row) ** 2);
  }
}

/** x −= 2·v·(vᵀx), v a unit vector. */
function reflect(v: Float64Array, x: Float64Array): void {
  let dot = 0;
  for (let i = 0; i < v.length; i++) dot += v[i]! * x[i]!;
  for (let i = 0; i < v.length; i++) x[i] -= 2 * v[i]! * dot;
}

function invertUpperTriangular(R: number[][]): number[][] {
  const k = R.length;
  const inverse = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  for (let j = 0; j < k; j++) {
    for (let i = j; i >= 0; i--) {
      let sum = i === j ? 1 : 0;
      for (let c = i + 1; c <= j; c++) sum -= R[c]![i]! * inverse[c]![j]!;
      inverse[i]![j] = sum / R[i]![i]!;
    }
  }
  return inverse;
}
