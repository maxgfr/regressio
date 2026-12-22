import { engineCoordinateDescent } from "../core/engine";
import { isConstantColumn } from "../preprocessing/scaling";
import type { DataInput, DataMatrix, DataVector, LassoOptions } from "../types";
import { BaseRegression } from "./base";
import { validatePenalty } from "./input-validation";

export class LassoRegression extends BaseRegression {
  protected _alpha: number;
  protected _maxIterations: number;
  protected _tolerance: number;

  constructor(options: LassoOptions = {}) {
    super(options);
    this._alpha = options.alpha ?? 1.0;
    validatePenalty(this._alpha);
    this._maxIterations = options.maxIterations ?? 1000;
    this._tolerance = options.tolerance ?? 1e-4;
  }

  fit(X: DataInput, y: DataVector): this {
    const Xmat = this.normalizeInput(X);
    this.validateFitInput(Xmat, y);

    this._X = Xmat;
    this._y = y;

    const n = Xmat.length;
    const p = Xmat[0]!.length;

    // WASM fast path — full coordinate descent in Rust
    const xFlat = new Float64Array(n * p);
    for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) xFlat[i * p + j] = Xmat[i]![j]!;

    const wasmResult = engineCoordinateDescent(
      xFlat,
      new Float64Array(y),
      this._alpha,
      this.getL1Ratio(),
      this._maxIterations,
      this._tolerance,
      n,
      p,
      this._fitIntercept,
    );
    if (wasmResult) {
      this._intercept = wasmResult[0]!;
      this._coefficients = Array.from(wasmResult.slice(1));
      this.completeFit(Xmat);
      return this;
    }

    // TypeScript fallback
    const { Xstd, xMeans, xStds, yMean } = this.standardize(Xmat, y);
    const yCentered = y.map((yi) => yi - yMean);

    const beta = new Float64Array(p);
    const residual = new Float64Array(yCentered);
    // The coefficients are in units of y: on a target of 1e-6, 1e-4 would stop the first sweep.
    const yScale = Math.sqrt(yCentered.reduce((sum, yi) => sum + yi * yi, 0) / n);
    const tolerance = this._tolerance * Math.min(1, yScale);

    const colNormsSq = new Float64Array(p);
    for (let j = 0; j < p; j++) {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        sum += Xstd[i]![j]! * Xstd[i]![j]!;
      }
      colNormsSq[j] = sum;
    }

    for (let iter = 0; iter < this._maxIterations; iter++) {
      let maxChange = 0;

      for (let j = 0; j < p; j++) {
        if (xStds[j] === 0) continue;
        const oldBeta = beta[j]!;

        let rho = 0;
        for (let i = 0; i < n; i++) {
          rho += Xstd[i]![j]! * (residual[i]! + oldBeta * Xstd[i]![j]!);
        }

        beta[j] = this.coordinateUpdate(rho, colNormsSq[j]!, n, j);

        const change = beta[j]! - oldBeta;
        if (change !== 0) {
          for (let i = 0; i < n; i++) {
            residual[i] -= change * Xstd[i]![j]!;
          }
        }

        maxChange = Math.max(maxChange, Math.abs(change));
      }

      if (maxChange <= tolerance) break;
    }

    this._coefficients = Array.from(beta).map((bj, j) => {
      const std = xStds[j]!;
      return std > 0 ? bj / std : 0;
    });
    this._intercept = this._fitIntercept
      ? yMean - this._coefficients.reduce((sum, bj, j) => sum + bj * xMeans[j]!, 0)
      : 0;

    this.completeFit(Xmat);
    return this;
  }

  protected getL1Ratio(): number {
    return 1.0;
  }

  predict(X: DataInput): DataVector {
    return this.predictLinearRows(this.validatePredictInput(X));
  }

  protected coordinateUpdate(rho: number, colNormSq: number, n: number, _j: number): number {
    return this.softThreshold(rho, n * this._alpha) / colNormSq;
  }

  protected softThreshold(rho: number, lambda: number): number {
    if (rho < -lambda) return rho + lambda;
    if (rho > lambda) return rho - lambda;
    return 0;
  }

  /**
   * Columns scaled to unit spread around their mean; around zero without an intercept, since
   * nothing in the model could then absorb the shift.
   */
  protected standardize(
    X: DataMatrix,
    y: DataVector,
  ): { Xstd: DataMatrix; xMeans: number[]; xStds: number[]; yMean: number } {
    const n = X.length;
    const p = X[0]!.length;
    const xMeans: number[] = [];
    const xStds: number[] = [];

    // Compute means
    for (let j = 0; j < p; j++) {
      let sum = 0;
      for (let i = 0; i < n; i++) sum += X[i]![j]!;
      xMeans.push(this._fitIntercept ? sum / n : 0);
    }

    // Compute stds
    for (let j = 0; j < p; j++) {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const diff = X[i]![j]! - xMeans[j]!;
        sum += diff * diff;
      }
      xStds.push(this._fitIntercept && isConstantColumn(X, j) ? 0 : Math.sqrt(sum / n));
    }

    // Standardize
    const Xstd: DataMatrix = X.map((row) =>
      row.map((val, j) => {
        const std = xStds[j]!;
        return std > 0 ? (val - xMeans[j]!) / std : 0;
      }),
    );

    let yMean = 0;
    for (let i = 0; i < n; i++) yMean += y[i]!;
    yMean = this._fitIntercept ? yMean / n : 0;

    return { Xstd, xMeans, xStds, yMean };
  }
}
