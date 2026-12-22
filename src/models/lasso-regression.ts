import { linearFit } from "../core/design";
import { engineCoordinateDescent } from "../core/engine";
import { meanOf, norm2, scaleColumns } from "../core/scale";
import type { DataInput, DataVector, LassoOptions } from "../types";
import { BaseRegression } from "./base";
import { validatePenalty, validateTargets } from "./input-validation";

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
    validateTargets(y, Xmat.length);

    const n = Xmat.length;
    const { columns, means, scales } = scaleColumns(Xmat, this._fitIntercept);
    const p = columns.length;
    const yMean = this._fitIntercept ? meanOf(y) : { center: 0, offset: 0 };
    const residual = Float64Array.from(y, (yi) => yi - yMean.center - yMean.offset);
    // The coefficients are in units of y: on a target of 1e-6, 1e-4 would stop the first sweep.
    const tolerance = this._tolerance * Math.min(1, norm2(residual) / Math.sqrt(n));

    // WASM fast path — full coordinate descent in Rust
    const flat = new Float64Array(n * p);
    columns.forEach((column, j) => {
      flat.set(column, j * n);
    });
    const beta =
      engineCoordinateDescent(
        flat,
        residual,
        this._alpha,
        this.getL1Ratio(),
        this._maxIterations,
        tolerance,
        n,
        p,
      ) ?? this.coordinateDescent(columns, residual, tolerance);

    const coefficients = scales.map((scale, j) => (scale > 0 ? beta[j]! / scale : 0));
    this.completeFit(Xmat, y, linearFit(coefficients, means, yMean.center + yMean.offset));
    return this;
  }

  /** TypeScript fallback. Overwrites `residual`, which starts as the centered target. */
  private coordinateDescent(
    columns: Float64Array[],
    residual: Float64Array,
    tolerance: number,
  ): Float64Array {
    const n = residual.length;
    const p = columns.length;
    const beta = new Float64Array(p);
    const colNormsSq = columns.map((column) => column.reduce((sum, value) => sum + value ** 2, 0));

    for (let iter = 0; iter < this._maxIterations; iter++) {
      let maxChange = 0;

      for (let j = 0; j < p; j++) {
        if (colNormsSq[j] === 0) continue;
        const column = columns[j]!;
        const oldBeta = beta[j]!;

        let rho = 0;
        for (let i = 0; i < n; i++) {
          rho += column[i]! * (residual[i]! + oldBeta * column[i]!);
        }

        beta[j] = this.coordinateUpdate(rho, colNormsSq[j]!, n, j);

        const change = beta[j]! - oldBeta;
        if (change !== 0) {
          for (let i = 0; i < n; i++) {
            residual[i] -= change * column[i]!;
          }
        }

        maxChange = Math.max(maxChange, Math.abs(change));
      }

      if (maxChange <= tolerance) break;
    }

    return beta;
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
}
