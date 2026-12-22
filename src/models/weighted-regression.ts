import { leastSquares } from "../core/decompositions";
import { Matrix } from "../core/matrix";
import type { DataInput, DataVector, WeightedOptions } from "../types";
import { BaseRegression, scaleRows } from "./base";

export class WeightedRegression extends BaseRegression {
  private _weights: DataVector | undefined;

  constructor(options: WeightedOptions = {}) {
    super(options);
    this._weights = options.weights;
  }

  fit(X: DataInput, y: DataVector, weights?: DataVector): this {
    const Xmat = this.normalizeInput(X);
    this.validateFitInput(Xmat, y);

    const w = weights ?? this._weights;
    if (!w) throw new Error("Weights must be provided either in constructor or fit()");
    if (w.length !== y.length) {
      throw new Error(`Weights length (${w.length}) must match y length (${y.length})`);
    }

    if (!w.every((wi) => Number.isFinite(wi) && wi >= 0)) {
      throw new Error("Weights must be finite and not negative");
    }

    this._X = Xmat;
    this._y = y;
    this._sampleWeights = [...w];

    // Transform: multiply each row of X and corresponding y by sqrt(w)
    const Xdesign = this._fitIntercept ? this.addInterceptColumn(Xmat) : Xmat;
    const yWeighted = y.map((yi, i) => yi * Math.sqrt(w[i]!));
    const betaArray = leastSquares(Matrix.fromArray(scaleRows(Xdesign, w)), yWeighted);
    if (this._fitIntercept) {
      this._intercept = betaArray[0]!;
      this._coefficients = betaArray.slice(1);
    } else {
      this._intercept = 0;
      this._coefficients = betaArray;
    }

    this.completeFit(Xmat);
    return this;
  }

  predict(X: DataInput): DataVector {
    return this.predictLinearRows(this.validatePredictInput(X));
  }
}
