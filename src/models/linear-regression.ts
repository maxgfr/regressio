import { leastSquares } from "../core/decompositions";
import { Matrix } from "../core/matrix";
import type { BaseModelOptions, DataInput, DataVector } from "../types";
import { BaseRegression } from "./base";

export class LinearRegression extends BaseRegression {
  constructor(options: BaseModelOptions = {}) {
    super(options);
  }

  fit(X: DataInput, y: DataVector): this {
    const Xmat = this.normalizeInput(X);
    this.validateFitInput(Xmat, y);

    this._X = Xmat;
    this._y = y;

    const Xdesign = this._fitIntercept ? this.addInterceptColumn(Xmat) : Xmat;
    const betaArray = leastSquares(Matrix.fromArray(Xdesign), y);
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
