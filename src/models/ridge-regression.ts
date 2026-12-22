import { LinearDesign, SingularDesignError } from "../core/design";
import type { DataInput, DataMatrix, DataVector, RegularizedOptions } from "../types";
import { BaseRegression } from "./base";
import { validatePenalty, validateTargets } from "./input-validation";

export class RidgeRegression extends BaseRegression {
  private _alpha: number;

  constructor(options: RegularizedOptions = {}) {
    super(options);
    this._alpha = options.alpha ?? 1.0;
    validatePenalty(this._alpha);
  }

  fit(X: DataInput, y: DataVector): this {
    const Xmat = this.normalizeInput(X);
    validateTargets(y, Xmat.length);

    // The intercept is not penalized: it absorbs any shift of X and y.
    this.completeFit(Xmat, y, this.penalizedDesign(Xmat).fit(y));
    return this;
  }

  private penalizedDesign(X: DataMatrix): LinearDesign {
    try {
      return new LinearDesign(X, { fitIntercept: this._fitIntercept, penalty: this._alpha });
    } catch (error) {
      if (!(error instanceof SingularDesignError)) throw error;
      throw new Error(
        `XᵀX + alpha·I is not positive-definite (constant or collinear features, alpha = ${this._alpha}): raise alpha`,
      );
    }
  }

  predict(X: DataInput): DataVector {
    return this.predictLinearRows(this.validatePredictInput(X));
  }
}
