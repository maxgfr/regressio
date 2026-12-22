import { LinearDesign } from "../core/design";
import type { BaseModelOptions, DataInput, DataVector } from "../types";
import { BaseRegression } from "./base";
import { validateTargets } from "./input-validation";

export class LinearRegression extends BaseRegression {
  constructor(options: BaseModelOptions = {}) {
    super(options);
  }

  fit(X: DataInput, y: DataVector): this {
    const Xmat = this.normalizeInput(X);
    validateTargets(y, Xmat.length);

    const design = new LinearDesign(Xmat, { fitIntercept: this._fitIntercept });
    this.completeFit(Xmat, y, design.fit(y));
    return this;
  }

  predict(X: DataInput): DataVector {
    return this.predictLinearRows(this.validatePredictInput(X));
  }
}
