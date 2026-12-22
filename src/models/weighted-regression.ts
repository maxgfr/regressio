import { LinearDesign } from "../core/design";
import type { DataInput, DataVector, WeightedOptions } from "../types";
import { BaseRegression } from "./base";
import { validateTargets } from "./input-validation";

export class WeightedRegression extends BaseRegression {
  private _weights: DataVector | undefined;

  constructor(options: WeightedOptions = {}) {
    super(options);
    this._weights = options.weights;
  }

  fit(X: DataInput, y: DataVector, weights?: DataVector): this {
    const Xmat = this.normalizeInput(X);
    validateTargets(y, Xmat.length);

    const w = weights ?? this._weights;
    if (!w) throw new Error("Weights must be provided either in constructor or fit()");
    if (w.length !== y.length) {
      throw new Error(`Weights length (${w.length}) must match y length (${y.length})`);
    }

    if (!w.every((wi) => Number.isFinite(wi) && wi >= 0)) {
      throw new Error("Weights must be finite and not negative");
    }

    const design = new LinearDesign(Xmat, { fitIntercept: this._fitIntercept, weights: w });
    this.completeFit(Xmat, y, design.fit(y), undefined, [...w]);
    return this;
  }

  predict(X: DataInput): DataVector {
    return this.predictLinearRows(this.validatePredictInput(X));
  }
}
