import {
  LinearDesign,
  type LinearFit,
  linearFit,
  predictLinear,
  SingularDesignError,
} from "../core/design";
import { scaleColumns } from "../core/scale";
import type { DataInput, DataMatrix, DataVector, PolynomialOptions } from "../types";
import { BaseRegression } from "./base";
import { validateCount, validateTargets } from "./input-validation";

/** Powers of (x − center) / unit: next to those of x they are neither huge nor nearly collinear. */
interface PowerBasis {
  center: number;
  unit: number;
  fit: LinearFit;
}

export class PolynomialRegression extends BaseRegression {
  private _degree: number;
  private _basis: PowerBasis = {
    center: 0,
    unit: 1,
    fit: { coefficients: [], intercept: 0, means: [], level: 0 },
  };

  constructor(options: PolynomialOptions = {}) {
    super(options);
    this._degree = options.degree ?? 2;
    validateCount("degree", this._degree);
  }

  private expandFeatures(X: DataMatrix, { center, unit }: Omit<PowerBasis, "fit">): DataMatrix {
    return X.map((row) => {
      const u = (row[0]! - center) / unit;
      return Array.from({ length: this._degree }, (_, d) => u ** (d + 1));
    });
  }

  fit(X: DataInput, y: DataVector): this {
    const Xmat = this.normalizeInput(X);
    validateTargets(y, Xmat.length);

    if (Xmat[0]!.length !== 1) {
      throw new Error(
        "PolynomialRegression expects a single feature. Use LinearRegression with manual feature engineering for multiple features.",
      );
    }

    // The powers of x and those of x − center span the same polynomials, given an intercept.
    const { means, scales } = scaleColumns(Xmat, this._fitIntercept);
    if (scales[0] === 0) throw new SingularDesignError();
    // A power of two: dividing by it rounds nothing.
    const basis = { center: means[0]!.center, unit: 2 ** Math.ceil(Math.log2(scales[0]!)) };
    const expanded = this.expandFeatures(Xmat, basis);
    const fit = new LinearDesign(expanded, { fitIntercept: this._fitIntercept }).fit(y);

    const parameters = this._fitIntercept ? [fit.intercept, ...fit.coefficients] : fit.coefficients;
    const raw = this.changeOfBasis(basis).map((row) => dot(row, parameters));
    const [intercept, coefficients] = this._fitIntercept ? [raw[0]!, raw.slice(1)] : [0, raw];
    const origin = coefficients.map(() => ({ center: 0, offset: 0 }));

    this.completeFit(
      Xmat,
      y,
      linearFit(coefficients, origin, intercept),
      predictLinear(fit, expanded),
    );
    this._basis = { ...basis, fit };
    return this;
  }

  predict(X: DataInput): DataVector {
    const Xmat = this.validatePredictInput(X);
    return predictLinear(this._basis.fit, this.expandFeatures(Xmat, this._basis));
  }

  protected override parameterRows(): number[][] {
    const rows = new LinearDesign(this.expandFeatures(this._X, this._basis), {
      fitIntercept: this._fitIntercept,
    }).parameterRows();
    return this.changeOfBasis(this._basis).map((weights) =>
      rows[0]!.map((_, c) =>
        dot(
          weights,
          rows.map((row) => row[c]!),
        ),
      ),
    );
  }

  /**
   * Row m gives the coefficient of xᵐ from those of ((x − center) / unit)ᵈ: C(d, m)·(−center)ᵈ⁻ᵐ / unitᵈ
   * by the binomial theorem. Without an intercept the center is 0 and the powers start at 1.
   */
  private changeOfBasis({ center, unit }: Omit<PowerBasis, "fit">): number[][] {
    const first = this._fitIntercept ? 0 : 1;
    const powers = Array.from({ length: this._degree + 1 - first }, (_, i) => first + i);
    return powers.map((m) =>
      powers.map((d) => {
        if (d < m) return 0;
        let term = unit ** -m;
        // C(d, m) as a product of d − m fractions, each with its share of the powers
        for (let i = 1; i <= d - m; i++) term *= ((m + i) / i) * (-center / unit);
        return term;
      }),
    );
  }
}

function dot(a: number[], b: number[]): number {
  return a.reduce((sum, value, i) => sum + value * b[i]!, 0);
}
