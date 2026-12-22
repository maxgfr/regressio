import type { DataInput, DataVector, RobustOptions } from "../types";
import { BaseRegression } from "./base";
import { LinearRegression } from "./linear-regression";
import { WeightedRegression } from "./weighted-regression";

export class RobustRegression extends BaseRegression {
  private _method: "huber" | "tukey";
  private _tuningConstant: number;
  private _maxIterations: number;
  private _tolerance: number;

  constructor(options: RobustOptions = {}) {
    super(options);
    this._method = options.method ?? "huber";
    this._tuningConstant = options.tuningConstant ?? (this._method === "huber" ? 1.345 : 4.685);
    this._maxIterations = options.maxIterations ?? 50;
    this._tolerance = options.tolerance ?? 1e-4;
  }

  fit(X: DataInput, y: DataVector): this {
    const Xmat = this.normalizeInput(X);
    this.validateFitInput(Xmat, y);

    this._X = Xmat;
    this._y = y;

    // Step 1: Initial OLS fit
    const ols = new LinearRegression({ fitIntercept: this._fitIntercept });
    ols.fit(Xmat, y);
    this._coefficients = ols.coefficients;
    this._intercept = ols.intercept;

    // Scale floor for a fit that is exact on most points, in the units of y
    const yMax = y.reduce((max, yi) => Math.max(max, Math.abs(yi)), 0);
    const scaleFloor = 1e-10 * Math.min(1, yMax) || 1e-10;
    // Coefficients may be tiny (large x, small y): small steps mean convergence only next to them.
    const tolerance = (previous: number) => this._tolerance * Math.min(1, Math.abs(previous));

    // IRLS loop
    for (let iter = 0; iter < this._maxIterations; iter++) {
      const prevCoeffs = [...this._coefficients];
      const prevIntercept = this._intercept;

      // Compute residuals
      const yHat = this.predictLinearRows(Xmat);
      const residuals = y.map((yi, i) => yi - yHat[i]!);

      // Estimate scale: MAD (median absolute deviation from median) / 0.6745
      const sortedResiduals = [...residuals].sort((a, b) => a - b);
      const residualMedian = median(sortedResiduals);
      const absDeviations = residuals
        .map((r) => Math.abs(r - residualMedian))
        .sort((a, b) => a - b);
      const mad = median(absDeviations);
      const scale = Math.max(mad / 0.6745, scaleFloor);

      // Compute weights
      const weights = residuals.map((r) => {
        const u = r / scale;
        return this._method === "huber"
          ? huberWeight(u, this._tuningConstant)
          : tukeyWeight(u, this._tuningConstant);
      });

      // Refit with WLS
      const wls = new WeightedRegression({ fitIntercept: this._fitIntercept });
      wls.fit(Xmat, y, weights);
      this._coefficients = wls.coefficients;
      this._intercept = wls.intercept;

      // Check convergence
      const converged =
        Math.abs(this._intercept - prevIntercept) <= tolerance(prevIntercept) &&
        this._coefficients.every(
          (coefficient, j) => Math.abs(coefficient - prevCoeffs[j]!) <= tolerance(prevCoeffs[j]!),
        );
      if (converged) break;
    }

    this.completeFit(Xmat);
    return this;
  }

  predict(X: DataInput): DataVector {
    return this.predictLinearRows(this.validatePredictInput(X));
  }
}

function huberWeight(u: number, k: number): number {
  return Math.abs(u) <= k ? 1 : k / Math.abs(u);
}

function tukeyWeight(u: number, k: number): number {
  if (Math.abs(u) > k) return 0;
  const t = 1 - (u / k) ** 2;
  return t * t;
}

function median(sorted: number[]): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const mid = Math.floor(n / 2);
  return n % 2 === 0 ? (sorted[mid - 1]! + sorted[mid]!) / 2 : sorted[mid]!;
}
