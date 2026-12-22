import { LinearDesign, predictLinear } from "../core/design";
import { meanOf } from "../core/scale";
import type { DataInput, DataVector, RobustOptions } from "../types";
import { BaseRegression } from "./base";
import { validateTargets } from "./input-validation";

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
    validateTargets(y, Xmat.length);

    // Step 1: Initial OLS fit
    const fitIntercept = this._fitIntercept;
    let fit = new LinearDesign(Xmat, { fitIntercept }).fit(y);
    let yHat = predictLinear(fit, Xmat);

    // Scale floor for a fit that is exact on most points, in the units of y
    const center = fitIntercept ? meanOf(y) : { center: 0, offset: 0 };
    const spread = y.reduce(
      (max, yi) => Math.max(max, Math.abs(yi - center.center - center.offset)),
      0,
    );
    const scaleFloor = 1e-10 * spread || 1;

    // IRLS loop
    for (let iter = 0; iter < this._maxIterations; iter++) {
      const previous = yHat;

      // Compute residuals
      const residuals = y.map((yi, i) => yi - previous[i]!);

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
      fit = new LinearDesign(Xmat, { fitIntercept, weights }).fit(y);
      yHat = predictLinear(fit, Xmat);

      // Converged once no prediction moves by more than a share of the noise: unlike a step of the
      // coefficients, that depends neither on the units nor on the origin of X and y.
      if (yHat.every((value, i) => Math.abs(value - previous[i]!) <= this._tolerance * scale)) {
        break;
      }
    }

    this.completeFit(Xmat, y, fit, yHat);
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
