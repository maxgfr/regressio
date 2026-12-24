import { LinearDesign, type LinearFit, linearFit, predictLinear } from "../core/design";
import { engineIRLSLogistic } from "../core/engine";
import { scaleColumns } from "../core/scale";
import type {
  ClassificationStatistics,
  DataInput,
  DataMatrix,
  DataVector,
  LogisticOptions,
} from "../types";
import { normalizeModelInput, validateFeatureCount, validateTargets } from "./input-validation";

export class LogisticRegression {
  private _fit: LinearFit = { coefficients: [], intercept: 0, means: [], level: 0 };
  private _fitted = false;
  private _fitIntercept: boolean;
  private _maxIterations: number;
  private _tolerance: number;
  private _y: DataVector = [];
  private _probabilities: DataVector = [];
  private _nFeatures = 0;

  constructor(options: LogisticOptions = {}) {
    this._fitIntercept = options.fitIntercept ?? true;
    this._maxIterations = options.maxIterations ?? 100;
    this._tolerance = options.tolerance ?? 1e-6;
  }

  get coefficients(): number[] {
    if (!this._fitted) throw new Error("Model has not been fitted. Call fit() first.");
    return this._fit.coefficients;
  }

  get intercept(): number {
    if (!this._fitted) throw new Error("Model has not been fitted. Call fit() first.");
    return this._fit.intercept;
  }

  private sigmoid(z: number): number {
    if (z >= 0) return 1 / (1 + Math.exp(-z));
    const expZ = Math.exp(z);
    return expZ / (1 + expZ);
  }

  fit(X: DataInput, y: DataVector): this {
    const Xmat = normalizeModelInput(X);
    validateTargets(y, Xmat.length);

    // Validate y is binary
    for (const yi of y) {
      if (yi !== 0 && yi !== 1) {
        throw new Error("Logistic regression requires binary y (0 or 1)");
      }
    }

    // Throws when the features do not determine the coefficients
    new LinearDesign(Xmat, { fitIntercept: this._fitIntercept });

    // Scaled to unit spread, a step of the coefficients means the same whatever the units of X:
    // it is a change of the log-odds, which is what the tolerance is for.
    const { columns, means, scales } = scaleColumns(Xmat, this._fitIntercept);
    const n = Xmat.length;
    const p = columns.length;
    const flat = new Float64Array(n * p);
    for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) flat[i * p + j] = columns[j]![i]!;
    const beta =
      engineIRLSLogistic(
        flat,
        new Float64Array(y),
        n,
        p,
        this._fitIntercept,
        this._maxIterations,
        this._tolerance,
      ) ??
      this.irls(
        Xmat.map((_, i) => Array.from(flat.subarray(i * p, (i + 1) * p))),
        y,
      );

    const coefficients = scales.map((scale, j) => beta[j + 1]! / scale);
    this._fit = linearFit(coefficients, means, beta[0]!);
    this._nFeatures = p;
    this._y = [...y];
    this._fitted = true;
    this._probabilities = this.predictProbability(Xmat);
    return this;
  }

  /** TypeScript fallback: IRLS (Newton-Raphson). Returns the log-odds at x = 0, then the slopes. */
  private irls(X: DataMatrix, y: DataVector): number[] {
    let beta = new Array<number>(X[0]!.length + 1).fill(0);

    for (let iter = 0; iter < this._maxIterations; iter++) {
      const weights: number[] = [];
      const z = X.map((row, i) => {
        const eta = row.reduce((sum, value, j) => sum + value * beta[j + 1]!, beta[0]!);
        const pi = Math.max(1e-15, Math.min(1 - 1e-15, this.sigmoid(eta)));
        const wi = pi * (1 - pi);
        weights.push(Math.max(wi, 1e-10));
        return eta + (y[i]! - pi) / wi;
      });

      let next: number[];
      try {
        const fit = new LinearDesign(X, { fitIntercept: this._fitIntercept, weights }).fit(z);
        next = [fit.intercept, ...fit.coefficients];
      } catch {
        // The features themselves are not collinear: it is the classes that are separated. The
        // weights vanish and the last estimate stands.
        break;
      }

      const maxChange = next.reduce((max, b, j) => Math.max(max, Math.abs(b - beta[j]!)), 0);
      beta = next;

      if (maxChange < this._tolerance) break;
    }

    return beta;
  }

  predict(X: DataInput): DataVector {
    return this.predictProbability(X).map((p) => (p >= 0.5 ? 1 : 0));
  }

  predictProbability(X: DataInput): DataVector {
    if (!this._fitted) throw new Error("Model has not been fitted. Call fit() first.");
    const Xmat = normalizeModelInput(X);
    validateFeatureCount(Xmat, this._nFeatures);
    return predictLinear(this._fit, Xmat).map((z) => this.sigmoid(z));
  }

  statistics(): ClassificationStatistics {
    if (!this._fitted) throw new Error("Model has not been fitted. Call fit() first.");

    const n = this._y.length;
    const predicted = this._probabilities.map((p) => (p >= 0.5 ? 1 : 0));

    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;
    for (let i = 0; i < n; i++) {
      if (this._y[i] === 1 && predicted[i] === 1) tp++;
      else if (this._y[i] === 0 && predicted[i] === 0) tn++;
      else if (this._y[i] === 0 && predicted[i] === 1) fp++;
      else fn++;
    }

    const accuracy = (tp + tn) / n;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    // Log-likelihood
    let logLik = 0;
    for (let i = 0; i < n; i++) {
      const pi = Math.max(1e-15, Math.min(1 - 1e-15, this._probabilities[i]!));
      logLik += this._y[i]! * Math.log(pi) + (1 - this._y[i]!) * Math.log(1 - pi);
    }

    // Null log-likelihood
    let yMean = 0;
    for (const yi of this._y) yMean += yi;
    yMean /= n;
    const pBar = Math.max(1e-15, Math.min(1 - 1e-15, yMean));
    const nullLogLik = n * (pBar * Math.log(pBar) + (1 - pBar) * Math.log(1 - pBar));

    const pseudoRSquared = 1 - logLik / nullLogLik;
    const k = this._fit.coefficients.length + (this._fitIntercept ? 1 : 0);
    const aic = -2 * logLik + 2 * k;
    const bic = -2 * logLik + Math.log(n) * k;

    return {
      accuracy,
      precision,
      recall,
      f1Score,
      confusionMatrix: {
        truePositives: tp,
        trueNegatives: tn,
        falsePositives: fp,
        falseNegatives: fn,
      },
      pseudoRSquared,
      logLikelihood: logLik,
      aic,
      bic,
    };
  }
}
