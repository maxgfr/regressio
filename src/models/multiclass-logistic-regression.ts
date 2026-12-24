import { type LinearFit, linearFit, predictLinear } from "../core/design";
import { engineSoftmaxRows } from "../core/engine";
import { Matrix } from "../core/matrix";
import { scaleColumns } from "../core/scale";
import type { DataInput, DataMatrix, DataVector } from "../types";
import { normalizeModelInput, validateFeatureCount, validateTargets } from "./input-validation";

export interface MulticlassLogisticOptions {
  /** Whether to fit an intercept term (default: true). */
  fitIntercept?: boolean;
  /** Maximum iterations for gradient descent (default: 200). */
  maxIterations?: number;
  /** Convergence tolerance (default: 1e-6). */
  tolerance?: number;
  /** Learning rate, on features scaled to unit spread (default: 0.1). */
  learningRate?: number;
}

export interface MulticlassStatistics {
  accuracy: number;
  /** Per-class precision. */
  precision: number[];
  /** Per-class recall. */
  recall: number[];
  /** Number of classes. */
  nClasses: number;
  /** Log-likelihood. */
  logLikelihood: number;
}

/**
 * Multiclass Logistic Regression (multinomial) via softmax + gradient descent. The descent runs on
 * features scaled to unit spread, so that it does not depend on their units; the weights are
 * returned for the features as given.
 * Supports any number of classes (labels must be integers 0, 1, ..., K-1).
 */
export class MulticlassLogisticRegression {
  private _weights: Matrix = Matrix.zeros(0, 0); // (k x nClasses) weight matrix
  private _fits: LinearFit[] = []; // the same weights, one linear predictor per class
  private _fitted = false;
  private _fitIntercept: boolean;
  private _maxIterations: number;
  private _tolerance: number;
  private _learningRate: number;
  private _classes: number[] = [];

  private _X: DataMatrix = [];
  private _y: DataVector = [];
  private _nFeatures = 0;

  constructor(options: MulticlassLogisticOptions = {}) {
    this._fitIntercept = options.fitIntercept ?? true;
    this._maxIterations = options.maxIterations ?? 200;
    this._tolerance = options.tolerance ?? 1e-6;
    this._learningRate = options.learningRate ?? 0.1;
  }

  get weights(): Matrix {
    if (!this._fitted) throw new Error("Model has not been fitted. Call fit() first.");
    return this._weights;
  }

  get classes(): number[] {
    if (!this._fitted) throw new Error("Model has not been fitted. Call fit() first.");
    return this._classes;
  }

  /** Softmax: converts raw scores to probabilities. */
  private softmax(logits: number[]): number[] {
    const max = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / sum);
  }

  fit(X: DataInput, y: DataVector): this {
    const Xmat = normalizeModelInput(X);
    validateTargets(y, Xmat.length);

    // Detect classes
    const classes = [...new Set(y)].sort((a, b) => a - b);

    const n = Xmat.length;
    const { columns, means, scales } = scaleColumns(Xmat, this._fitIntercept);
    const design = this._fitIntercept ? [new Float64Array(n).fill(1), ...columns] : columns;
    const k = design.length;
    const K = classes.length;

    // One-hot encode y: (n x K)
    const Y = Matrix.zeros(n, K);
    for (let i = 0; i < n; i++) {
      const classIdx = classes.indexOf(y[i]!);
      Y.set(i, classIdx, 1);
    }

    // Initialize weights: (k x K)
    const weights = Matrix.zeros(k, K);

    const XMat = Matrix.zeros(n, k);
    design.forEach((column, j) => {
      for (let i = 0; i < n; i++) XMat.set(i, j, column[i]!);
    });

    // Gradient descent
    for (let iter = 0; iter < this._maxIterations; iter++) {
      // Compute probabilities: P = softmax(X * W), shape (n x K)
      const scores = XMat.multiply(weights); // (n x K)
      const wasmP = engineSoftmaxRows(scores.data, n, K);
      let P: Matrix;
      if (wasmP) {
        P = new Matrix(n, K, wasmP);
      } else {
        P = Matrix.zeros(n, K);
        for (let i = 0; i < n; i++) {
          const logits: number[] = [];
          for (let c = 0; c < K; c++) logits.push(scores.get(i, c));
          const probs = this.softmax(logits);
          for (let c = 0; c < K; c++) P.set(i, c, probs[c]!);
        }
      }

      // Gradient: X^T (P - Y) / n
      const diff = P.subtract(Y); // (n x K)
      const grad = XMat.transpose()
        .multiply(diff)
        .scale(1 / n); // (k x K)

      // Update weights
      let maxChange = 0;
      for (let i = 0; i < grad.data.length; i++) {
        const delta = this._learningRate * grad.data[i]!;
        weights.data[i] -= delta;
        maxChange = Math.max(maxChange, Math.abs(delta));
      }

      if (maxChange < this._tolerance) break;
    }

    // Back to the features as given
    const first = this._fitIntercept ? 1 : 0;
    const fits = classes.map((_, c) =>
      linearFit(
        scales.map((scale, j) => (scale > 0 ? weights.get(j + first, c) / scale : 0)),
        means,
        this._fitIntercept ? weights.get(0, c) : 0,
      ),
    );
    const rows = this._fitIntercept ? [fits.map((fit) => fit.intercept)] : [];
    for (let j = 0; j < scales.length; j++) rows.push(fits.map((fit) => fit.coefficients[j]!));

    this._weights = Matrix.fromArray(rows);
    this._fits = fits;
    this._classes = classes;
    this._nFeatures = scales.length;
    this._X = Xmat.map((row) => [...row]);
    this._y = [...y];
    this._fitted = true;
    return this;
  }

  /** Predict class labels. */
  predict(X: DataInput): DataVector {
    const probs = this.predictProbability(X);
    return probs.map((row) => {
      let maxIdx = 0;
      let maxVal = row[0]!;
      for (let c = 1; c < row.length; c++) {
        if (row[c]! > maxVal) {
          maxVal = row[c]!;
          maxIdx = c;
        }
      }
      return this._classes[maxIdx]!;
    });
  }

  /** Predict class probabilities: returns array of probability vectors. */
  predictProbability(X: DataInput): number[][] {
    if (!this._fitted) throw new Error("Model has not been fitted. Call fit() first.");
    const Xmat = normalizeModelInput(X);
    validateFeatureCount(Xmat, this._nFeatures);
    const scores = this._fits.map((fit) => predictLinear(fit, Xmat));
    return Xmat.map((_, i) => this.softmax(scores.map((score) => score[i]!)));
  }

  statistics(): MulticlassStatistics {
    if (!this._fitted) throw new Error("Model has not been fitted. Call fit() first.");

    const predicted = this.predict(this._X);
    const n = this._y.length;
    const K = this._classes.length;

    // Accuracy
    let correct = 0;
    for (let i = 0; i < n; i++) {
      if (predicted[i] === this._y[i]) correct++;
    }

    // Per-class precision and recall
    const precision: number[] = [];
    const recall: number[] = [];
    for (let c = 0; c < K; c++) {
      const cls = this._classes[c]!;
      let tp = 0;
      let fp = 0;
      let fn = 0;
      for (let i = 0; i < n; i++) {
        if (predicted[i] === cls && this._y[i] === cls) tp++;
        else if (predicted[i] === cls && this._y[i] !== cls) fp++;
        else if (predicted[i] !== cls && this._y[i] === cls) fn++;
      }
      precision.push(tp + fp > 0 ? tp / (tp + fp) : 0);
      recall.push(tp + fn > 0 ? tp / (tp + fn) : 0);
    }

    // Log-likelihood
    const probs = this.predictProbability(this._X);
    let logLik = 0;
    for (let i = 0; i < n; i++) {
      const classIdx = this._classes.indexOf(this._y[i]!);
      logLik += Math.log(Math.max(probs[i]![classIdx]!, 1e-15));
    }

    return {
      accuracy: correct / n,
      precision,
      recall,
      nClasses: K,
      logLikelihood: logLik,
    };
  }
}
