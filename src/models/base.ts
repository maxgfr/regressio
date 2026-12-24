import { LinearDesign, type LinearFit, predictLinear } from "../core/design";
import { fTestPValue, tInverseCDF, tTestPValue } from "../core/distributions";
import { meanOf, norm2 } from "../core/scale";
import type {
  BaseModelOptions,
  DataInput,
  DataMatrix,
  DataVector,
  RegressionStatistics,
} from "../types";
import { normalizeModelInput, validateFeatureCount } from "./input-validation";

export abstract class BaseRegression {
  protected _coefficients: number[] = [];
  protected _intercept = 0;
  protected _fitted = false;
  protected _fitIntercept: boolean;
  protected _nFeatures = 0;
  private _fit: LinearFit = { coefficients: [], intercept: 0, means: [], level: 0 };

  protected _X: DataMatrix = [];
  protected _y: DataVector = [];
  protected _yHat: DataVector = [];
  /** Observation weights the fit minimised, when it is a weighted one. */
  protected _sampleWeights: DataVector | undefined;

  constructor(options: BaseModelOptions = {}) {
    this._fitIntercept = options.fitIntercept ?? true;
  }

  get coefficients(): number[] {
    this.assertFitted();
    return this._coefficients;
  }

  get intercept(): number {
    this.assertFitted();
    return this._intercept;
  }

  abstract fit(X: DataInput, y: DataVector): this;
  abstract predict(X: DataInput): DataVector;

  residuals(): number[] {
    this.assertFitted();
    return this._y.map((yi, i) => yi - this._yHat[i]!);
  }

  statistics(): RegressionStatistics {
    this.assertFitted();

    const weights = this._sampleWeights;
    const w = (i: number) => (weights ? weights[i]! : 1);
    // An observation of weight zero takes no part in the fit.
    const n = weights ? weights.filter((wi) => wi > 0).length : this._y.length;
    const p = this._coefficients.length; // number of predictors (excluding intercept)
    const k = p + (this._fitIntercept ? 1 : 0); // total parameters
    const dfResidual = n - k;

    if (dfResidual <= 0) {
      throw new Error("Not enough observations for statistical inference");
    }

    // The null model the fit is compared with: the mean of y, or zero without an intercept
    const mean = this._fitIntercept ? meanOf(this._y, weights) : { center: 0, offset: 0 };
    const deviations = this._y.map((yi) => yi - mean.center - mean.offset);

    // RSS and TSS, in units of the largest deviation: the square of a very large or very small
    // one does not fit in a number.
    const unit =
      deviations.reduce((max, d, i) => (w(i) > 0 ? Math.max(max, Math.abs(d)) : max), 0) || 1;
    let rss = 0;
    let tss = 0;
    for (let i = 0; i < this._y.length; i++) {
      rss += w(i) * ((this._y[i]! - this._yHat[i]!) / unit) ** 2;
      tss += w(i) * (deviations[i]! / unit) ** 2;
    }
    // A target that never leaves the null prediction leaves nothing to explain; what the
    // sums hold then is rounding error.
    const used = this._y.filter((_, i) => w(i) > 0);
    const constant = used.every((yi) => yi === (this._fitIntercept ? used[0]! : 0));

    const rSquared = constant ? 0 : 1 - rss / tss;
    const adjustedRSquared = constant
      ? 0
      : 1 - ((1 - rSquared) * (n - (this._fitIntercept ? 1 : 0))) / dfResidual;
    const residualStandardError = unit * Math.sqrt(rss / dfResidual);

    // Standard errors: SE = sqrt(diag(MSE * (X^T W X)^{-1}))
    const rows = this.standardErrorRows();

    // Extract standard errors, t-stats, p-values, confidence intervals
    const standardErrors: number[] = [];
    const tStatistics: number[] = [];
    const pValues: number[] = [];
    const confidenceIntervals: [number, number][] = [];
    const tCrit = tInverseCDF(0.975, dfResidual);

    const allCoeffs = this._fitIntercept
      ? [this._intercept, ...this._coefficients]
      : [...this._coefficients];

    for (let i = 0; i < k; i++) {
      const se = residualStandardError * (rows ? norm2(rows[i]!) : Number.NaN);
      const coeff = allCoeffs[i]!;
      const tStat = coeff / se;
      const pVal = tTestPValue(tStat, dfResidual);

      standardErrors.push(se);
      tStatistics.push(tStat);
      pValues.push(pVal);
      confidenceIntervals.push([coeff - tCrit * se, coeff + tCrit * se]);
    }

    // F-statistic
    const ess = tss - rss;
    const fStatistic = p > 0 && !constant ? ess / p / (rss / dfResidual) : 0;
    const fPValue = p > 0 ? fTestPValue(fStatistic, p, dfResidual) : 1;

    // AIC / BIC, up to the constant n(1 + log 2π); weights enter the likelihood as σ²/w
    const logWeights = weights
      ? weights.reduce((sum, wi) => (wi > 0 ? sum + Math.log(wi) : sum), 0)
      : 0;
    const deviance = n * (Math.log(rss / n) + 2 * Math.log(unit)) - logWeights;
    const aic = deviance + 2 * k;
    const bic = deviance + Math.log(n) * k;

    return {
      rSquared,
      adjustedRSquared,
      standardErrors,
      tStatistics,
      pValues,
      confidenceIntervals,
      fStatistic,
      fPValue,
      residualStandardError,
      aic,
      bic,
      degreesOfFreedom: dfResidual,
      nObservations: n,
    };
  }

  summary(): string {
    const stats = this.statistics();
    const allCoeffs = this._fitIntercept
      ? [this._intercept, ...this._coefficients]
      : [...this._coefficients];
    const names = this._fitIntercept
      ? ["(Intercept)", ...this._coefficients.map((_, i) => `x${i + 1}`)]
      : this._coefficients.map((_, i) => `x${i + 1}`);

    const lines: string[] = ["Coefficients:"];
    lines.push(
      padRight("", 15) +
        padRight("Estimate", 12) +
        padRight("Std. Error", 12) +
        padRight("t value", 10) +
        padRight("Pr(>|t|)", 12) +
        "",
    );

    for (let i = 0; i < allCoeffs.length; i++) {
      const stars = significanceStars(stats.pValues[i]!);
      lines.push(
        padRight(names[i]!, 15) +
          padRight(allCoeffs[i]!.toFixed(4), 12) +
          padRight(stats.standardErrors[i]!.toFixed(4), 12) +
          padRight(stats.tStatistics[i]!.toFixed(2), 10) +
          padRight(stats.pValues[i]!.toFixed(4), 12) +
          stars,
      );
    }

    lines.push("---");
    lines.push(`Signif. codes: 0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1`);
    lines.push("");
    lines.push(
      `Residual standard error: ${stats.residualStandardError.toFixed(4)} on ${stats.degreesOfFreedom} degrees of freedom`,
    );
    lines.push(
      `Multiple R-squared: ${stats.rSquared.toFixed(4)}, Adjusted R-squared: ${stats.adjustedRSquared.toFixed(4)}`,
    );
    lines.push(
      `F-statistic: ${stats.fStatistic.toFixed(2)} on ${this._coefficients.length} and ${stats.degreesOfFreedom} DF, p-value: ${stats.fPValue.toFixed(6)}`,
    );

    return lines.join("\n");
  }

  // -------------------------------------------------------------------------
  // Protected helpers
  // -------------------------------------------------------------------------

  /**
   * Rows whose norm is the standard error of each parameter, for a residual standard error of 1, or
   * null when the features are collinear. A penalised model fits those all the same, but its
   * coefficients then have no standard error: they come out as NaN.
   */
  private standardErrorRows(): number[][] | null {
    try {
      return this.parameterRows();
    } catch {
      return null;
    }
  }

  protected parameterRows(): number[][] {
    return new LinearDesign(this._X, {
      fitIntercept: this._fitIntercept,
      weights: this._sampleWeights,
    }).parameterRows();
  }

  protected normalizeInput(X: DataInput): DataMatrix {
    return normalizeModelInput(X);
  }

  protected validatePredictInput(X: DataInput): DataMatrix {
    this.assertFitted();
    const Xmat = this.normalizeInput(X);
    validateFeatureCount(Xmat, this._nFeatures);
    return Xmat;
  }

  protected predictLinearRows(X: DataMatrix): DataVector {
    return predictLinear(this._fit, X);
  }

  /**
   * Replaces the state of the model, all at once. Only called when nothing can fail any more, so
   * that a fit that throws leaves the previous one as it was.
   */
  protected completeFit(
    X: DataMatrix,
    y: DataVector,
    fit: LinearFit,
    yHat: DataVector = predictLinear(fit, X),
    weights?: DataVector,
  ): void {
    // Copies: the caller may go on to change its arrays, and statistics() reads them again.
    this._X = X.map((row) => [...row]);
    this._y = [...y];
    this._yHat = yHat;
    this._sampleWeights = weights;
    this._nFeatures = X[0]!.length;
    this._fit = fit;
    this._coefficients = fit.coefficients;
    this._intercept = fit.intercept;
    this._fitted = true;
  }

  protected assertFitted(): void {
    if (!this._fitted) {
      throw new Error("Model has not been fitted. Call fit() first.");
    }
  }
}

/** Always ends with a space: two long numbers side by side would read as one. */
function padRight(s: string, len: number): string {
  return `${s} `.padEnd(len);
}

function significanceStars(p: number): string {
  if (p < 0.001) return " ***";
  if (p < 0.01) return " **";
  if (p < 0.05) return " *";
  if (p < 0.1) return " .";
  return "";
}
