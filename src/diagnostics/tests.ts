import { chi2TestPValue, erfc, normalCDF, normalInverseCDF } from "../core/distributions";
import { LinearRegression } from "../models/linear-regression";
import type { DataMatrix, DataVector, TestResult } from "../types";

/**
 * Durbin-Watson test for autocorrelation in residuals.
 * DW ∈ [0,4], ~2 = no autocorrelation, <2 = positive, >2 = negative.
 */
export function durbinWatson(residuals: DataVector): TestResult {
  const n = residuals.length;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    den += residuals[i]! * residuals[i]!;
    if (i > 0) {
      const diff = residuals[i]! - residuals[i - 1]!;
      num += diff * diff;
    }
  }
  const statistic = den > 0 ? num / den : 2;

  // Two-sided, from the large-sample law DW ~ N(2, 4/n) under H0 (no autocorrelation).
  // The exact law depends on X and is not computed: on small samples, use the DW tables.
  const pValue = erfc((Math.abs(statistic - 2) * Math.sqrt(n)) / 2 / Math.SQRT2);

  return { statistic, pValue };
}

/**
 * Breusch-Pagan test for heteroscedasticity.
 * Regresses squared residuals on X, uses Chi² test statistic = n * R².
 */
export function breuschPagan(X: DataMatrix, residuals: DataVector): TestResult {
  const n = residuals.length;
  const squaredResiduals = residuals.map((r) => r * r);

  // Regress squared residuals on X
  const auxModel = new LinearRegression();
  auxModel.fit(X, squaredResiduals);
  const stats = auxModel.statistics();

  const statistic = n * stats.rSquared;
  const df = X[0]!.length;
  const pValue = chi2TestPValue(statistic, df);

  return { statistic, pValue };
}

/** c[0] + c[1]·x + c[2]·x² + … */
const polynomial = (coefficients: number[], x: number) =>
  coefficients.reduceRight((sum, c) => sum * x + c, 0);

/**
 * Shapiro-Wilk test for normality: Royston's algorithm AS R94 (Applied Statistics 44, 1995),
 * the one behind R's `shapiro.test`, calibrated for 3 ≤ n ≤ 5000.
 * Tests H0: data comes from a normal distribution.
 */
export function shapiroWilk(data: DataVector): TestResult {
  const n = data.length;
  if (n < 3) throw new Error("Shapiro-Wilk requires at least 3 observations");

  const sorted = [...data].sort((a, b) => a - b);
  if (sorted[0] === sorted[n - 1]) {
    // All values identical
    return { statistic: 1, pValue: 1 };
  }

  // Weights of the pairs x(n+1-i) - x(i): expected normal order statistics (Blom scores), the
  // outer one or two corrected by Royston's polynomials in 1/sqrt(n).
  const half = Math.floor(n / 2);
  const weights: number[] = [];
  if (n === 3) {
    weights.push(Math.SQRT1_2);
  } else {
    const m = Array.from({ length: half }, (_, i) => normalInverseCDF((i + 0.625) / (n + 0.25)));
    const mm = 2 * m.reduce((sum, mi) => sum + mi * mi, 0);
    const u = 1 / Math.sqrt(n);
    const a1 =
      polynomial([0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056], u) -
      m[0]! / Math.sqrt(mm);
    weights.push(a1);
    let rest = mm - 2 * m[0]! ** 2;
    let restWeight = 1 - 2 * a1 ** 2;
    if (n > 5) {
      const a2 =
        polynomial([0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633], u) -
        m[1]! / Math.sqrt(mm);
      weights.push(a2);
      rest -= 2 * m[1]! ** 2;
      restWeight -= 2 * a2 ** 2;
    }
    const factor = Math.sqrt(rest / restWeight);
    for (let i = weights.length; i < half; i++) weights.push(-m[i]! / factor);
  }

  // W = (Σ a_i · (x(n+1-i) - x(i)))² / SS, on data scaled by its range
  const range = sorted[n - 1]! - sorted[0]!;
  const scaled = sorted.map((x) => (x - sorted[0]!) / range);
  const mean = scaled.reduce((sum, x) => sum + x, 0) / n;
  const ss = scaled.reduce((sum, x) => sum + (x - mean) ** 2, 0);
  const b = weights.reduce((sum, a, i) => sum + a * (scaled[n - 1 - i]! - scaled[i]!), 0);
  const statistic = Math.min(1, (b * b) / ss);

  return { statistic, pValue: shapiroWilkPValue(statistic, n) };
}

function shapiroWilkPValue(w: number, n: number): number {
  if (n === 3) {
    // Exact
    return Math.max(0, (6 / Math.PI) * (Math.asin(Math.sqrt(w)) - Math.asin(Math.sqrt(0.75))));
  }
  let y = Math.log(1 - w);
  let mu: number;
  let sigma: number;
  if (n <= 11) {
    const gamma = -2.273 + 0.459 * n;
    if (y >= gamma) return 0;
    y = -Math.log(gamma - y);
    mu = polynomial([0.544, -0.39978, 0.025054, -6.714e-4], n);
    sigma = Math.exp(polynomial([1.3822, -0.77857, 0.062767, -0.0020322], n));
  } else {
    const logN = Math.log(n);
    mu = polynomial([-1.5861, -0.31082, -0.083751, 0.0038915], logN);
    sigma = Math.exp(polynomial([-0.4803, -0.082676, 0.0030302], logN));
  }
  return normalCDF((mu - y) / sigma);
}
