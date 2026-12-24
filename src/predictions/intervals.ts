import { LinearDesign } from "../core/design";
import { tInverseCDF } from "../core/distributions";
import { norm2 } from "../core/scale";
import { normalizeModelInput, validateFeatureCount } from "../models/input-validation";
import type { DataMatrix, DataVector, PredictionInterval } from "../types";

/**
 * Compute confidence intervals on ŷ (uncertainty on the mean prediction).
 * CI: ŷ ± t_{α/2,df} × s × √(x₀ᵀ (XᵀX)⁻¹ x₀)
 */
export function confidenceInterval(
  X: DataMatrix,
  y: DataVector,
  yHat: DataVector,
  newX: DataMatrix,
  newYHat: DataVector,
  fitIntercept = true,
  alpha = 0.05,
): PredictionInterval[] {
  const { s, design, df } = computeBase(X, y, yHat, fitIntercept);
  for (const row of newX) validateFeatureCount([row], X[0]!.length);
  const tCrit = tInverseCDF(1 - alpha / 2, df);

  return newX.map((row, idx) => {
    const se = s * Math.sqrt(design.leverage(row));
    const predicted = newYHat[idx]!;
    return {
      predicted,
      lower: predicted - tCrit * se,
      upper: predicted + tCrit * se,
    };
  });
}

/**
 * Compute prediction intervals on ŷ (uncertainty on a new individual observation).
 * PI: ŷ ± t_{α/2,df} × √(s² + s² × x₀ᵀ (XᵀX)⁻¹ x₀)
 * Always wider than confidence interval.
 */
export function predictionInterval(
  X: DataMatrix,
  y: DataVector,
  yHat: DataVector,
  newX: DataMatrix,
  newYHat: DataVector,
  fitIntercept = true,
  alpha = 0.05,
): PredictionInterval[] {
  const { s, design, df } = computeBase(X, y, yHat, fitIntercept);
  for (const row of newX) validateFeatureCount([row], X[0]!.length);
  const tCrit = tInverseCDF(1 - alpha / 2, df);

  return newX.map((row, idx) => {
    const se = s * Math.sqrt(1 + design.leverage(row));
    const predicted = newYHat[idx]!;
    return {
      predicted,
      lower: predicted - tCrit * se,
      upper: predicted + tCrit * se,
    };
  });
}

// Shared computation
function computeBase(X: DataMatrix, y: DataVector, yHat: DataVector, fitIntercept: boolean) {
  normalizeModelInput(X);
  const design = new LinearDesign(X, { fitIntercept });
  const df = y.length - X[0]!.length - (fitIntercept ? 1 : 0);
  if (df <= 0) throw new Error("Not enough observations for an interval");

  // Residual standard error
  const s = norm2(y.map((yi, i) => yi - yHat[i]!)) / Math.sqrt(df);

  return { s, design, df };
}
