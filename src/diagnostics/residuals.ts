import { LinearDesign } from "../core/design";
import { norm2 } from "../core/scale";
import { normalizeModelInput } from "../models/input-validation";
import type { DataMatrix, DataVector, ResidualDiagnostics } from "../types";

/**
 * Compute residual diagnostics for a fitted linear model.
 * @param X Feature matrix (without intercept column)
 * @param y Response vector
 * @param yHat Predicted values
 * @param fitIntercept Whether the model included an intercept
 */
export function residualDiagnostics(
  X: DataMatrix,
  y: DataVector,
  yHat: DataVector,
  fitIntercept = true,
): ResidualDiagnostics {
  const n = y.length;
  const raw = y.map((yi, i) => yi - yHat[i]!);

  const k = X[0]!.length + (fitIntercept ? 1 : 0);
  if (n <= k) {
    throw new Error("Not enough observations for residual diagnostics");
  }
  const leverageValues = leverage(X, fitIntercept);

  // Residual standard error
  const s = norm2(raw) / Math.sqrt(n - k);

  // Studentized residuals: e_i* = e_i / (s * sqrt(1 - h_ii))
  const studentized = raw.map((r, i) => {
    const h = leverageValues[i]!;
    const denom = s * Math.sqrt(Math.max(1 - h, 1e-15));
    return r / denom;
  });

  // Cook's distance: D_i = (e_i*^2 * h_ii) / (k * (1 - h_ii))
  const cooksDistance = studentized.map((eStar, i) => {
    const h = leverageValues[i]!;
    return (eStar * eStar * h) / (k * Math.max(1 - h, 1e-15));
  });

  return {
    raw,
    studentized,
    cooksDistance,
    leverage: leverageValues,
  };
}

/** Compute just the leverage (hat matrix diagonal) values. */
export function leverage(X: DataMatrix, fitIntercept = true): number[] {
  normalizeModelInput(X);
  const design = new LinearDesign(X, { fitIntercept });
  return X.map((row) => design.leverage(row));
}

/** Compute Cook's distance for each observation. */
export function cooksDistance(
  X: DataMatrix,
  y: DataVector,
  yHat: DataVector,
  fitIntercept = true,
): number[] {
  return residualDiagnostics(X, y, yHat, fitIntercept).cooksDistance;
}

/** Compute studentized residuals. */
export function studentizedResiduals(
  X: DataMatrix,
  y: DataVector,
  yHat: DataVector,
  fitIntercept = true,
): number[] {
  return residualDiagnostics(X, y, yHat, fitIntercept).studentized;
}
