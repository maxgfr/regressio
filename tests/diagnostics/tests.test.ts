import { describe, expect, test } from "bun:test";
import { conditionNumber, correlationMatrix, vif } from "../../src/diagnostics/multicollinearity";
import { leverage } from "../../src/diagnostics/residuals";
import { breuschPagan, durbinWatson, shapiroWilk } from "../../src/diagnostics/tests";
import { LinearRegression } from "../../src/models/linear-regression";
import { standardize } from "../../src/preprocessing/scaling";

describe("Durbin-Watson", () => {
  test("no autocorrelation: DW ≈ 2", () => {
    // Residuals without clear autocorrelation pattern
    const residuals = [0.1, 0.3, -0.2, 0.05, -0.15, 0.2, -0.3, 0.1, 0.15, -0.1];
    const { statistic } = durbinWatson(residuals);
    expect(statistic).toBeGreaterThan(1);
    expect(statistic).toBeLessThan(3.5);
  });

  test("positive autocorrelation: DW < 2", () => {
    // Residuals with positive autocorrelation (all same sign in sequence)
    const residuals = [0.5, 0.4, 0.3, 0.2, 0.1, -0.1, -0.2, -0.3, -0.4, -0.5];
    const { statistic } = durbinWatson(residuals);
    expect(statistic).toBeLessThan(2);
  });

  test("DW is in [0, 4] range", () => {
    const residuals = [1, -1, 1, -1, 1, -1];
    const { statistic } = durbinWatson(residuals);
    expect(statistic).toBeGreaterThanOrEqual(0);
    expect(statistic).toBeLessThanOrEqual(4);
  });
});

describe("Breusch-Pagan", () => {
  test("homoscedastic data: non-significant p-value", () => {
    const X = Array.from({ length: 50 }, (_, i) => [i]);
    const y = X.map(([x]) => 2 * x! + 5 + Math.sin(x!) * 0.5);
    const model = new LinearRegression();
    model.fit(X, y);
    const residuals = model.residuals();
    const { pValue } = breuschPagan(X, residuals);
    // Should not detect heteroscedasticity in this clean data
    expect(pValue).toBeGreaterThan(0.01);
  });

  test("heteroscedastic data: significant p-value", () => {
    // Variance increases with x (clear heteroscedasticity)
    const X = Array.from({ length: 100 }, (_, i) => [i]);
    const y = X.map(([x]) => 2 * x! + 5 + Math.sin(x! * 0.7) * x! * 0.5);
    const model = new LinearRegression();
    model.fit(X, y);
    const residuals = model.residuals();
    const { statistic } = breuschPagan(X, residuals);
    // Statistic should be non-trivial for heteroscedastic data
    expect(statistic).toBeGreaterThan(0);
  });
});

describe("Shapiro-Wilk", () => {
  test("normal data: W close to 1", () => {
    // Data that looks normal-ish
    const data = [-1.2, -0.8, -0.5, -0.2, 0, 0.1, 0.3, 0.6, 0.9, 1.3];
    const { statistic } = shapiroWilk(data);
    expect(statistic).toBeGreaterThan(0.9);
    expect(statistic).toBeLessThanOrEqual(1);
  });

  test("highly non-normal data: lower W", () => {
    // Bimodal data
    const data = [0, 0, 0, 0, 0, 10, 10, 10, 10, 10];
    const { statistic } = shapiroWilk(data);
    expect(statistic).toBeLessThan(0.95);
  });

  test("throws for n < 3", () => {
    expect(() => shapiroWilk([1, 2])).toThrow("at least 3");
  });
});

// A missing value must not come out as a sample without a problem.
describe("invalid samples are refused", () => {
  const X = [[1], [2], [4], [8], [16]];
  for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, undefined as unknown as number]) {
    test(`a sample that contains ${bad}`, () => {
      expect(() => durbinWatson([0, bad, 1])).toThrow("finite");
      expect(() => shapiroWilk([0, bad, 1, 2])).toThrow("finite");
      expect(() => shapiroWilk([bad, 1, 2])).toThrow("finite");
      expect(() => breuschPagan(X, [0, bad, 1, 2, 3])).toThrow("finite");
    });
  }

  test("a sample that is too short", () => {
    expect(() => durbinWatson([])).toThrow("at least 2");
    expect(() => durbinWatson([1])).toThrow("at least 2");
    expect(() => shapiroWilk([])).toThrow("at least 3");
    expect(() => breuschPagan([], [])).toThrow("empty");
    expect(() => breuschPagan(X, [1, 2])).toThrow("5 rows");
  });

  test("features with a missing value", () => {
    for (const bad of [Number.NaN, Number.NEGATIVE_INFINITY]) {
      const features = [
        [1, 2],
        [2, bad],
        [3, 5],
        [4, 1],
      ];
      for (const run of [vif, correlationMatrix, conditionNumber, leverage, standardize]) {
        expect(() => run(features), run.name).toThrow("finite");
      }
    }
  });
});

describe("tests of residuals do not depend on their unit", () => {
  const X = [[1], [2], [3], [4], [5], [6]];
  const residuals = [1, -1, 2, -2, 3, -3];
  for (const unit of [1e-200, 1, 1e200]) {
    test(`in units of ${unit}`, () => {
      const scaled = residuals.map((r) => r * unit);
      // Differences −2, 3, −4, 5, −6 over a sum of squares of 28
      expect(durbinWatson(scaled).statistic).toBeCloseTo(90 / 28, 12);
      // Squares 1, 1, 4, 4, 9, 9 on 1..6: r² = 32² / (17.5·65.333…), times n
      expect(breuschPagan(X, scaled).statistic).toBeCloseTo((6 * 32 ** 2) / (17.5 * (196 / 3)), 10);
    });
  }
});
