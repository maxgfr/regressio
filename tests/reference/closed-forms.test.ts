import { describe, expect, test } from "bun:test";
import {
  bootstrapCoefficients,
  confidenceInterval,
  durbinWatson,
  ElasticNet,
  LassoRegression,
  LinearRegression,
  PolynomialRegression,
  predictionInterval,
  RidgeRegression,
  RobustRegression,
  residualDiagnostics,
  shapiroWilk,
  WeightedRegression,
} from "../../src";
import {
  chi2TestPValue,
  erf,
  erfc,
  fTestPValue,
  normalCDF,
  normalInverseCDF,
  tInverseCDF,
  tTestPValue,
} from "../../src/core/distributions";

// Expected values come from closed forms, published tables or other software, never from this
// library's own output.

function expectRelative(actual: number, expected: number, tolerance: number) {
  const error = Math.abs(actual - expected) / Math.abs(expected);
  expect(error, `${actual} instead of ${expected}`).toBeLessThan(tolerance);
}

describe("simple linear regression", () => {
  // x̄ = 3 and Sxx = 10; the residuals of y = 0.05 + 1.99·x are 0.06, -0.13, 0.18, -0.21 and 0.1
  const x = [1, 2, 3, 4, 5];
  const y = [2.1, 3.9, 6.2, 7.8, 10.1];
  const residuals = [0.06, -0.13, 0.18, -0.21, 0.1];
  const s = Math.sqrt(0.107 / 3);

  test("95% confidence intervals: estimate ± t(0.975, 3)·SE", () => {
    const t = 3.182446305284263;
    const [intercept, slope] = new LinearRegression().fit(x, y).statistics().confidenceIntervals;
    const slopeMargin = t * s * Math.sqrt(1 / 10);
    const interceptMargin = t * s * Math.sqrt(1 / 5 + 9 / 10);
    expectRelative(slope![0], 1.99 - slopeMargin, 1e-9);
    expectRelative(slope![1], 1.99 + slopeMargin, 1e-9);
    expectRelative(intercept![0], 0.05 - interceptMargin, 1e-9);
    expectRelative(intercept![1], 0.05 + interceptMargin, 1e-9);
  });

  test("leverage, studentized residuals and Cook's distance", () => {
    const X = x.map((value) => [value]);
    const yHat = new LinearRegression().fit(x, y).predict(x);
    const diagnostics = residualDiagnostics(X, y, yHat);
    for (const [i, h] of [0.6, 0.3, 0.2, 0.3, 0.6].entries()) {
      const studentized = residuals[i]! / (s * Math.sqrt(1 - h));
      expectRelative(diagnostics.leverage[i]!, h, 1e-9);
      expectRelative(diagnostics.studentized[i]!, studentized, 1e-9);
      expectRelative(diagnostics.cooksDistance[i]!, (studentized ** 2 * h) / (2 * (1 - h)), 1e-9);
    }
  });

  test("intervals of a prediction at x = 6", () => {
    const X = x.map((value) => [value]);
    const model = new LinearRegression().fit(x, y);
    const t = 3.182446305284263;
    const args = [X, y, model.predict(x), [[6]], model.predict([6])] as const;
    const [mean] = confidenceInterval(...args);
    const [single] = predictionInterval(...args);
    expectRelative(mean!.upper, 11.99 + t * s * Math.sqrt(1 / 5 + 9 / 10), 1e-9);
    expectRelative(single!.upper, 11.99 + t * s * Math.sqrt(1 + 1 / 5 + 9 / 10), 1e-9);
  });
});

describe("tail probabilities", () => {
  test("erf and erfc (NIST DLMF table 7.23)", () => {
    expectRelative(erf(0.5), 0.5204998778130465, 1e-14);
    expectRelative(erf(1), 0.8427007929497149, 1e-14);
    expectRelative(erfc(5), 1.5374597944280349e-12, 1e-12);
    expectRelative(erfc(-1), 1.842700792949715, 1e-14);
  });

  test("normal quantiles and far tail", () => {
    expectRelative(normalInverseCDF(0.975), 1.959963984540054, 1e-13);
    expectRelative(normalInverseCDF(0.995), 2.5758293035489004, 1e-13);
    expectRelative(normalInverseCDF(1e-10), -6.361340902404056, 1e-13);
    expectRelative(normalCDF(-10), 7.619853024160525e-24, 1e-12);
    expect(normalInverseCDF(0)).toBe(-Infinity);
    expect(normalInverseCDF(1)).toBe(Infinity);
  });

  test("t with 1 df is Cauchy: p = (2/π)·atan(1/t)", () => {
    for (const t of [0.5, 3, 50, 1e6, 1e12]) {
      expectRelative(tTestPValue(t, 1), (2 / Math.PI) * Math.atan(1 / t), 1e-12);
    }
  });

  test("t with 2 df: p = 1 − t/√(t² + 2)", () => {
    for (const t of [0.5, 4, 1e3, 1e7]) {
      const root = Math.sqrt(t * t + 2);
      expectRelative(tTestPValue(t, 2), 2 / (root * (root + t)), 1e-12);
    }
  });

  test("t quantiles in heavy tails are not capped", () => {
    expectRelative(tInverseCDF(0.9999, 1), Math.tan(Math.PI * 0.4999), 1e-9);
    expectRelative(tInverseCDF(0.0001, 1), -Math.tan(Math.PI * 0.4999), 1e-9);
    const p = 0.999999;
    expectRelative(tInverseCDF(p, 2), (2 * p - 1) / Math.sqrt(2 * p * (1 - p)), 1e-9);
  });

  test("F with 2 numerator df: p = (1 + 2F/d)^(−d/2)", () => {
    for (const f of [0.5, 5, 300, 1e6]) {
      expectRelative(fTestPValue(f, 2, 40), (1 + (2 * f) / 40) ** -20, 1e-11);
    }
    expect(fTestPValue(Infinity, 2, 40)).toBe(0);
  });

  test("χ² with 2 df: p = exp(−x/2)", () => {
    for (const x of [0.5, 5, 100, 1000])
      expectRelative(chi2TestPValue(x, 2), Math.exp(-x / 2), 1e-12);
  });

  test("large degrees of freedom converge", () => {
    // Wilson-Hilferty at the mean of a χ² law: P(X > k) = Φ(−√(2/(9k))·…) → 0.5 from below
    const k = 1e5;
    const wilsonHilferty = 0.5 * erfc(2 / (9 * k) / Math.sqrt(2 / (9 * k)) / Math.SQRT2);
    expect(Math.abs(chi2TestPValue(k, k) - wilsonHilferty)).toBeLessThan(1e-5);
    // F(d, d) has median 1 by symmetry
    expect(Math.abs(fTestPValue(1, 1e5, 1e5) - 0.5)).toBeLessThan(1e-8);
  });
});

describe("Shapiro-Wilk against R's shapiro.test", () => {
  // Shapiro & Wilk (1965), weights of 11 men
  const men = [148, 154, 158, 160, 161, 162, 166, 170, 182, 195, 236];
  const mpg = [
    21, 21, 22.8, 21.4, 18.7, 18.1, 14.3, 24.4, 22.8, 19.2, 17.8, 16.4, 17.3, 15.2, 10.4, 10.4,
    14.7, 32.4, 30.4, 33.9, 21.5, 15.5, 15.2, 13.3, 19.2, 27.3, 26, 30.4, 15.8, 19.7, 15, 21.4,
  ];

  test("weights of men: W = 0.78881, p = 0.006704 (n ≤ 11)", () => {
    const { statistic, pValue } = shapiroWilk(men);
    expect(statistic).toBeCloseTo(0.78881, 5);
    expect(pValue).toBeCloseTo(0.006704, 6);
  });

  test("mtcars$mpg: W = 0.94756, p = 0.1229 (n ≥ 12)", () => {
    const { statistic, pValue } = shapiroWilk(mpg);
    expect(statistic).toBeCloseTo(0.94756, 5);
    expect(pValue).toBeCloseTo(0.1229, 4);
  });

  test("n = 3 is exact, and even spacing gives W = 1", () => {
    const { statistic, pValue } = shapiroWilk([1, 2, 3]);
    expect(statistic).toBeCloseTo(1, 12);
    expect(pValue).toBeCloseTo(1, 6);
    // W = 3/4, the minimum for n = 3
    expect(shapiroWilk([0, 0, 1]).pValue).toBeCloseTo(0, 6);
  });

  test("does not depend on the unit", () => {
    expect(shapiroWilk(men.map((x) => x * 1e-12)).pValue).toBeCloseTo(shapiroWilk(men).pValue, 10);
  });
});

test("Durbin-Watson p-value follows DW ~ N(2, 4/n)", () => {
  // d = 4(n − 1)/n for alternating signs: z = (d − 2)·√n/2
  const n = 16;
  const { statistic, pValue } = durbinWatson(
    Array.from({ length: n }, (_, i) => (i % 2 === 0 ? 1 : -1)),
  );
  expect(statistic).toBeCloseTo(3.75, 12);
  expectRelative(pValue, 2 * normalCDF(-3.5), 1e-12);
});

describe("weighted least squares inference", () => {
  const X = [1, 2, 3, 4, 5, 6];
  const y = [2, 4.1, 5.9, 8.2, 9.9, 12.1];
  const weights = [1, 2, 1, 3, 1, 2];

  test("whole weights match OLS on repeated rows, up to the degrees of freedom", () => {
    const repeat = (values: number[]) =>
      values.flatMap((value, i) => new Array<number>(weights[i]!).fill(value));
    const wls = new WeightedRegression().fit(X, y, weights);
    const ols = new LinearRegression().fit(repeat(X), repeat(y));
    const w = wls.statistics();
    const o = ols.statistics();
    const ratio = Math.sqrt(o.degreesOfFreedom / w.degreesOfFreedom);
    expect(w.rSquared).toBeCloseTo(o.rSquared, 12);
    for (let i = 0; i < 2; i++) {
      expectRelative(w.standardErrors[i]!, o.standardErrors[i]! * ratio, 1e-10);
    }
  });

  test("only relative weights matter", () => {
    const once = new WeightedRegression().fit(X, y, weights).statistics();
    const scaled = new WeightedRegression()
      .fit(
        X,
        y,
        weights.map((w) => w * 1000),
      )
      .statistics();
    for (let i = 0; i < 2; i++) {
      expectRelative(scaled.standardErrors[i]!, once.standardErrors[i]!, 1e-10);
    }
    expectRelative(scaled.aic, once.aic, 1e-10);
  });

  test("a weight of zero removes the observation", () => {
    const wls = new WeightedRegression().fit([...X, 50], [...y, -400], [1, 1, 1, 1, 1, 1, 0]);
    const ols = new LinearRegression().fit(X, y);
    expect(wls.coefficients[0]).toBeCloseTo(ols.coefficients[0]!, 12);
    expect(wls.statistics().degreesOfFreedom).toBe(4);
    expectRelative(wls.statistics().standardErrors[1]!, ols.statistics().standardErrors[1]!, 1e-10);
  });

  test("rejects negative and missing weights", () => {
    expect(() => new WeightedRegression().fit(X, y, [1, 1, -1, 1, 1, 1])).toThrow("Weights");
    expect(() => new WeightedRegression().fit(X, y, [1, 1, Number.NaN, 1, 1, 1])).toThrow(
      "Weights",
    );
  });
});

describe("penalised models without an intercept", () => {
  const X = [1, 2, 3, 4, 5, 6];
  const y = [2, 4.1, 5.9, 8.2, 9.9, 12.1];
  const sxy = X.reduce((sum, x, i) => sum + x * y[i]!, 0);
  const sxx = X.reduce((sum, x) => sum + x * x, 0);

  test("no penalty gives the least-squares line through the origin", () => {
    for (const model of [
      new LassoRegression({ alpha: 0, fitIntercept: false }),
      new ElasticNet({ alpha: 0, fitIntercept: false }),
      new RidgeRegression({ alpha: 0, fitIntercept: false }),
    ]) {
      model.fit(X, y);
      expect(model.intercept).toBe(0);
      expect(model.coefficients[0]).toBeCloseTo(sxy / sxx, 10);
    }
  });

  test("one feature has a closed form: soft-thresholded on the unit-spread scale", () => {
    const alpha = 0.7;
    const spread = Math.sqrt(sxx / 6);
    const expected = (sxy / spread - 6 * alpha) / 6 / spread;
    const model = new LassoRegression({ alpha, fitIntercept: false }).fit(X, y);
    expect(model.coefficients[0]).toBeCloseTo(expected, 10);
  });
});

describe("degenerate input", () => {
  const y = [2, 4.1, 5.9, 8.2, 9.9, 12.1];
  const X = [1, 2, 3, 4, 5, 6];

  test("a constant or collinear feature is refused, whatever its magnitude", () => {
    for (const c of [0, 5, 0.1, 1e6 + 0.1, 1e-12, 1e12]) {
      expect(() => new LinearRegression().fit(new Array(6).fill(c), y)).toThrow("singular");
    }
    for (const scale of [1e-9, 1, 1e9]) {
      const rows = X.map((x) => [x * scale, 2 * x * scale + 1]);
      expect(() => new LinearRegression().fit(rows, y)).toThrow("singular");
    }
  });

  test("fewer observations than parameters are refused", () => {
    expect(() =>
      new LinearRegression().fit(
        [
          [1, 2, 3],
          [4, 5, 7],
        ],
        [1, 2],
      ),
    ).toThrow("Not enough observations");
    expect(() => new PolynomialRegression({ degree: 4 }).fit([1, 2, 3], [1, 4, 9])).toThrow(
      "Not enough observations",
    );
    expect(() => residualDiagnostics([[1], [2]], [1, 2], [1, 2])).toThrow(
      "Not enough observations",
    );
  });

  test("the fit does not depend on the unit of x or y", () => {
    const reference = new LinearRegression().fit(X, y);
    for (const scale of [1e-200, 1e-17, 1e17, 1e200]) {
      const model = new LinearRegression().fit(
        X.map((x) => x * scale),
        y,
      );
      expect(model.intercept).toBeCloseTo(reference.intercept, 10);
      expectRelative(model.coefficients[0]! * scale, reference.coefficients[0]!, 1e-12);
    }
  });

  test("a constant target has nothing to explain: R² = 0, F = 0, p = 1", () => {
    for (const c of [0, 7.1, 0.1]) {
      const stats = new LinearRegression().fit(X, new Array(6).fill(c)).statistics();
      expect([stats.rSquared, stats.adjustedRSquared, stats.fStatistic, stats.fPValue]).toEqual([
        0, 0, 0, 1,
      ]);
    }
  });

  test("a constant feature leaves the other Lasso coefficients alone", () => {
    const alone = new LassoRegression({ alpha: 0 }).fit(X, y).coefficients[0]!;
    for (const c of [0, 3, 1e6 + 0.1]) {
      const model = new LassoRegression({ alpha: 0 }).fit(
        X.map((x) => [x, c]),
        y,
      );
      expect(model.coefficients[0]).toBeCloseTo(alone, 10);
      expect(model.coefficients[1]).toBe(0);
    }
  });

  test("ridge fits collinear features, and gives them no standard error", () => {
    const model = new RidgeRegression({ alpha: 1 }).fit(
      X.map((x) => [x, x]),
      y,
    );
    expect(model.coefficients[0]).toBeCloseTo(model.coefficients[1]!, 8);
    const stats = model.statistics();
    expect(stats.rSquared).toBeGreaterThan(0.9);
    expect(stats.standardErrors).toEqual([Number.NaN, Number.NaN, Number.NaN]);
  });

  test("a negative penalty is refused", () => {
    expect(() => new RidgeRegression({ alpha: -1 })).toThrow("alpha");
    expect(() => new LassoRegression({ alpha: Number.NaN })).toThrow("alpha");
  });

  test("lasso and robust fits do not depend on the unit of y", () => {
    const rows = X.map((x, i) => [x, x + (i % 2)]);
    const withOutlier = [...y.slice(0, 5), 100];
    const tiny = (values: number[]) => values.map((v) => v * 1e-8);
    const lasso = new LassoRegression({ alpha: 0 }).fit(rows, y);
    const lassoTiny = new LassoRegression({ alpha: 0 }).fit(rows, tiny(y));
    const robust = new RobustRegression().fit(X, withOutlier);
    const robustTiny = new RobustRegression().fit(X, tiny(withOutlier));
    expect(lassoTiny.coefficients[0]! * 1e8).toBeCloseTo(lasso.coefficients[0]!, 2);
    expect(robustTiny.coefficients[0]! * 1e8).toBeCloseTo(robust.coefficients[0]!, 2);
  });

  test("20,000 observations need no 20,000 × 20,000 matrix", () => {
    const rows = Array.from({ length: 20_000 }, (_, i) => [i / 1000, Math.sin(i)]);
    const target = rows.map(([a, b]) => 3 + 2 * a! - b!);
    const model = new LinearRegression().fit(rows, target);
    expect(model.intercept).toBeCloseTo(3, 9);
    expect(model.coefficients[0]).toBeCloseTo(2, 9);
    expect(model.coefficients[1]).toBeCloseTo(-1, 9);
    expect(model.statistics().nObservations).toBe(20_000);
  });

  test("bootstrap spread matches the analytic standard error", () => {
    const rows = Array.from({ length: 200 }, (_, i) => [i / 20]);
    const target = rows.map(([x], i) => 1 + 2 * x! + Math.sin(i * 12.9898) * 2);
    const { standardErrors } = bootstrapCoefficients(rows, target, 2000);
    const analytic = new LinearRegression().fit(rows, target).statistics().standardErrors;
    expect(Math.abs(standardErrors[1]! / analytic[1]! - 1)).toBeLessThan(0.2);
  });
});
