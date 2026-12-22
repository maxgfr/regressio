import { describe, expect, test } from "bun:test";
import {
  conditionNumber,
  confidenceInterval,
  LassoRegression,
  LinearRegression,
  PolynomialRegression,
  predictionInterval,
  RidgeRegression,
  standardize,
  WeightedRegression,
} from "../../src";
import { exactFit } from "./exact";
import { generator } from "./invariance-cases";

// Expected values come from exact rational arithmetic or closed forms, never from the library. The
// same properties are checked in both engines by engine-parity.test.ts.

function expectClose(actual: number[], expected: number[], tolerance: number, label = "") {
  expect(actual.length).toBe(expected.length);
  const size = Math.max(...expected.map(Math.abs)) || 1;
  actual.forEach((value, i) => {
    expect(Math.abs(value - expected[i]!) / size, `${label} [${i}]: ${value}`).toBeLessThan(
      tolerance,
    );
  });
}

describe("the defects as they were reported", () => {
  // Sxx = 10, Sxy = 10 and residuals 1, −1, 0, −1, 1 around the mean 0
  const x = [-2, -1, 0, 1, 2];
  const y = [-1, -2, 0, 0, 3];
  const s = Math.sqrt(4 / 3);
  const t = 3.182446305284263; // t(0.975, 3)

  for (const shift of [0, 1e8, 1e9, 1e12, -1e14]) {
    const X = x.map((value) => [value + shift]);

    test(`intervals at the mean of features shifted by ${shift}`, () => {
      const model = new LinearRegression().fit(X, y);
      const at = [[shift]];
      const args = [X, y, model.predict(X), at, model.predict(at)] as const;
      const [mean] = confidenceInterval(...args);
      const [single] = predictionInterval(...args);
      expectClose([(mean!.upper - mean!.lower) / 2], [t * s * Math.sqrt(1 / 5)], 1e-9);
      expectClose([(single!.upper - single!.lower) / 2], [t * s * Math.sqrt(6 / 5)], 1e-9);
      expectClose(model.residuals(), [1, -1, 0, -1, 1], 1e-12);
    });

    test(`ridge slope of features shifted by ${shift}: Sxy / (Sxx + alpha)`, () => {
      const model = new RidgeRegression({ alpha: 1 }).fit(X, y);
      expectClose(model.coefficients, [10 / 11], 1e-14);
      expectClose(
        model.predict(X),
        x.map((value) => (value * 10) / 11),
        1e-14,
      );
    });
  }

  test("condition number of a matrix in units of 1e-200", () => {
    const unit = 1e-200;
    const X = [
      [2 * unit, unit],
      [unit, 2 * unit],
    ];
    expect(conditionNumber(X)).toBeCloseTo(3, 12);
  });
});

describe("random designs, moved, stretched and reordered", () => {
  // 80 designs of 3 to 6 features on a grid of 1/16. The shifts are whole numbers up to 2^40 and the
  // units powers of two, so the transformed features are exact as well.
  const random = generator(2024);
  const integer = (low: number, high: number) => low + Math.floor(random() * (high - low + 1));
  const cases = Array.from({ length: 80 }, (_, seed) => {
    const p = integer(3, 6);
    const n = p + integer(4, 14);
    const base = Array.from({ length: n }, () =>
      Array.from({ length: p }, () => integer(-64, 64) / 16),
    );
    // Every other design is nearly collinear: two columns differ by 2^-20 of their size
    if (seed % 2) for (const row of base) row[1] = row[0]! + integer(-8, 8) * 2 ** -20;
    const order = base[0]!.map((_, j) => j);
    for (let j = p - 1; j > 0; j--) {
      const k = integer(0, j);
      [order[j], order[k]] = [order[k]!, order[j]!];
    }
    const near = seed % 2 === 1;
    return {
      base,
      y: base.map((row) => row.reduce((sum, v) => sum + v, 0) + integer(-32, 32) / 16),
      weights: base.map(() => integer(1, 5)),
      order,
      unit: order.map(() => 2 ** integer(-60, 60)),
      shift: order.map(() => integer(-1, 1) * 2 ** integer(10, near ? 24 : 40)),
      // Conditioning takes the digits that a difference of 2^-20 costs, and no more
      tolerance: near ? 1e-6 : 1e-9,
    };
  });

  test("least squares, weighted or penalised, match exact arithmetic", () => {
    for (const [i, { base, y, weights, order, unit, shift, tolerance }] of cases.entries()) {
      const X = base.map((row) => order.map((j) => (row[j]! + shift[j]!) * unit[j]!));
      const back = (values: number[]) => order.map((_, j) => values[order.indexOf(j)]! * unit[j]!);
      for (const [model, exact] of [
        [new LinearRegression(), exactFit(base, y)!],
        [new WeightedRegression({ weights }), exactFit(base, y, { weights })!],
      ] as const) {
        model.fit(X, y);
        const stats = model.statistics();
        const label = `design ${i}`;
        expectClose(back(model.coefficients), exact.parameters.slice(1), tolerance, label);
        expectClose(model.predict(X), exact.fitted, tolerance, label);
        expectClose(
          back(stats.standardErrors.slice(1)),
          exact.standardErrors.slice(1),
          tolerance,
          label,
        );
      }

      const moved = base.map((row) => order.map((j) => row[j]! + shift[j]!));
      const ridge = new RidgeRegression({ alpha: 0.5 }).fit(moved, y);
      const slopes = order.map((_, j) => ridge.coefficients[order.indexOf(j)]!);
      const exact = exactFit(base, y, { penalty: 0.5 })!;
      expectClose(slopes, exact.parameters.slice(1), 1e-9, `ridge, design ${i}`);
    }
  });

  test("the verdict on a nearly collinear design is the same in every order", () => {
    const orders = [
      [0, 1, 2],
      [0, 2, 1],
      [1, 0, 2],
      [1, 2, 0],
      [2, 0, 1],
      [2, 1, 0],
    ];
    const verdicts: string[] = [];
    for (let digits = 4; digits <= 18; digits++) {
      const rows = Array.from({ length: 12 }, () => {
        const [a, b] = [random(), 1e3 * random()];
        return [a, b, a + b + 10 ** -digits * random()];
      });
      const accepted = orders.map((order) => {
        try {
          new LinearRegression().fit(
            rows.map((row) => order.map((j) => row[j]!)),
            rows.map((_, i) => i),
          );
          return "accepted";
        } catch {
          return "refused";
        }
      });
      expect(new Set(accepted).size, `10^-${digits}: ${accepted}`).toBe(1);
      verdicts.push(accepted[0]!);
    }
    expect(verdicts[0]).toBe("accepted");
    expect(verdicts.at(-1)).toBe("refused");
    // One change of mind: what is more nearly collinear is never accepted after a refusal.
    expect(verdicts.indexOf("refused")).toBe(verdicts.lastIndexOf("accepted") + 1);
  });
});

describe("target in other units", () => {
  const X = [1, 2, 3, 4, 5, 6];
  const y = [2, 4, 7, 8, 9, 12];
  const exact = exactFit(
    X.map((x) => [x]),
    y,
  )!;
  const reference = new LinearRegression().fit(X, y).statistics();

  for (const unit of [2 ** -660, 2 ** 660]) {
    test(`statistics in units of ${unit}`, () => {
      const model = new LinearRegression().fit(
        X,
        y.map((v) => v * unit),
      );
      const stats = model.statistics();
      expectClose(
        stats.standardErrors.map((se) => se / unit),
        exact.standardErrors,
        1e-12,
      );
      expect(stats.rSquared).toBeCloseTo(reference.rSquared, 12);
      expect(stats.fStatistic / reference.fStatistic).toBeCloseTo(1, 10);
      expect(stats.aic).toBeCloseTo(reference.aic + 2 * 6 * Math.log(unit), 8);
    });
  }

  test("a shift of y only moves the intercept", () => {
    const model = new LinearRegression().fit(
      X,
      y.map((v) => v + 2 ** 40),
    );
    expectClose(model.coefficients, exact.parameters.slice(1), 1e-14);
    expect(model.intercept - 2 ** 40).toBeCloseTo(exact.parameters[0]!, 3);
    // A prediction near 2^40 is rounded to 2^-12: the residuals cannot be known any better
    expectClose(model.statistics().standardErrors, exact.standardErrors, 1e-7);
  });
});

describe("polynomials far from the origin", () => {
  // y = u³ − 4u + 1 with u = x − 2000, on years: x³ is 1e6 times larger than u³
  const years = Array.from({ length: 21 }, (_, i) => 1990 + i);
  const cubic = (x: number) => (x - 2000) ** 3 - 4 * (x - 2000) + 1;

  test("an exact cubic gives its own coefficients", () => {
    const model = new PolynomialRegression({ degree: 3 }).fit(years, years.map(cubic));
    // (x − c)³ − 4(x − c) + 1 = x³ − 3c·x² + (3c² − 4)·x − c³ + 4c + 1
    const c = 2000;
    expect(model.coefficients[2]).toBeCloseTo(1, 12);
    expect(model.coefficients[1]! / (-3 * c)).toBeCloseTo(1, 12);
    expect(model.coefficients[0]! / (3 * c ** 2 - 4)).toBeCloseTo(1, 12);
    expect(model.intercept / (-(c ** 3) + 4 * c + 1)).toBeCloseTo(1, 12);
    expect(model.predict([2020])[0]).toBeCloseTo(cubic(2020), 7);
  });

  test("fitted values and leading standard error do not depend on the origin or unit of x", () => {
    const y = years.map((x) => cubic(x) + 100 * Math.sin(x));
    const powers = years.map((x) => [1, 2, 3, 4].map((d) => (x - 2000) ** d));
    const exact = exactFit(powers, y)!;
    for (const shift of [-2000, 0, 1e6, 1e9]) {
      for (const unit of [2 ** -50, 1, 2 ** 50]) {
        const X = years.map((x) => (x + shift) * unit);
        const model = new PolynomialRegression({ degree: 4 }).fit(X, y);
        const label = `shift ${shift}, unit ${unit}`;
        expectClose(model.predict(X), exact.fitted, 1e-11, label);
        expectClose([model.coefficients[3]! * unit ** 4], [exact.parameters[4]!], 1e-9, label);
        expectClose(
          [model.statistics().standardErrors[4]! * unit ** 4],
          [exact.standardErrors[4]!],
          1e-9,
          label,
        );
      }
    }
  });
});

test("lasso of one feature: the soft-thresholded slope, whatever the origin", () => {
  // On the unit-spread scale the slope is Sxy/(n·σ) = 10/(5·√2), the penalty takes alpha away
  const alpha = 0.3;
  const spread = Math.SQRT2;
  for (const shift of [0, 1e9, -1e14]) {
    const model = new LassoRegression({ alpha }).fit(
      [-2, -1, 0, 1, 2].map((x) => x + shift),
      [-1, -2, 0, 0, 3],
    );
    expect(model.coefficients[0]).toBeCloseTo((10 / (5 * spread) - alpha) / spread, 12);
  }
});

test("standardize keeps the digits of a column far from zero, or in very small or large units", () => {
  const expected = [-2, -1, 0, 1, 2].map((x) => x / Math.SQRT2);
  for (const [unit, shift] of [
    [1, 0],
    [1, 1e14],
    [1e-200, 0],
    [1e200, 0],
  ] as const) {
    const { transformed } = standardize([-2, -1, 0, 1, 2].map((x) => [x * unit + shift]));
    expectClose(transformed.flat(), expected, 1e-12);
  }
});
