import {
  bootstrapCoefficients,
  conditionNumber,
  confidenceInterval,
  correlationMatrix,
  ElasticNet,
  KNearestNeighbors,
  LassoRegression,
  LinearRegression,
  LogisticRegression,
  leverage,
  Matrix,
  MulticlassLogisticRegression,
  predictionInterval,
  RidgeRegression,
  RobustRegression,
  vif,
  WeightedRegression,
} from "../../src";
import { eigenvalues } from "../../src/core/decompositions";

// Designs moved, stretched and reordered in ways that change no statistic of the fit: run with both
// engines by engine-results.ts, compared with exact arithmetic in engine-parity.test.ts.

/** What was done to the features of a dataset: x → scale·x + shift, then the columns reordered. */
export interface Transform {
  name: string;
  shift: number[];
  scale: number[];
  order: number[];
}

const none = { shift: [0, 0, 0], scale: [1, 1, 1], order: [0, 1, 2] };

// The features are multiples of 1/64 below 4: these shifts are exact, the powers of ten are not.
export const transforms: Transform[] = [
  { name: "as given", ...none },
  { name: "shifted by 1e6", ...none, shift: [1e6, 1e6, 1e6] },
  { name: "shifted by 1e9", ...none, shift: [1e9, -1e9, 1e9] },
  { name: "shifted by 1e12", ...none, shift: [1e12, 1e12, -1e12] },
  { name: "scaled by 1e8", ...none, scale: [1e8, 1e8, 1e8] },
  { name: "scaled by 1e-8", ...none, scale: [1e-8, 1e-8, 1e-8] },
  { name: "scaled by 1e200", ...none, scale: [1e200, 1e200, 1e200] },
  { name: "scaled by 1e-200", ...none, scale: [1e-200, 1e-200, 1e-200] },
  { name: "in mixed units", ...none, scale: [1e-6, 1, 1e9] },
  { name: "reversed", ...none, order: [2, 1, 0] },
  { name: "rotated", ...none, order: [1, 2, 0] },
  { name: "all at once", shift: [1e7, 0, -4e5], scale: [1, 1e-3, 1e4], order: [2, 0, 1] },
];

/** Fixed linear congruential generator. */
export function generator(seed: number): () => number {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

export interface Dataset {
  X: number[][];
  y: number[];
  weights: number[];
  labels: number[];
  classes: number[];
}

export const datasets: Dataset[] = [11, 12, 13, 14].map((seed) => {
  const random = generator(seed);
  const value = () => Math.floor((random() - 0.5) * 512) / 64;
  const X = Array.from({ length: 24 }, () => {
    const [a, b, c] = [value(), value(), value()];
    return [a, b, (a + b) / 2 + c / 8]; // correlated, so that the order of the columns matters
  });
  const y = X.map(([a, b, c]) => a! - 2 * b! + c! + value() / 2);
  return {
    X,
    y,
    weights: X.map(() => 1 + Math.floor(random() * 4)),
    labels: X.map(([a, b]) => (a! + b! + 2 * value() > 0 ? 1 : 0)),
    classes: X.map(([a, , c]) => (a! + value() > 1 ? 2 : c! + value() > 0 ? 1 : 0)),
  };
});

export function transform(X: number[][], { shift, scale, order }: Transform): number[][] {
  return X.map((row) => order.map((j) => row[j]! * scale[j]! + shift[j]!));
}

/** Every result, brought back to the features of the original dataset. */
export function evaluate(data: Dataset, change: Transform) {
  const X = transform(data.X, change);
  const { y, weights, labels, classes } = data;
  const position = change.order.map((_, j) => change.order.indexOf(j));
  const slopes = (values: number[]) => position.map((at, j) => values[at]! * change.scale[j]!);
  const features = (values: number[]) => position.map((at) => values[at]!);
  const linear = (model: LinearRegression | RidgeRegression) => {
    model.fit(X, y);
    const stats = model.statistics();
    return {
      coefficients: slopes(model.coefficients),
      fitted: model.predict(X),
      standardErrors: slopes(stats.standardErrors.slice(1)),
      residualStandardError: stats.residualStandardError,
      rSquared: stats.rSquared,
      fStatistic: stats.fStatistic,
      aic: stats.aic,
    };
  };
  const ols = new LinearRegression().fit(X, y);
  const yHat = ols.predict(X);
  const at = X.slice(0, 3);
  const widths = (intervals: { lower: number; upper: number }[]) =>
    intervals.map(({ lower, upper }) => (upper - lower) / 2);
  const correlation = correlationMatrix(X);
  const lasso = new LassoRegression({ alpha: 0.2, tolerance: 1e-12, maxIterations: 1e5 });
  const elastic = new ElasticNet({ alpha: 0.2, tolerance: 1e-12, maxIterations: 1e5 });
  const logistic = new LogisticRegression({ tolerance: 1e-10 }).fit(X, labels);
  const multiclass = new MulticlassLogisticRegression({ maxIterations: 100 }).fit(X, classes);
  return {
    ols: linear(new LinearRegression()),
    wls: linear(new WeightedRegression({ weights })),
    robust: linear(new RobustRegression({ tolerance: 1e-8, maxIterations: 200 })),
    lasso: linear(lasso),
    elastic: linear(elastic),
    logistic: slopes(logistic.coefficients),
    probabilities: logistic.predictProbability(X),
    multiclass: multiclass.predictProbability(X).flat(),
    confidence: widths(confidenceInterval(X, y, yHat, at, yHat.slice(0, 3))),
    prediction: widths(predictionInterval(X, y, yHat, at, yHat.slice(0, 3))),
    leverage: leverage(X),
    vif: features(vif(X)),
    correlation: position.flatMap((a) => position.map((b) => correlation[a]![b]!)),
  };
}

/** The penalty is in the units of the features: ridge is compared on shifts and reorderings only. */
export function evaluateRidge(data: Dataset, change: Transform) {
  const model = new RidgeRegression({ alpha: 2.5 }).fit(transform(data.X, change), data.y);
  return change.order.map((_, j) => model.coefficients[change.order.indexOf(j)]!);
}

function attempt<T>(run: () => T): T | string {
  try {
    return run();
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
}

const orders = [
  [0, 1, 2],
  [0, 2, 1],
  [1, 0, 2],
  [1, 2, 0],
  [2, 0, 1],
  [2, 1, 0],
];

/** Designs with an exact linear relation between three columns, in every order. */
export const dependentDesigns: Record<string, number[][]> = {
  reported: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => [10_000 * i, 10_000 * i + (i % 2), i % 2]),
  "large factor": [1, 2, 3, 4, 5, 6, 7, 8].map((i) => [1e9 * i, 1e9 * i + (i % 2), i % 2]),
  shifted: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => [1e9 + i, 1e9 + i * i, 2e9 + i + i * i]),
  rounded: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => [1e6 + i, i * i, 0.1 * (1e6 + i) + 0.2 * (i * i)]),
  "small units": [1, 2, 3, 4, 5, 6, 7, 8].map((i) => [i * 1e-9, i * i, i * 1e-9 + i * i]),
};

const dependent = () =>
  Object.entries(dependentDesigns).flatMap(([name, rows]) =>
    orders.map((order) => {
      const X = rows.map((row) => order.map((j) => row[j]!));
      const y = X.map((_, i) => (i + 1) % 3);
      const labels = X.map((_, i) => (i > 3 ? 1 : 0));
      const ones = y.map(() => 1);
      return {
        name: `${name}, order ${order}`,
        fits: {
          linear: attempt(() => new LinearRegression().fit(X, y).coefficients),
          weighted: attempt(() => new WeightedRegression().fit(X, y, ones).coefficients),
          robust: attempt(() => new RobustRegression().fit(X, y).coefficients),
          ridge: attempt(() => new RidgeRegression({ alpha: 0 }).fit(X, y).coefficients),
          logistic: attempt(() => new LogisticRegression().fit(X, labels).coefficients),
          bootstrap: attempt(() => bootstrapCoefficients(X, y, 20).coefficients),
          leverage: attempt(() => leverage(X)),
        },
        vif: vif(X),
      };
    }),
  );

/** Twenty observations at −1 and at +1, with one and nineteen positive labels. */
function twoGroups(scale: number, shift: number) {
  const X: number[] = [];
  const y: number[] = [];
  for (let i = 0; i < 20; i++) {
    X.push(-scale + shift, scale + shift);
    y.push(i < 1 ? 1 : 0, i < 19 ? 1 : 0);
  }
  return new LogisticRegression().fit(X, y).predictProbability([-scale + shift, scale + shift]);
}

/** k-nearest neighbours of a point in any units: the differences are squared. */
function nearest(scale: number, distance: "euclidean" | "manhattan") {
  const X = [5, 4, 3, 2, 1].map((x) => [x * scale, -x * scale]);
  const model = new KNearestNeighbors({ k: 1, distance, mode: "regression" });
  return model.fit(X, [5, 4, 3, 2, 1]).predict([[2.1 * scale, -2.1 * scale]]);
}

/** Every resample of an exact plane y = 3a − 2b + 1 has the same slopes, whatever the resample. */
function bootstrapPlane(scale: number, shift: number) {
  const rows = Array.from({ length: 30 }, (_, i) => [i % 7, (i * i) % 11]);
  const result = bootstrapCoefficients(
    rows.map((row) => row.map((v) => (v + shift) * scale)),
    rows.map(([a, b]) => 3 * a! - 2 * b! + 1),
    50,
  );
  return result.coefficients.slice(1).map((slope) => slope * scale);
}

export const invariance = () => ({
  fits: datasets.map((data) => transforms.map((change) => attempt(() => evaluate(data, change)))),
  ridge: datasets.map((data) =>
    transforms.map((change) => attempt(() => evaluateRidge(data, change))),
  ),
  dependent: dependent(),
  twoGroups: [
    [1, 0],
    [1e8, 0],
    [1e-8, 0],
    [1e150, 0],
    [1e-150, 0],
    [1, 1e9],
    [1, -1e12],
  ].map(([scale, shift]) => attempt(() => twoGroups(scale!, shift!))),
  bootstrap: [
    [1, 0],
    [1, 1e12],
    [1e-200, 0],
    [1e200, 0],
    [2 ** -30, -1e12],
  ].map(([scale, shift]) => attempt(() => bootstrapPlane(scale!, shift!))),
  conditionNumbers: [1, 1e-20, 1e-200, 1e-300, 1e200, 1e300].map((scale) =>
    conditionNumber([
      [2 * scale, scale],
      [scale, 2 * scale],
    ]),
  ),
  norms: [1e-200, 1, 1e200].map((scale) => new Matrix(1, 2, [3 * scale, 4 * scale]).norm() / scale),
  eigenvalues: [1e-200, 1, 1e200].flatMap((scale) =>
    [
      [2, 1, 1, 2],
      [2, 1, 0, 1, 2, 0, 0, 0, 2],
    ].map((entries) => {
      const size = Math.sqrt(entries.length);
      const A = new Matrix(
        size,
        size,
        entries.map((v) => v * scale),
      );
      return attempt(() => eigenvalues(A).map((v) => v / scale));
    }),
  ),
  neighbours: [1e-200, 1, 1e200].flatMap((scale) => [
    nearest(scale, "euclidean"),
    nearest(scale, "manhattan"),
  ]),
});
