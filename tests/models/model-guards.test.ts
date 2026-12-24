import { describe, expect, test } from "bun:test";
import type { DataInput } from "../../src";
import {
  ElasticNet,
  KNearestNeighbors,
  LassoRegression,
  LinearRegression,
  LogisticRegression,
  MulticlassLogisticRegression,
  NeuralNetwork,
  PolynomialRegression,
  RidgeRegression,
  RobustRegression,
  WeightedRegression,
} from "../../src";

interface Predictor {
  predict(X: DataInput): number[];
}

const unfittedModels: { name: string; model: Predictor; input: DataInput }[] = [
  { name: "LinearRegression", model: new LinearRegression(), input: [[1, 2]] },
  { name: "PolynomialRegression", model: new PolynomialRegression(), input: [1] },
  { name: "RidgeRegression", model: new RidgeRegression(), input: [[1, 2]] },
  { name: "LassoRegression", model: new LassoRegression(), input: [[1, 2]] },
  { name: "ElasticNet", model: new ElasticNet(), input: [[1, 2]] },
  { name: "WeightedRegression", model: new WeightedRegression(), input: [[1, 2]] },
  { name: "RobustRegression", model: new RobustRegression(), input: [[1, 2]] },
  { name: "LogisticRegression", model: new LogisticRegression(), input: [[1, 2]] },
  {
    name: "MulticlassLogisticRegression",
    model: new MulticlassLogisticRegression(),
    input: [[1, 2]],
  },
  { name: "KNearestNeighbors", model: new KNearestNeighbors({ k: 1 }), input: [[1, 2]] },
  {
    name: "NeuralNetwork",
    model: new NeuralNetwork({ layers: [{ units: 2 }] }),
    input: [[1, 2]],
  },
];

const X2 = [
  [0, 0],
  [0, 1],
  [1, 0],
  [1, 1],
  [2, 1],
  [1, 2],
];
const yRegression = [0, 1, 1, 2, 3, 3];
const yBinary = [0, 0, 0, 1, 1, 1];

const fittedModels: { name: string; create: () => Predictor; invalidInput: DataInput }[] = [
  {
    name: "LinearRegression",
    create: () => new LinearRegression().fit(X2, yRegression),
    invalidInput: [[1]],
  },
  {
    name: "PolynomialRegression",
    create: () => new PolynomialRegression({ degree: 2 }).fit([0, 1, 2, 3], [0, 1, 4, 9]),
    invalidInput: [[1, 2]],
  },
  {
    name: "RidgeRegression",
    create: () => new RidgeRegression().fit(X2, yRegression),
    invalidInput: [[1]],
  },
  {
    name: "LassoRegression",
    create: () => new LassoRegression({ alpha: 0.01 }).fit(X2, yRegression),
    invalidInput: [[1]],
  },
  {
    name: "ElasticNet",
    create: () => new ElasticNet({ alpha: 0.01 }).fit(X2, yRegression),
    invalidInput: [[1]],
  },
  {
    name: "WeightedRegression",
    create: () => new WeightedRegression().fit(X2, yRegression, [1, 1, 1, 1, 1, 1]),
    invalidInput: [[1]],
  },
  {
    name: "RobustRegression",
    create: () => new RobustRegression().fit(X2, yRegression),
    invalidInput: [[1]],
  },
  {
    name: "LogisticRegression",
    create: () => new LogisticRegression().fit(X2, yBinary),
    invalidInput: [[1]],
  },
  {
    name: "MulticlassLogisticRegression",
    create: () =>
      new MulticlassLogisticRegression().fit(
        [
          [0, 0],
          [0, 1],
          [3, 3],
          [3, 4],
          [6, 0],
          [6, 1],
        ],
        [0, 0, 1, 1, 2, 2],
      ),
    invalidInput: [[1]],
  },
  {
    name: "KNearestNeighbors",
    create: () => new KNearestNeighbors({ k: 1 }).fit(X2, yBinary),
    invalidInput: [[1]],
  },
  {
    name: "NeuralNetwork",
    create: () => new NeuralNetwork({ layers: [{ units: 2 }], epochs: 1 }).fit(X2, yRegression),
    invalidInput: [[1]],
  },
];

describe("model state guards", () => {
  for (const { name, model, input } of unfittedModels) {
    test(`${name} rejects prediction before fit`, () => {
      expect(() => model.predict(input)).toThrow("Model has not been fitted");
    });
  }
});

describe("prediction feature guards", () => {
  for (const { name, create, invalidInput } of fittedModels) {
    test(`${name} rejects a different feature count`, () => {
      expect(() => create().predict(invalidInput)).toThrow("features");
    });
  }
});

describe("option guards", () => {
  for (const value of [0, -1, 1.5, Number.NaN]) {
    test(`KNearestNeighbors rejects k=${value}`, () => {
      expect(() => new KNearestNeighbors({ k: value })).toThrow(
        `k must be a positive integer (got ${value})`,
      );
    });

    test(`NeuralNetwork rejects units=${value}`, () => {
      expect(() => new NeuralNetwork({ layers: [{ units: 4 }, { units: value }] })).toThrow(
        `units must be a positive integer (got ${value})`,
      );
    });
  }
});

describe("training data guards", () => {
  test("regression rejects ragged matrices", () => {
    expect(() => new LinearRegression().fit([[1, 2], [3]], [1, 2])).toThrow("columns");
  });

  test("standalone models reject non-finite training values", () => {
    expect(() => new LogisticRegression().fit([[0], [Number.NaN]], [0, 1])).toThrow(
      "finite numbers",
    );
    expect(() =>
      new KNearestNeighbors({ k: 1 }).fit([[0], [Number.POSITIVE_INFINITY]], [0, 1]),
    ).toThrow("finite numbers");
    expect(() =>
      new NeuralNetwork({ layers: [{ units: 2 }] }).fit([[0], [Number.NaN]], [0, 1]),
    ).toThrow("finite numbers");
  });
});

// A fit that throws leaves the model as it was: same predictions, same statistics, same parameters.
describe("failed refit", () => {
  const X = [[1], [2], [3], [4], [5], [6]];
  const y = [3, 5, 8, 9, 11, 14];
  const labels = [0, 1, 0, 1, 1, 1];
  const dependent = X.map(([x]) => [x!, 2 * x!, 7]);
  const other = [10, 10, 10, 20, 20, 20];
  const otherLabels = [1, 1, 1, 0, 0, 0];
  const missing = [Number.NaN, 1, 2, 3, 4, 5];
  const unitsTooSmall = X.map(([x]) => [x! * 1e-310]);
  const linear = (model: LinearRegression) => ({
    parameters: [model.intercept, ...model.coefficients],
    residuals: model.residuals(),
    statistics: model.statistics(),
    summary: model.summary(),
  });

  const cases: {
    name: string;
    model: Predictor & { fit(X: DataInput, y: number[]): unknown };
    y: number[];
    refits: [DataInput, number[]][];
    state?: (model: never) => unknown;
  }[] = [
    { name: "LinearRegression", model: new LinearRegression(), y, refits: [[dependent, other]] },
    {
      name: "PolynomialRegression",
      model: new PolynomialRegression({ degree: 2 }),
      y,
      refits: [
        [[1, 1, 1, 1, 1, 1], other],
        [[1, 2, 1, 2, 1, 2], other],
      ],
    },
    {
      name: "WeightedRegression",
      model: new WeightedRegression({ weights: [1, 2, 1, 2, 1, 2] }),
      y,
      refits: [[dependent, other]],
    },
    { name: "RobustRegression", model: new RobustRegression(), y, refits: [[dependent, other]] },
    {
      name: "RidgeRegression",
      model: new RidgeRegression({ alpha: 0 }),
      y,
      refits: [[dependent, other]],
    },
    {
      name: "LassoRegression",
      model: new LassoRegression({ alpha: 0.01 }),
      y,
      refits: [
        [dependent, missing],
        [unitsTooSmall, other],
      ],
    },
    {
      name: "ElasticNet",
      model: new ElasticNet({ alpha: 0.01 }),
      y,
      refits: [
        [dependent, missing],
        [unitsTooSmall, other],
      ],
    },
    {
      name: "LogisticRegression",
      model: new LogisticRegression(),
      y: labels,
      refits: [
        [dependent, otherLabels],
        [dependent, other],
      ],
      state: (model: LogisticRegression) => [
        model.intercept,
        model.coefficients,
        model.predictProbability(X),
        model.statistics(),
      ],
    },
    {
      name: "MulticlassLogisticRegression",
      model: new MulticlassLogisticRegression(),
      y: [0, 0, 1, 1, 2, 2],
      refits: [
        [dependent, missing],
        [unitsTooSmall, [5, 5, 5, 6, 6, 6]],
      ],
      state: (model: MulticlassLogisticRegression) => [
        model.classes,
        model.weights.toArray(),
        model.predictProbability(X),
        model.statistics(),
      ],
    },
    {
      name: "KNearestNeighbors",
      model: new KNearestNeighbors({ k: 3 }),
      y: labels,
      refits: [
        [dependent, missing],
        [dependent.slice(0, 2), [1, 1]],
      ],
      state: (model: KNearestNeighbors) => model.neighbors([2]),
    },
    {
      name: "NeuralNetwork",
      // The second fit asks for more memory than an array can have
      model: new NeuralNetwork({
        layers: [{ units: 1_000_000 }],
        epochs: 1,
        learningRate: 1e-9,
        task: "classification",
      }),
      y: labels,
      refits: [[[new Array<number>(1_000_000).fill(1)], [7]]],
      state: (model: NeuralNetwork) => model.predictRaw(X.slice(0, 2)),
    },
  ];

  for (const { name, model, y: target, refits, state } of cases) {
    test(`${name} keeps the previous fit`, () => {
      model.fit(X, target);
      const snapshot = () =>
        structuredClone([model.predict(X), (state ?? linear)(model as never)] as unknown[]);
      const before = snapshot();
      for (const [refitX, refitY] of refits) {
        expect(() => model.fit(refitX, refitY)).toThrow();
        expect(snapshot()).toEqual(before);
      }
    });

    test(`${name} does not change with the arrays it was fitted on`, () => {
      const rows = X.map((row) => [...row]);
      const values = [...target];
      model.fit(rows, values);
      const snapshot = () =>
        structuredClone([model.predict(X), (state ?? linear)(model as never)] as unknown[]);
      const before = snapshot();
      rows.forEach((row) => {
        row[0] = 100 - row[0]!;
      });
      rows.push([7]);
      values.reverse();
      values.push(1);
      expect(snapshot()).toEqual(before);
    });

    test(`${name} stays unfitted when its first fit fails`, () => {
      // biome-ignore lint/suspicious/noExplicitAny: every constructor takes its own options
      const Model = model.constructor as any;
      const fresh = new Model({ alpha: 0, k: 1, layers: [], weights: [1, 1, 1, 1, 1, 1] });
      expect(() => fresh.fit(X, missing)).toThrow();
      expect(() => fresh.predict(X)).toThrow("not been fitted");
    });
  }
});
