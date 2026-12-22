import { serialize } from "node:v8";
import {
  conditionNumber,
  correlationMatrix,
  ElasticNet,
  isWasmActive,
  LassoRegression,
  LinearRegression,
  LogisticRegression,
  Matrix,
  RidgeRegression,
  vif,
} from "../../src";
import { eigenvalues } from "../../src/core/decompositions";
import { invariance } from "./invariance-cases";

// Run in its own process by engine-parity.test.ts. The WASM engine loads asynchronously: what runs
// while this module is evaluated is the TypeScript fallback, what runs after the wait is WASM.

const X = [1, 2, 3, 4, 5, 6];
const y = [2, 4.1, 5.9, 8.2, 9.9, 12.1];
const withConstant = X.map((x) => [x, 3]);
const collinear = X.map((x) => [x, x]);
const size = 12;

/** The second-difference matrix: its eigenvalues are 2 − 2cos(kπ/(n + 1)). */
function secondDifference(): Matrix {
  const T = Matrix.zeros(size, size);
  for (let i = 0; i < size; i++) {
    T.set(i, i, 2);
    if (i > 0) {
      T.set(i, i - 1, -1);
      T.set(i - 1, i, -1);
    }
  }
  return T;
}

function attempt(run: () => unknown): unknown {
  try {
    return run();
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
}

/** Collinear and nearly collinear designs of n rows, from a fixed linear congruential generator. */
function designs(n: number) {
  let state = n;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  const rows = Array.from({ length: n }, () => ({
    a: normal(),
    b: normal(),
    noise: normal(),
    category: Math.floor(random() * 3),
    label: random() < 0.5 ? 0 : 1,
  }));
  return {
    labels: rows.map((r) => r.label),
    collinear: {
      constant: rows.map((r) => [r.a, 0.1]),
      dummies: rows.map((r) => [0, 1, 2].map((c) => (r.category === c ? 1 : 0))),
      sum: rows.map((r) => [r.a, r.b, r.a + r.b]),
      scaled: rows.map((r) => [r.a, 0.3 * r.a]),
    },
    near: rows.map((r) => [r.a, r.a + 1e-7 * r.noise]),
  };
}

const sizes = [10, 1000, 20_000];

const rank = () =>
  sizes.map((n) => {
    const { labels, collinear, near } = designs(n);
    return {
      n,
      collinear: Object.entries(collinear).map(([name, X]) => ({
        name,
        linear: attempt(() => new LinearRegression().fit(X, labels).coefficients),
        logistic: attempt(() => new LogisticRegression().fit(X, labels).coefficients),
        vif: vif(X),
        conditionNumber: conditionNumber(X.map((row) => [1, ...row])),
      })),
      near: {
        linear: new LinearRegression().fit(
          near,
          near.map(([a]) => 1 + 2 * a!),
        ).coefficients,
        logistic: new LogisticRegression().fit(near, labels).coefficients,
        vif: vif(near),
        // 1/(1 − r²) for a and a + d, from the deviations of d around its regression on a
        exactVif: nearVif(near),
        conditionNumber: conditionNumber(near),
      },
    };
  });

/** VIF of a and c = a + d, computed on d = c − a so that nothing cancels. */
function nearVif(X: number[][]): number {
  const mean = (v: number[]) => v.reduce((sum, x) => sum + x, 0) / v.length;
  const center = (v: number[]) => {
    const m = mean(v);
    return v.map((x) => x - m);
  };
  const dot = (u: number[], v: number[]) => u.reduce((sum, x, i) => sum + x * v[i]!, 0);
  const a = center(X.map((row) => row[0]!));
  const c = center(X.map((row) => row[1]!));
  const d = center(X.map((row) => row[1]! - row[0]!));
  return dot(c, c) / (dot(d, d) - dot(a, d) ** 2 / dot(a, a));
}

const compute = () => ({
  invariance: invariance(),
  rank: rank(),
  conditionNumber: conditionNumber([
    [2, 1],
    [1, 2],
  ]),
  conditionNumberTiny: conditionNumber([
    [2e-20, 1e-20],
    [1e-20, 2e-20],
  ]),
  conditionNumberWide: conditionNumber([
    [0, 3, 0],
    [0, 0, 1],
  ]),
  conditionNumberSingular: conditionNumber(collinear),
  eigenvalues: eigenvalues(secondDifference()),
  determinant: new Matrix(3, 3, [1e-16, 0, 0, 0, 1e-16, 0, 0, 0, 1e-16]).determinant(),
  lassoConstant: new LassoRegression({ alpha: 0 }).fit(withConstant, y).coefficients,
  lassoNoIntercept: new LassoRegression({ alpha: 0.1, fitIntercept: false }).fit(X, y).coefficients,
  elasticNet: new ElasticNet({ alpha: 0.1, tolerance: 1e-12 }).fit(
    X.map((x) => [x, x * x]),
    y,
  ).coefficients,
  correlation: correlationMatrix(withConstant).flat(),
  vif: vif(X.map((x) => [x, 3, x * x])),
  vifCollinear: vif(collinear),
  logisticConstant: attempt(
    () => new LogisticRegression().fit(withConstant, [0, 1, 0, 1, 0, 1]).coefficients,
  ),
  ridgeSingular: attempt(() => new RidgeRegression({ alpha: 0 }).fit(collinear, y).coefficients),
});

const engineAtImport = isWasmActive() ? "wasm" : "typescript";
const typescript = compute();
for (let i = 0; i < 500 && !isWasmActive(); i++) await Bun.sleep(10);
const engineAfterWait = isWasmActive() ? "wasm" : "typescript";
const results = { engineAtImport, engineAfterWait, typescript, wasm: compute() };
export type EngineResults = typeof results;
await Bun.write(Bun.stdout, serialize(results));
