import { serialize } from "node:v8";
import {
  conditionNumber,
  correlationMatrix,
  ElasticNet,
  isWasmActive,
  LassoRegression,
  LogisticRegression,
  Matrix,
  RidgeRegression,
  vif,
} from "../../src";
import { eigenvalues } from "../../src/core/decompositions";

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

const compute = () => ({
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
