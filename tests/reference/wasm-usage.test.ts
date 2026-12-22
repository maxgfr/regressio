import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const run = Bun.spawnSync([
  process.execPath,
  fileURLToPath(new URL("./wasm-usage.ts", import.meta.url)),
]);
if (run.exitCode !== 0) throw new Error(run.stderr.toString());
const usage: Record<string, string[]> = JSON.parse(run.stdout.toString());

test("the operations that run in Rust once the engine is active", () => {
  expect(usage).toEqual({
    LinearRegression: [],
    PolynomialRegression: [],
    RidgeRegression: [],
    WeightedRegression: [],
    RobustRegression: [],
    LassoRegression: ["coordinate_descent"],
    ElasticNet: ["coordinate_descent"],
    LogisticRegression: ["irls_logistic"],
    MulticlassLogisticRegression: [
      "matrix_multiply",
      "matrix_scale",
      "matrix_subtract",
      "matrix_transpose",
      "softmax_rows",
    ],
    KNearestNeighbors: ["euclidean_distances", "manhattan_distances"],
    NeuralNetwork: [],
    residualDiagnostics: [],
    intervals: [],
    "residual tests": [],
    vif: ["vif"],
    correlationMatrix: ["correlation_matrix"],
    conditionNumber: ["svd"],
    bootstrapCoefficients: ["bootstrap_ols"],
    preprocessing: [],
    Matrix: [
      "determinant",
      "frobenius_norm",
      "matrix_add",
      "matrix_multiply",
      "matrix_scale",
      "matrix_subtract",
      "matrix_transpose",
      "vector_dot",
    ],
  });
});

test("the README says the same", () => {
  const readme = readFileSync(new URL("../../README.md", import.meta.url), "utf8");
  const section = readme.slice(
    readme.indexOf("## WASM Acceleration"),
    readme.indexOf("### Rebuilding WASM"),
  );
  const line = (start: string) => section.split("\n").find((l) => l.startsWith(start))!;
  const names = (text: string) => [...text.matchAll(/`(\w+)`/g)].map((match) => match[1]!);
  const rust = names(line("- **In Rust"));
  const typescript = names(line("- **In TypeScript"));
  for (const [operation, functions] of Object.entries(usage)) {
    if (/^[A-Z]|vif|Matrix|Number|bootstrap/.test(operation)) {
      const expected = functions.length > 0 ? rust : typescript;
      expect(expected, `${operation} calls ${functions}`).toContain(operation);
    }
  }
  expect(rust.filter((name) => typescript.includes(name))).toEqual([]);
});
