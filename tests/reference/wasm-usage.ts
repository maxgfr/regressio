// Run in its own process by wasm-usage.test.ts: prints the Rust functions that each public operation
// calls once the engine is active. The exports are wrapped before the library loads them.

const calls = new Set<string>();
const instantiate = WebAssembly.instantiate;
WebAssembly.instantiate = (async (bytes: BufferSource, imports: WebAssembly.Imports) => {
  const { instance, module } = await instantiate(bytes, imports);
  const exports = Object.fromEntries(
    Object.entries(instance.exports).map(([name, value]) => [
      name,
      typeof value === "function" && !name.startsWith("__")
        ? (...args: unknown[]) => {
            calls.add(name);
            return value(...args);
          }
        : value,
    ]),
  );
  return { module, instance: { exports } };
}) as typeof WebAssembly.instantiate;

const r = await import("../../src");
for (let i = 0; i < 500 && !r.isWasmActive(); i++) await Bun.sleep(10);
if (!r.isWasmActive()) throw new Error("the WASM engine did not load");

const X = [1, 2, 3, 4, 5, 6, 7, 8].map((x) => [x, (x * 5) % 7]);
const x = X.map((row) => row[0]!);
const y = [2, 4, 5, 9, 9, 12, 15, 15];
const labels = [0, 1, 0, 0, 1, 1, 0, 1];
const weights = [1, 2, 1, 2, 1, 2, 1, 2];
const inference = (model: InstanceType<typeof r.LinearRegression>) => {
  model.predict(X);
  model.statistics();
};
const M = r.Matrix.fromArray([
  [2, 1, 0],
  [1, 3, 1],
  [0, 1, 4],
]);

const operations: Record<string, () => unknown> = {
  LinearRegression: () => inference(new r.LinearRegression().fit(X, y)),
  PolynomialRegression: () => new r.PolynomialRegression().fit(x, y).statistics(),
  RidgeRegression: () => inference(new r.RidgeRegression().fit(X, y)),
  WeightedRegression: () => inference(new r.WeightedRegression().fit(X, y, weights)),
  RobustRegression: () => inference(new r.RobustRegression().fit(X, y)),
  LassoRegression: () => inference(new r.LassoRegression().fit(X, y)),
  ElasticNet: () => inference(new r.ElasticNet().fit(X, y)),
  LogisticRegression: () => new r.LogisticRegression().fit(X, labels).statistics(),
  MulticlassLogisticRegression: () => new r.MulticlassLogisticRegression().fit(X, labels),
  KNearestNeighbors: () => {
    for (const distance of ["euclidean", "manhattan"] as const) {
      new r.KNearestNeighbors({ k: 3, distance }).fit(X, labels).predict(X);
    }
  },
  NeuralNetwork: () =>
    new r.NeuralNetwork({ layers: [{ units: 3 }], epochs: 2 }).fit(X, y).predict(X),
  residualDiagnostics: () => r.residualDiagnostics(X, y, x),
  intervals: () => [r.confidenceInterval(X, y, x, X, x), r.predictionInterval(X, y, x, X, x)],
  "residual tests": () => [r.durbinWatson(y), r.shapiroWilk(y), r.breuschPagan(X, y)],
  vif: () => r.vif(X),
  correlationMatrix: () => r.correlationMatrix(X),
  conditionNumber: () => r.conditionNumber(X),
  bootstrapCoefficients: () => r.bootstrapCoefficients(X, y, 50),
  preprocessing: () => [r.standardize(X), r.normalize(X), r.polynomialFeatures(X, 2)],
  Matrix: () => [
    M.multiply(M),
    M.transpose(),
    M.add(M),
    M.subtract(M),
    M.scale(2),
    M.getColumn(0).dot(M.getColumn(1)),
    M.norm(),
    M.determinant(),
  ],
};

const usage: Record<string, string[]> = {};
for (const [name, run] of Object.entries(operations)) {
  calls.clear();
  run();
  usage[name] = [...calls].sort();
}
console.log(JSON.stringify(usage));
