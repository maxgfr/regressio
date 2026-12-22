import { describe, expect, test } from "bun:test";
import { fileURLToPath } from "node:url";
import { deserialize } from "node:v8";
import type { EngineResults } from "./engine-results";

// Both engines must give the same, true, answers. A fresh process is needed to see the TypeScript
// one: here another test file may already have loaded WASM.
const run = Bun.spawnSync([
  process.execPath,
  fileURLToPath(new URL("./engine-results.ts", import.meta.url)),
]);
if (run.exitCode !== 0) throw new Error(run.stderr.toString());
const { engineAtImport, engineAfterWait, typescript, wasm } = deserialize(
  run.stdout,
) as EngineResults;

const size = typescript.eigenvalues.length;

test("the two runs used the two engines", () => {
  expect(engineAtImport).toBe("typescript");
  expect(engineAfterWait).toBe("wasm");
});

for (const [engine, results] of [
  ["TypeScript", typescript],
  ["WASM", wasm],
] as const) {
  describe(`${engine} engine`, () => {
    test("condition numbers", () => {
      expect(results.conditionNumber).toBeCloseTo(3, 10);
      expect(results.conditionNumberTiny).toBeCloseTo(3, 10);
      expect(results.conditionNumberWide).toBeCloseTo(3, 10);
      expect(results.conditionNumberSingular).toBe(Infinity);
    });

    test("eigenvalues of the second-difference matrix", () => {
      results.eigenvalues.forEach((value, i) => {
        const exact = 2 - 2 * Math.cos(((size - i) * Math.PI) / (size + 1));
        expect(value).toBeCloseTo(exact, 10);
      });
    });

    test("determinant of a matrix in small units", () => {
      expect(results.determinant / 1e-48).toBeCloseTo(1, 10);
    });

    test("constant and collinear features", () => {
      expect(results.lassoConstant[0]).toBeCloseTo(35.1 / 17.5, 10);
      expect(results.lassoConstant[1]).toBe(0);
      expect(results.correlation).toEqual([1, 0, 0, 1]);
      // r² between 1..6 and its squares is 0.95828…, whatever the constant column between them
      expect(results.vif[1]).toBe(1);
      expect(results.vif[0]).toBeCloseTo(23.96875, 8);
      expect(results.vifCollinear).toEqual([Infinity, Infinity]);
      expect(results.logisticConstant).toContain("singular");
      expect(results.ridgeSingular).toContain("positive-definite");
    });
  });
}

test("both engines agree on the penalised fits", () => {
  for (const key of ["lassoNoIntercept", "elasticNet"] as const) {
    typescript[key].forEach((value, i) => {
      expect(wasm[key][i]).toBeCloseTo(value, 10);
    });
  }
});
