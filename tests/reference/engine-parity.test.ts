import { describe, expect, test } from "bun:test";
import { fileURLToPath } from "node:url";
import { deserialize } from "node:v8";
import type { EngineResults } from "./engine-results";
import { exactFit } from "./exact";
import { datasets, transforms } from "./invariance-cases";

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

    // Rounding error grows with n: a tolerance that ignores it lets collinear features through.
    for (const { n, collinear, near } of results.rank) {
      test(`collinear features are refused at n = ${n}, nearly collinear ones are not`, () => {
        for (const design of collinear) {
          expect(design.linear, design.name).toContain("singular");
          expect(design.logistic, design.name).toContain("singular");
          expect(design.conditionNumber, design.name).toBe(Infinity);
          // A constant is collinear with the intercept, not with the other feature.
          for (const value of design.vif) {
            if (design.name === "constant") expect(value).toBeCloseTo(1, 10);
            else expect(value, design.name).toBe(Infinity);
          }
        }
        expect(near.linear[0]! + near.linear[1]!).toBeCloseTo(2, 6);
        expect(near.logistic.every(Number.isFinite)).toBe(true);
        for (const value of near.vif) expect(value / near.exactVif).toBeCloseTo(1, 4);
        expect(near.conditionNumber).toBeGreaterThan(1e6);
        expect(near.conditionNumber).toBeLessThan(1e9);
      });
    }
  });
}

/** What a run gave, unless it threw: then the message is all there is, and the test says so. */
function given<T>(result: T | string): T {
  if (typeof result === "string") throw new Error(`the run threw: ${result}`);
  return result;
}

/** Largest relative difference between two lists, relative to the largest entry of the second. */
function distance(actual: number[], expected: number[]): number {
  expect(actual.length).toBe(expected.length);
  const size = Math.max(...expected.map(Math.abs)) || 1;
  // Math.max returns NaN as soon as one entry is NaN
  return Math.max(...actual.map((value, i) => Math.abs(value - expected[i]!))) / size;
}

// The shifts are exact and leave the deviations from the mean as they were. Multiplying by a power
// of ten rounds each value, which a shift of 1e7 then makes 1e7 times larger next to the spread.
const tolerance = (name: string) => (name === "all at once" ? 1e-7 : 1e-10);

for (const [engine, { invariance }] of [
  ["TypeScript", typescript],
  ["WASM", wasm],
] as const) {
  describe(`${engine} engine: shifted, scaled and permuted features`, () => {
    for (const [t, { name }] of transforms.entries()) {
      test(`least squares on features ${name} match exact rational arithmetic`, () => {
        for (const [d, { X, y, weights }] of datasets.entries()) {
          const exact = exactFit(X, y)!;
          const result = given(invariance.fits[d]![t]!);
          for (const [fit, reference] of [
            [result.ols, exact],
            [result.wls, exactFit(X, y, { weights })!],
          ] as const) {
            const limit = tolerance(name);
            expect(distance(fit.coefficients, reference.parameters.slice(1))).toBeLessThan(limit);
            expect(distance(fit.fitted, reference.fitted)).toBeLessThan(limit);
            expect(distance(fit.standardErrors, reference.standardErrors.slice(1))).toBeLessThan(
              limit,
            );
            expect(fit.residualStandardError / reference.residualStandardError).toBeCloseTo(1, 6);
          }
          expect(distance(result.leverage, exact.leverage)).toBeLessThan(tolerance(name));
          expect(distance(result.vif, exact.vif)).toBeLessThan(tolerance(name));

          // Half-widths: t(0.975, 20)·s·√h and t·s·√(1 + h)
          const quantile = 2.0859634472658364;
          const s = exact.residualStandardError;
          const h = exact.leverage.slice(0, 3);
          const confidence = h.map((value) => quantile * s * Math.sqrt(value));
          const prediction = h.map((value) => quantile * s * Math.sqrt(1 + value));
          expect(distance(result.confidence, confidence)).toBeLessThan(1e-7);
          expect(distance(result.prediction, prediction)).toBeLessThan(1e-7);
        }
      });

      test(`every other result on features ${name} is that of the features as given`, () => {
        for (const [d] of datasets.entries()) {
          const reference = given(typescript.invariance.fits[d]![0]!);
          const result = given(invariance.fits[d]![t]!);
          for (const key of ["ols", "wls", "robust", "lasso", "elastic"] as const) {
            for (const [field, value] of Object.entries(result[key])) {
              const expected = reference[key][field as keyof typeof value] as number | number[];
              expect(
                distance([value].flat(), [expected].flat()),
                `${key} ${field}, dataset ${d}`,
              ).toBeLessThan(1e-6);
            }
          }
          for (const key of ["logistic", "probabilities", "multiclass", "correlation"] as const) {
            expect(distance(result[key], reference[key]), `${key}, dataset ${d}`).toBeLessThan(
              1e-7,
            );
          }
        }
      });

      if (!/scaled|units|once/.test(name)) {
        test(`ridge on features ${name} matches exact rational arithmetic`, () => {
          for (const [d, { X, y }] of datasets.entries()) {
            const { parameters } = exactFit(X, y, { penalty: 2.5 })!;
            expect(distance(given(invariance.ridge[d]![t]!), parameters.slice(1))).toBeLessThan(
              1e-10,
            );
          }
        });
      }
    }

    test("an exactly dependent design is refused in every order of its columns", () => {
      expect(invariance.dependent.length).toBe(30);
      for (const { name, fits, vif } of invariance.dependent) {
        for (const [model, outcome] of Object.entries(fits)) {
          const reason =
            model === "ridge" ? "definite" : model === "bootstrap" ? "collinear" : "singular";
          expect(outcome, `${model}: ${name}`).toContain(reason);
        }
        expect(vif, name).toEqual([Infinity, Infinity, Infinity]);
      }
    });

    test("logistic regression of two groups gives their proportions, 1/20 and 19/20", () => {
      for (const [low, high] of invariance.twoGroups.map(given)) {
        expect(low).toBeCloseTo(0.05, 9);
        expect(high).toBeCloseTo(0.95, 9);
      }
    });

    test("bootstrap of an exact plane gives its slopes in every unit and from every origin", () => {
      for (const slopes of invariance.bootstrap.map(given)) {
        expect(distance(slopes, [3, -2])).toBeLessThan(1e-12);
      }
    });

    test("condition number, norm, eigenvalues and neighbours do not depend on the units", () => {
      for (const value of invariance.conditionNumbers) expect(value).toBeCloseTo(3, 10);
      for (const value of invariance.norms) expect(value).toBeCloseTo(5, 10);
      for (const values of invariance.eigenvalues.map(given)) {
        for (const [i, value] of values.entries()) {
          expect(value).toBeCloseTo((values.length === 2 ? [3, 1] : [3, 2, 1])[i]!, 10);
        }
      }
      for (const label of invariance.neighbours) expect(label).toEqual([2]);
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
