import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { LinearRegression, PolynomialRegression } from "../../src";
import { LinearDesign, SingularDesignError } from "../../src/core/design";
import { dependentDesigns } from "./invariance-cases";

// NIST Statistical Reference Datasets, linear least squares: data and values certified to 15
// digits, https://www.itl.nist.gov/div898/strd/lls/lls.shtml. The files are NIST's own.

interface Certified {
  estimates: number[];
  deviations: number[];
  residualDeviation: number;
  rSquared: number;
  fStatistic: number;
  y: number[];
  x: number[][];
}

function load(name: string): Certified {
  const text = readFileSync(resolve(import.meta.dir, `../fixtures/nist/${name}.dat`), "utf8");
  const numbers = (line: string) => line.trim().split(/\s+/).map(Number);
  const parameters = [...text.matchAll(/^\s*B\d+\s+(\S+)\s+(\S+)\s*$/gm)];
  const dataStart = text.lastIndexOf("Data:");
  const rows = text.slice(text.indexOf("\n", dataStart)).trim().split(/\r?\n/).map(numbers);
  const regression = /^Regression\s+\S+\s+\S+\s+\S+\s+(\S+)/m.exec(text)![1]!;
  return {
    estimates: parameters.map((p) => Number(p[1])),
    deviations: parameters.map((p) => Number(p[2])),
    residualDeviation: Number(/Standard Deviation\s+(\S+)\s*$/m.exec(text)![1]),
    rSquared: Number(/R-Squared\s+(\S+)/.exec(text)![1]),
    fStatistic: Number(regression),
    y: rows.map((row) => row[0]!),
    x: rows.map((row) => row.slice(1)),
  };
}

/** Correct significant digits (NIST's log relative error), absolute when the certified value is 0. */
function digits(actual: number, certified: number): number {
  if (actual === certified) return 15;
  const error = Math.abs(actual - certified) / (certified === 0 ? 1 : Math.abs(certified));
  return Math.min(15, -Math.log10(error));
}

const powers = (degree: number) => (row: number[]) =>
  Array.from({ length: degree }, (_, d) => row[0]! ** (d + 1));

// Expected digits follow the conditioning: 16 minus the log of the condition number is what
// double precision leaves to any stable algorithm.
const cases: {
  name: string;
  design: (row: number[]) => number[];
  fitIntercept?: boolean;
  digits: number;
}[] = [
  { name: "Norris", design: (row) => row, digits: 11 },
  { name: "Pontius", design: powers(2), digits: 10 },
  { name: "NoInt1", design: (row) => row, fitIntercept: false, digits: 12 },
  { name: "NoInt2", design: (row) => row, fitIntercept: false, digits: 12 },
  { name: "Longley", design: (row) => row, digits: 9 },
  { name: "Wampler1", design: powers(5), digits: 8 },
  { name: "Wampler2", design: powers(5), digits: 10 },
  { name: "Wampler3", design: powers(5), digits: 8 },
  { name: "Wampler4", design: powers(5), digits: 7 },
  { name: "Wampler5", design: powers(5), digits: 5 },
  { name: "Filip", design: powers(10), digits: 6 },
];

describe("NIST StRD linear regression", () => {
  for (const { name, design, fitIntercept = true, digits: expected } of cases) {
    test(`${name}: certified estimates, deviations, R² and F`, () => {
      const certified = load(name);
      const perfect = certified.fStatistic === Number.POSITIVE_INFINITY;
      expect(perfect).toBe(name === "Wampler1" || name === "Wampler2");
      const model = new LinearRegression({ fitIntercept }).fit(
        certified.x.map(design),
        certified.y,
      );
      const estimates = fitIntercept
        ? [model.intercept, ...model.coefficients]
        : model.coefficients;
      expect(certified.estimates.length).toBe(estimates.length);
      const stats = model.statistics();
      const report = {
        estimates: Math.min(...estimates.map((b, i) => digits(b, certified.estimates[i]!))),
        deviations: Math.min(
          ...stats.standardErrors.map((se, i) => digits(se, certified.deviations[i]!)),
        ),
        rSquared: digits(stats.rSquared, certified.rSquared),
        residual: digits(stats.residualStandardError, certified.residualDeviation),
        ...(perfect ? {} : { f: digits(stats.fStatistic, certified.fStatistic) }),
      };
      for (const value of Object.values(report)) {
        expect(value, JSON.stringify(report)).toBeGreaterThanOrEqual(expected);
      }
      if (perfect) {
        // The certified F is infinite and the certified residuals zero. Those computed here are
        // rounding errors of y: F is what they leave of the variance of y, which is exact.
        const n = certified.y.length;
        const mean = certified.y.reduce((sum, v) => sum + v, 0) / n;
        const variation = certified.y.reduce((sum, v) => sum + (v - mean) ** 2, 0);
        const rounding = 1e-14 * Math.max(...certified.y);
        expect(stats.residualStandardError).toBeLessThan(rounding);
        expect(stats.fStatistic).toBeGreaterThan(variation / 5 / rounding ** 2);
        expect(stats.fPValue).toBeLessThan(1e-100);
      }
    });
  }

  for (const [name, degree, expected] of [
    ["Pontius", 2, 10],
    ["Wampler1", 5, 8],
    ["Wampler2", 5, 11],
    ["Wampler3", 5, 8],
    ["Wampler4", 5, 7],
    ["Wampler5", 5, 6],
    ["Filip", 10, 12],
  ] as const) {
    test(`${name} through PolynomialRegression`, () => {
      const certified = load(name);
      const model = new PolynomialRegression({ degree }).fit(certified.x.flat(), certified.y);
      const stats = model.statistics();
      const parameters = [model.intercept, ...model.coefficients];
      const report = {
        estimates: Math.min(...parameters.map((b, i) => digits(b, certified.estimates[i]!))),
        deviations: Math.min(
          ...stats.standardErrors.map((se, i) => digits(se, certified.deviations[i]!)),
        ),
      };
      expect(report.estimates, JSON.stringify(report)).toBeGreaterThanOrEqual(expected);
      expect(report.deviations, JSON.stringify(report)).toBeGreaterThanOrEqual(expected);
    });
  }
});

// A design is refused from 1 on. The hardest full-rank ones known stay far below, exact linear
// relations between columns stay far above, and no order of the columns moves either.
describe("margin of the rank decision", () => {
  const reversed = (X: number[][]) => X.map((row) => [...row].reverse());

  for (const { name, design, fitIntercept = true } of cases) {
    test(`${name} is accepted with a margin of 300 or more`, () => {
      const X = load(name).x.map(design);
      for (const columns of [X, reversed(X)]) {
        const { dependence } = new LinearDesign(columns, { fitIntercept });
        expect(dependence).toBeLessThan(1 / 300);
      }
    });
  }

  for (const [name, X] of Object.entries(dependentDesigns)) {
    test(`exact relation (${name}) is refused with a margin of 10 or more`, () => {
      for (const columns of [X, reversed(X)]) {
        let dependence = 0;
        try {
          dependence = new LinearDesign(columns, { fitIntercept: true }).dependence;
        } catch (error) {
          expect(error).toBeInstanceOf(SingularDesignError);
          dependence = (error as SingularDesignError).dependence;
        }
        expect(dependence).toBeGreaterThan(10);
      }
    });
  }
});
