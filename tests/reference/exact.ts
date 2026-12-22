// Least squares in exact rational arithmetic: every double is a fraction whose denominator is a power
// of two, so nothing below is rounded until the final conversion. It shares no code with the library.

export interface Fraction {
  n: bigint;
  d: bigint;
}

function gcd(a: bigint, b: bigint): bigint {
  let [x, y] = [a < 0n ? -a : a, b];
  while (y) [x, y] = [y, x % y];
  return x;
}

function fraction(n: bigint, d: bigint): Fraction {
  if (d === 0n) throw new Error("division by zero");
  const g = gcd(n, d < 0n ? -d : d) || 1n;
  const sign = d < 0n ? -1n : 1n;
  return { n: (sign * n) / g, d: (sign * d) / g };
}

/** The exact value of a double. */
export function exact(x: number): Fraction {
  let value = x;
  let d = 1n;
  while (!Number.isInteger(value)) {
    value *= 2;
    d *= 2n;
  }
  return fraction(BigInt(value), d);
}

export const add = (a: Fraction, b: Fraction) => fraction(a.n * b.d + b.n * a.d, a.d * b.d);
export const sub = (a: Fraction, b: Fraction) => fraction(a.n * b.d - b.n * a.d, a.d * b.d);
export const mul = (a: Fraction, b: Fraction) => fraction(a.n * b.n, a.d * b.d);
export const div = (a: Fraction, b: Fraction) => fraction(a.n * b.d, a.d * b.n);
const zero: Fraction = { n: 0n, d: 1n };
const one: Fraction = { n: 1n, d: 1n };

/** Nearest double, to about one unit in the last place. */
export function toNumber({ n, d }: Fraction): number {
  if (n === 0n) return 0;
  const shift = d.toString(2).length - (n < 0n ? -n : n).toString(2).length + 64;
  const quotient = shift >= 0 ? (n << BigInt(shift)) / d : n / (d << BigInt(-shift));
  return Number(quotient) * 2 ** -shift;
}

const dot = (a: Fraction[], b: Fraction[]) =>
  a.reduce((sum, v, i) => add(sum, mul(v, b[i]!)), zero);

/** Inverse by Gauss-Jordan elimination, or null when the matrix is singular: exactly, not nearly. */
function invert(A: Fraction[][]): Fraction[][] | null {
  const k = A.length;
  const M = A.map((row, i) => [...row, ...row.map((_, j) => (i === j ? one : zero))]);
  for (let c = 0; c < k; c++) {
    const pivot = M.findIndex((row, i) => i >= c && row[c]!.n !== 0n);
    if (pivot < 0) return null;
    [M[c], M[pivot]] = [M[pivot]!, M[c]!];
    const scale = M[c]![c]!;
    M[c] = M[c]!.map((v) => div(v, scale));
    for (let i = 0; i < k; i++) {
      const factor = M[i]![c]!;
      if (i !== c && factor.n !== 0n) M[i] = M[i]!.map((v, j) => sub(v, mul(factor, M[c]![j]!)));
    }
  }
  return M.map((row) => row.slice(k));
}

export interface ExactFit {
  /** The intercept first. */
  parameters: number[];
  standardErrors: number[];
  residualStandardError: number;
  fitted: number[];
  /** xᵢᵀ(XᵀWX)⁻¹xᵢ for each row. */
  leverage: number[];
  /** Variance inflation of each feature. */
  vif: number[];
}

/**
 * Weighted least squares with an intercept and an optional ridge penalty on the slopes, from the
 * normal equations. Null when the design is exactly singular. The standard errors, the leverage and
 * the variance inflation are those of the fit without a penalty.
 */
export function exactFit(
  X: number[][],
  y: number[],
  { weights, penalty = 0 }: { weights?: number[]; penalty?: number } = {},
): ExactFit | null {
  const rows = X.map((row) => [one, ...row.map(exact)]);
  const w = X.map((_, i) => (weights ? exact(weights[i]!) : one));
  const target = y.map(exact);
  const k = rows[0]!.length;
  const column = (j: number) => rows.map((row) => row[j]!);
  const weighted = (v: Fraction[]) => v.map((value, i) => mul(value, w[i]!));
  const gram = Array.from({ length: k }, (_, a) =>
    Array.from({ length: k }, (_, b) => dot(weighted(column(a)), column(b))),
  );
  const penalized = gram.map((row, a) =>
    row.map((v, b) => (a === b && a > 0 ? add(v, exact(penalty)) : v)),
  );
  const inverse = invert(gram);
  const penalizedInverse = invert(penalized);
  if (!inverse || !penalizedInverse) return null;

  const moments = Array.from({ length: k }, (_, a) => dot(weighted(column(a)), target));
  const parameters = penalizedInverse.map((row) => dot(row, moments));
  const fitted = rows.map((row) => dot(row, parameters));
  const residuals = target.map((v, i) => sub(v, fitted[i]!));
  const variance = div(dot(weighted(residuals), residuals), exact(X.length - k));
  return {
    parameters: parameters.map(toNumber),
    standardErrors: inverse.map((row, j) => Math.sqrt(toNumber(mul(variance, row[j]!)))),
    residualStandardError: Math.sqrt(toNumber(variance)),
    fitted: fitted.map(toNumber),
    leverage: rows.map((row) =>
      toNumber(
        dot(
          row,
          inverse.map((r) => dot(r, row)),
        ),
      ),
    ),
    vif: Array.from({ length: k - 1 }, (_, i) => {
      const j = i + 1;
      const centered = sub(gram[j]![j]!, div(mul(gram[0]![j]!, gram[0]![j]!), gram[0]![0]!));
      return toNumber(mul(inverse[j]![j]!, centered));
    }),
  };
}
