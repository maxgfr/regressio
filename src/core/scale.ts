import type { DataMatrix } from "../types";

/** Euclidean norm that neither overflows nor underflows. */
export function norm2(x: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += x[i]! * x[i]!;
  // Between these bounds no square overflowed, and one that vanished would not have counted.
  if (sum > 1e-280 && sum < 1e280) return Math.sqrt(sum);

  let max = 0;
  for (let i = 0; i < x.length; i++) max = Math.max(max, Math.abs(x[i]!));
  if (max === 0 || !Number.isFinite(max)) return max;
  sum = 0;
  for (let i = 0; i < x.length; i++) sum += (x[i]! / max) ** 2;
  return max * Math.sqrt(sum);
}

/**
 * Mean of the values, as the sum `center + offset` of two numbers: `(x − center) − offset` keeps
 * the digits of a spread that is tiny next to the mean, where `x − mean` keeps the rounding error
 * of the mean.
 */
export interface Mean {
  center: number;
  offset: number;
}

export function meanOf(values: ArrayLike<number>, weights?: ArrayLike<number>): Mean {
  const n = values.length;
  let total = n;
  let sum = 0;
  if (weights) {
    total = 0;
    for (let i = 0; i < n; i++) {
      total += weights[i]!;
      sum += weights[i]! * values[i]!;
    }
  } else {
    for (let i = 0; i < n; i++) sum += values[i]!;
  }
  let center = sum / total;
  if (!Number.isFinite(center)) {
    center = 0;
    for (let i = 0; i < n; i++) center += values[i]! * ((weights ? weights[i]! : 1) / total);
  }
  let rest = 0;
  for (let i = 0; i < n; i++) rest += (weights ? weights[i]! : 1) * (values[i]! - center);
  return { center, offset: rest / total };
}

/**
 * Rounding error of a value that was rounded once when it was computed and once more when it was
 * stored, relative to that value.
 */
const DATA_ROUNDING = 2 * Number.EPSILON;

export interface ScaledColumns {
  /** `columns[j][i] = ((x_ij − center_j) − offset_j) / scale_j`, zero in a constant column. */
  columns: Float64Array[];
  /** Zero without an intercept: nothing in the model could then absorb the shift. */
  means: Mean[];
  /** Root mean square of the centered column; zero when it is no more than rounding error. */
  scales: number[];
  /** Rounding error that the values of the column carry, on the scale of `scales`. */
  noise: number[];
}

/** Columns of X centered (when the model has an intercept to absorb the shift) and scaled to unit spread. */
export function scaleColumns(
  X: DataMatrix,
  centered: boolean,
  weights?: ArrayLike<number>,
): ScaledColumns {
  const n = X.length;
  const p = X[0]!.length;
  let total = n;
  if (weights) {
    total = 0;
    for (let i = 0; i < n; i++) total += weights[i]!;
  }
  const rootMeanSquare = (column: Float64Array) =>
    norm2(weights ? column.map((value, i) => value * Math.sqrt(weights[i]!)) : column) /
    Math.sqrt(total);

  const result: ScaledColumns = { columns: [], means: [], scales: [], noise: [] };
  for (let j = 0; j < p; j++) {
    const column = new Float64Array(n);
    for (let i = 0; i < n; i++) column[i] = X[i]![j]!;
    const noise = DATA_ROUNDING * rootMeanSquare(column);
    const mean = centered ? meanOf(column, weights) : { center: 0, offset: 0 };
    for (let i = 0; i < n; i++) column[i] = column[i]! - mean.center - mean.offset;
    const spread = rootMeanSquare(column);
    const scale = spread > noise ? spread : 0;
    for (let i = 0; i < n; i++) column[i] = scale > 0 ? column[i]! / scale : 0;
    result.columns.push(column);
    result.means.push(mean);
    result.scales.push(scale);
    result.noise.push(noise);
  }
  return result;
}
