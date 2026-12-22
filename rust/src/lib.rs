use wasm_bindgen::prelude::*;

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn matrix_multiply_internal(
    a: &[f64], a_rows: usize, a_cols: usize,
    b: &[f64], _b_rows: usize, b_cols: usize,
) -> Vec<f64> {
    let mut result = vec![0.0; a_rows * b_cols];
    for i in 0..a_rows {
        for k in 0..a_cols {
            let a_ik = a[i * a_cols + k];
            for j in 0..b_cols {
                result[i * b_cols + j] += a_ik * b[k * b_cols + j];
            }
        }
    }
    result
}

/// Euclidean norm that neither overflows nor underflows (same as norm2 in scale.ts).
fn norm2(x: &[f64]) -> f64 {
    let sum: f64 = x.iter().map(|v| v * v).sum();
    // Between these bounds no square overflowed, and one that vanished would not have counted.
    if sum > 1e-280 && sum < 1e280 { return sum.sqrt(); }

    let max = x.iter().fold(0.0_f64, |m, v| if m.is_nan() || v.is_nan() { f64::NAN } else { m.max(v.abs()) });
    if max == 0.0 || !max.is_finite() { return max; }
    max * x.iter().map(|v| (v / max) * (v / max)).sum::<f64>().sqrt()
}

/// Mean of the values as the sum of two numbers, center + offset (same as meanOf in scale.ts):
/// (x - center) - offset keeps the digits of a spread that is tiny next to the mean.
#[derive(Clone, Copy, Default)]
struct Mean {
    center: f64,
    offset: f64,
}

impl Mean {
    fn of(values: &[f64], weights: Option<&[f64]>) -> Mean {
        let w = |i: usize| weights.map_or(1.0, |w| w[i]);
        let total: f64 = (0..values.len()).map(w).sum();
        let mut center = values.iter().enumerate().map(|(i, v)| w(i) * v).sum::<f64>() / total;
        if !center.is_finite() {
            center = values.iter().enumerate().map(|(i, v)| v * (w(i) / total)).sum();
        }
        let rest: f64 = values.iter().enumerate().map(|(i, v)| w(i) * (v - center)).sum();
        Mean { center, offset: rest / total }
    }

    fn deviation(&self, value: f64) -> f64 {
        value - self.center - self.offset
    }
}

/// Rounding error of a value rounded when it was computed and when it was stored (see scale.ts).
const DATA_ROUNDING: f64 = 2.0 * f64::EPSILON;

/// A column centered (if it may be) and scaled to unit root mean square. The scale is zero when the
/// spread is no more than rounding error (same as scaleColumns in scale.ts).
struct ScaledColumn {
    values: Vec<f64>,
    mean: Mean,
    scale: f64,
    noise: f64,
}

/// Column j of the row-major n × p matrix x.
fn scale_column(
    x: &[f64], n: usize, p: usize, j: usize,
    centered: bool, weights: Option<&[f64]>, total: f64,
) -> ScaledColumn {
    let mut values: Vec<f64> = (0..n).map(|i| x[i * p + j]).collect();
    let root_mean_square = |column: &[f64]| -> f64 {
        let norm = match weights {
            Some(w) => norm2(&column.iter().zip(w).map(|(v, w)| v * w.sqrt()).collect::<Vec<_>>()),
            None => norm2(column),
        };
        norm / total.sqrt()
    };
    let noise = DATA_ROUNDING * root_mean_square(&values);
    let mean = if centered { Mean::of(&values, weights) } else { Mean::default() };
    for v in values.iter_mut() { *v = mean.deviation(*v); }
    let spread = root_mean_square(&values);
    let scale = if spread > noise { spread } else { 0.0 };
    for v in values.iter_mut() { *v = if scale > 0.0 { *v / scale } else { 0.0 }; }
    ScaledColumn { values, mean, scale, noise }
}

/// Pearson correlation matrix; a constant column correlates with nothing (0).
fn correlation_internal(x: &[f64], n: usize, p: usize) -> Vec<f64> {
    let columns: Vec<Vec<f64>> =
        (0..p).map(|j| scale_column(x, n, p, j, true, None, n as f64).values).collect();
    let mut result = vec![0.0; p * p];
    for j1 in 0..p {
        result[j1 * p + j1] = 1.0;
        for j2 in (j1 + 1)..p {
            let sum: f64 = columns[j1].iter().zip(&columns[j2]).map(|(a, b)| a * b).sum();
            result[j1 * p + j2] = sum / n as f64;
            result[j2 * p + j1] = sum / n as f64;
        }
    }
    result
}

fn qr_decompose_internal(data: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut r = data.to_vec();
    let mut q = vec![0.0; m * m];
    for i in 0..m {
        q[i * m + i] = 1.0;
    }

    let min_mn = m.min(n);
    for k in 0..min_mn {
        let len = m - k;
        let mut x = vec![0.0; len];
        for i in 0..len {
            x[i] = r[(k + i) * n + k];
        }

        let x_norm = norm2(&x);
        if x_norm == 0.0 { continue; }

        let alpha = if x[0] >= 0.0 { -x_norm } else { x_norm };
        let mut v = x.clone();
        v[0] -= alpha;

        let v_norm = norm2(&v);
        for vi in v.iter_mut() { *vi /= v_norm; }

        for j in k..n {
            let dot: f64 = (0..len).map(|i| v[i] * r[(k + i) * n + j]).sum();
            for i in 0..len {
                r[(k + i) * n + j] -= 2.0 * v[i] * dot;
            }
        }

        for i in 0..m {
            let dot: f64 = (0..len).map(|j| q[i * m + (k + j)] * v[j]).sum();
            for j in 0..len {
                q[i * m + (k + j)] -= 2.0 * dot * v[j];
            }
        }
    }

    (q, r)
}

/// x -= 2·v·(vᵀx), v a unit vector.
fn reflect(v: &[f64], x: &mut [f64]) {
    let dot: f64 = v.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    for (value, vi) in x.iter_mut().zip(v) { *value -= 2.0 * vi * dot; }
}

/// Least squares on centered and scaled columns: the Rust version of LinearDesign in design.ts, where
/// the rank decision is explained.
struct Design<'a> {
    weights: Option<&'a [f64]>,
    centered: bool,
    means: Vec<Mean>,
    /// Norm of each centered column before scaling.
    units: Vec<f64>,
    reflectors: Vec<Vec<f64>>,
    /// Upper triangular, by column.
    r: Vec<Vec<f64>>,
    /// Inverse of r, by row.
    inverse: Vec<Vec<f64>>,
}

impl<'a> Design<'a> {
    /// None when the row-major n × p matrix x does not determine the coefficients.
    fn new(x: &[f64], n: usize, p: usize, fit_intercept: bool, weights: Option<&'a [f64]>) -> Option<Self> {
        let used = weights.map_or(n, |w| w.iter().filter(|&&w| w > 0.0).count());
        if used < p + fit_intercept as usize { return None; }
        let total: f64 = weights.map_or(n as f64, |w| w.iter().sum());

        let mut columns = Vec::with_capacity(p);
        let mut means = Vec::with_capacity(p);
        let mut units = Vec::with_capacity(p);
        let mut noise = Vec::with_capacity(p);
        for j in 0..p {
            let column = scale_column(x, n, p, j, fit_intercept, weights, total);
            if column.scale == 0.0 { return None; }
            let root = total.sqrt();
            columns.push((0..n).map(|i| {
                column.values[i] / root * weights.map_or(1.0, |w| w[i].sqrt())
            }).collect::<Vec<f64>>());
            means.push(column.mean);
            units.push(column.scale * root);
            noise.push(column.noise / column.scale);
        }

        let mut reflectors = Vec::with_capacity(p);
        let mut r: Vec<Vec<f64>> = Vec::with_capacity(p);
        for j in 0..p {
            let mut v = columns[j][j..].to_vec();
            let norm = norm2(&v);
            if !(norm > 0.0) { return None; }
            let alpha = if v[0] >= 0.0 { -norm } else { norm };
            v[0] -= alpha;
            let v_norm = norm2(&v);
            for vi in v.iter_mut() { *vi /= v_norm; }
            for column in columns[(j + 1)..].iter_mut() { reflect(&v, &mut column[j..]); }
            let mut entries = columns[j][..j].to_vec();
            entries.push(alpha);
            r.push(entries);
            reflectors.push(v);
        }

        let mut inverse = vec![vec![0.0; p]; p];
        for j in 0..p {
            for i in (0..=j).rev() {
                let mut sum = if i == j { 1.0 } else { 0.0 };
                for c in (i + 1)..=j { sum -= r[c][i] * inverse[c][j]; }
                inverse[i][j] = sum / r[i][i];
            }
        }
        let factorization_error = (10.0 * n as f64 * f64::EPSILON).max(1e-12);
        let dependence: f64 =
            (0..p).map(|j| (factorization_error + noise[j]) * norm2(&inverse[j])).sum();
        if !(dependence < 1.0) { return None; }

        Some(Design { weights, centered: fit_intercept, means, units, reflectors, r, inverse })
    }

    /// Intercept (0 without one), then the coefficients; None when they do not fit in a number.
    fn fit(&self, y: &[f64]) -> Option<Vec<f64>> {
        let p = self.units.len();
        let mean = if self.centered { Mean::of(y, self.weights) } else { Mean::default() };
        let mut rhs: Vec<f64> = y.iter().enumerate()
            .map(|(i, v)| mean.deviation(*v) * self.weights.map_or(1.0, |w| w[i].sqrt()))
            .collect();
        for (j, v) in self.reflectors.iter().enumerate() { reflect(v, &mut rhs[j..]); }

        let mut scaled = vec![0.0; p];
        for i in (0..p).rev() {
            let mut sum = rhs[i];
            for j in (i + 1)..p { sum -= self.r[j][i] * scaled[j]; }
            scaled[i] = sum / self.r[i][i];
        }
        let mut result = vec![mean.center + mean.offset; 1];
        result.extend(scaled.iter().zip(&self.units).map(|(b, unit)| b / unit));
        for (j, m) in self.means.iter().enumerate() { result[0] -= result[j + 1] * m.center; }
        for (j, m) in self.means.iter().enumerate() { result[0] -= result[j + 1] * m.offset; }
        if result.iter().all(|b| b.is_finite()) { Some(result) } else { None }
    }
}

fn soft_threshold(rho: f64, lambda: f64) -> f64 {
    if rho < -lambda { rho + lambda }
    else if rho > lambda { rho - lambda }
    else { 0.0 }
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

/// Householder reduction of symmetric matrix to tridiagonal form.
/// Returns (diagonal, subdiagonal) where subdiagonal has length n-1.
fn tridiagonalize(data: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mat = data.to_vec();
    let mut d = vec![0.0; n];
    let sub_len = if n > 1 { n - 1 } else { 0 };
    let mut e = vec![0.0; sub_len];

    if n <= 2 {
        d[0] = mat[0];
        if n == 2 {
            d[1] = mat[3];
            e[0] = mat[1];
        }
        return (d, e);
    }

    for k in 0..(n - 2) {
        // Compute ||x||² where x = column k below row k+1
        let mut sigma = 0.0;
        for i in (k + 1)..n {
            sigma += mat[i * n + k] * mat[i * n + k];
        }

        if sigma == 0.0 {
            e[k] = mat[(k + 1) * n + k];
            continue;
        }

        let f = mat[(k + 1) * n + k];
        let alpha = if f >= 0.0 { -sigma.sqrt() } else { sigma.sqrt() };
        e[k] = alpha;

        // h = ||v||² / 2 = (sigma - f * alpha) for Householder vector v
        let h = sigma - f * alpha;
        mat[(k + 1) * n + k] = f - alpha;

        // Compute p = A * v / h (reusing mat[k+1..n, k] as v)
        let mut p = vec![0.0; n];
        for i in (k + 1)..n {
            let mut sum = 0.0;
            for j in (k + 1)..n {
                sum += mat[i * n + j] * mat[j * n + k];
            }
            p[i] = sum / h;
        }

        // K = v^T p / (2h)
        let mut k_val = 0.0;
        for i in (k + 1)..n {
            k_val += mat[i * n + k] * p[i];
        }
        k_val /= 2.0 * h;

        // q = p - K*v (store in p)
        for i in (k + 1)..n {
            p[i] -= k_val * mat[i * n + k];
        }

        // A -= v*q^T + q*v^T (symmetric update)
        for i in (k + 1)..n {
            for j in (k + 1)..n {
                mat[i * n + j] -= mat[i * n + k] * p[j] + p[i] * mat[j * n + k];
            }
        }
    }

    // Extract diagonal and last subdiagonal element
    for i in 0..n {
        d[i] = mat[i * n + i];
    }
    if n >= 2 {
        e[n - 2] = mat[(n - 1) * n + (n - 2)];
    }

    (d, e)
}

/// QL algorithm with implicit Wilkinson shift for symmetric tridiagonal eigenvalues.
/// Modifies d in-place. O(n) per iteration. Based on Numerical Recipes tqli, whose rotations also
/// write to e[n - 1]: `e` holds the n - 1 subdiagonal elements and one spare.
fn tqli(d: &mut [f64], e: &mut [f64], n: usize) {
    if n <= 1 { return; }

    for l in 0..n {
        let mut niter = 0;
        loop {
            // Find small subdiagonal element
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if dd + e[m].abs() == dd { break; }
                m += 1;
            }
            if m == l { break; }

            niter += 1;
            if niter > 30 { break; }

            // Wilkinson shift from 2×2 block at position (l, l+1)
            let g_init = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r_init = (g_init * g_init + 1.0).sqrt();
            let mut g = d[m] - d[l] + e[l] / (g_init + r_init.copysign(g_init));

            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;

            let mut i = m as isize - 1;
            let mut broke = false;
            while i >= l as isize {
                let ii = i as usize;
                let f = s * e[ii];
                let b = c * e[ii];
                let r = (f * f + g * g).sqrt();
                e[ii + 1] = r;
                if r < 1e-30 {
                    d[ii + 1] -= p;
                    e[m] = 0.0;
                    broke = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[ii + 1] - p;
                let r2 = (d[ii] - g) * s + 2.0 * c * b;
                p = s * r2;
                d[ii + 1] = g + p;
                g = c * r2 - b;
                i -= 1;
            }
            if broke { continue; }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
}

// ===========================================================================
// WASM exports — Linear Algebra
// ===========================================================================

#[wasm_bindgen]
pub fn matrix_multiply(
    a: &[f64], a_rows: usize, a_cols: usize,
    b: &[f64], b_rows: usize, b_cols: usize,
) -> Vec<f64> {
    assert_eq!(a_cols, b_rows, "Incompatible matrix dimensions");
    matrix_multiply_internal(a, a_rows, a_cols, b, b_rows, b_cols)
}

#[wasm_bindgen]
pub fn matrix_transpose(data: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut result = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            result[j * rows + i] = data[i * cols + j];
        }
    }
    result
}

#[wasm_bindgen]
pub fn matrix_add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

#[wasm_bindgen]
pub fn matrix_subtract(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b.iter()).map(|(x, y)| x - y).collect()
}

#[wasm_bindgen]
pub fn matrix_scale(a: &[f64], scalar: f64) -> Vec<f64> {
    a.iter().map(|x| x * scalar).collect()
}

#[wasm_bindgen]
pub fn vector_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[wasm_bindgen]
pub fn frobenius_norm(a: &[f64]) -> f64 {
    norm2(a)
}

#[wasm_bindgen]
pub fn determinant(data: &[f64], n: usize) -> f64 {
    if n == 0 { return 1.0; }
    if n == 1 { return data[0]; }
    if n == 2 { return data[0] * data[3] - data[1] * data[2]; }

    let mut a = data.to_vec();
    let mut det = 1.0;

    for col in 0..n {
        let mut max_val = a[col * n + col].abs();
        let mut max_row = col;
        for row in (col + 1)..n {
            let val = a[row * n + col].abs();
            if val > max_val { max_val = val; max_row = row; }
        }
        if max_val == 0.0 { return 0.0; }

        if max_row != col {
            det = -det;
            for j in 0..n { a.swap(col * n + j, max_row * n + j); }
        }

        det *= a[col * n + col];
        let pivot = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / pivot;
            for j in (col + 1)..n {
                let val = a[col * n + j];
                a[row * n + j] -= factor * val;
            }
        }
    }
    det
}

// ===========================================================================
// WASM exports — Decompositions
// ===========================================================================

/// QR decomposition. Returns Q (m*m) ‖ R (m*n) packed.
#[wasm_bindgen]
pub fn qr_decompose(data: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let (q, r) = qr_decompose_internal(data, rows, cols);
    let mut result = Vec::with_capacity(q.len() + r.len());
    result.extend_from_slice(&q);
    result.extend_from_slice(&r);
    result
}

/// Cholesky decomposition: A = L·L^T. Returns L (n*n flat), empty when A is not positive-definite.
#[wasm_bindgen]
pub fn cholesky(data: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let mut sum = 0.0;
        for k in 0..j { sum += l[j * n + k] * l[j * n + k]; }
        let diag = data[j * n + j] - sum;
        if !(diag > 0.0) { return vec![]; }
        l[j * n + j] = diag.sqrt();

        for i in (j + 1)..n {
            let mut s = 0.0;
            for k in 0..j { s += l[i * n + k] * l[j * n + k]; }
            l[i * n + j] = (data[i * n + j] - s) / l[j * n + j];
        }
    }
    l
}

/// Back substitution: Rx = b (upper triangular).
#[wasm_bindgen]
pub fn solve_triangular(r: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n { sum -= r[i * n + j] * x[j]; }
        x[i] = sum / r[i * n + i];
    }
    x
}

/// Forward substitution: Lx = b (lower triangular).
#[wasm_bindgen]
pub fn forward_substitution(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for j in 0..i { sum -= l[i * n + j] * x[j]; }
        x[i] = sum / l[i * n + i];
    }
    x
}

/// SVD via one-sided Jacobi. Returns U (m*k) ‖ S (k) ‖ V (n*k), k = min(m,n).
#[wasm_bindgen]
pub fn svd(data: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let m = rows;
    let n = cols;
    let k = m.min(n);

    // The rotations use squares of the entries, which overflow or vanish unless the largest one is
    // brought to 1 first.
    let max = data.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let unit = if max > 0.0 { max } else { 1.0 };
    let mut w: Vec<f64> = data.iter().map(|v| v / unit).collect();
    let mut v = vec![0.0; n * n];
    for i in 0..n { v[i * n + i] = 1.0; }

    for _iter in 0..100 {
        let mut converged = true;
        for p in 0..(n - 1) {
            for q in (p + 1)..n {
                let (mut app, mut aqq, mut apq) = (0.0_f64, 0.0_f64, 0.0_f64);
                for i in 0..m {
                    let wp = w[i * n + p];
                    let wq = w[i * n + q];
                    app += wp * wp;
                    aqq += wq * wq;
                    apq += wp * wq;
                }
                if apq.abs() <= 1e-12 * app.sqrt() * aqq.sqrt() { continue; }
                converged = false;

                let tau = (aqq - app) / (2.0 * apq);
                let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for i in 0..m {
                    let wp = w[i * n + p]; let wq = w[i * n + q];
                    w[i * n + p] = c * wp - s * wq;
                    w[i * n + q] = s * wp + c * wq;
                }
                for i in 0..n {
                    let vp = v[i * n + p]; let vq = v[i * n + q];
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if converged { break; }
    }

    // Extract ALL n column norms (not just k) — Jacobi may place
    // non-zero singular values in any column for wide matrices (m < n).
    let mut svals = vec![0.0; n];
    for j in 0..n {
        let mut norm = 0.0;
        for i in 0..m { norm += w[i * n + j] * w[i * n + j]; }
        svals[j] = norm.sqrt();
    }

    // Sort ALL n columns descending by singular value, take top k
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|a, b| svals[*b].total_cmp(&svals[*a]));

    let mut result = Vec::with_capacity(m * k + k + n * k);
    // U (m × k): normalized columns of W for top k indices
    for i in 0..m {
        for ji in 0..k {
            let j = idx[ji];
            let s = svals[j];
            result.push(if s > 0.0 { w[i * n + j] / s } else { 0.0 });
        }
    }
    // S (k): top k singular values
    for ji in 0..k { result.push(svals[idx[ji]] * unit); }
    // V (n × k): corresponding columns of V
    for i in 0..n {
        for ji in 0..k {
            result.push(v[i * n + idx[ji]]);
        }
    }
    result
}

/// Eigenvalues of a symmetric matrix via Householder tridiagonalization + QL iteration.
/// O(n³) tridiag + O(n·iter) QL, much faster than the old O(n³·iter) full QR approach.
/// Sorted descending.
#[wasm_bindgen]
pub fn eigenvalues(data: &[f64], n: usize) -> Vec<f64> {
    if n == 0 { return vec![]; }
    if n == 1 { return vec![data[0]]; }

    // The reduction squares the entries: bring the largest one to 1 first.
    let unit = data.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if unit == 0.0 { return vec![0.0; n]; }
    let scaled: Vec<f64> = data.iter().map(|v| v / unit).collect();
    if n == 2 {
        let (a, b, d) = (scaled[0], scaled[1], scaled[3]);
        let mid = (a + d) / 2.0;
        let radius = ((a - d) / 2.0).hypot(b);
        return vec![(mid + radius) * unit, (mid - radius) * unit];
    }

    let (mut diag, mut subdiag) = tridiagonalize(&scaled, n);
    subdiag.push(0.0);
    tqli(&mut diag, &mut subdiag, n);
    diag.sort_by(|a, b| b.total_cmp(a));
    diag.iter().map(|v| v * unit).collect()
}

// ===========================================================================
// WASM exports — Model algorithms
// ===========================================================================

/// Lasso / Elastic Net coordinate descent.
/// Input: scaled columns of X one after the other (p×n), zero when constant, and centered y (n).
/// Returns the coefficients of the scaled columns.
#[wasm_bindgen]
pub fn coordinate_descent(
    columns: &[f64], y: &[f64],
    alpha: f64, l1_ratio: f64,
    max_iter: usize, tolerance: f64,
    n: usize, p: usize,
) -> Vec<f64> {
    let nf = n as f64;
    let l1 = nf * alpha * l1_ratio;
    let l2 = nf * alpha * (1.0 - l1_ratio);
    let col_norms_sq: Vec<f64> =
        columns.chunks_exact(n).map(|column| column.iter().map(|v| v * v).sum()).collect();

    let mut beta = vec![0.0; p];
    let mut residual = y.to_vec();

    for _iter in 0..max_iter {
        let mut max_change = 0.0_f64;
        for (j, column) in columns.chunks_exact(n).enumerate() {
            if col_norms_sq[j] == 0.0 { continue; }
            let old = beta[j];
            let mut rho = 0.0;
            for i in 0..n {
                rho += column[i] * (residual[i] + old * column[i]);
            }
            beta[j] = soft_threshold(rho, l1) / (col_norms_sq[j] + l2);
            let change = beta[j] - old;
            if change != 0.0 {
                for i in 0..n { residual[i] -= change * column[i]; }
            }
            max_change = max_change.max(change.abs());
        }
        if max_change <= tolerance { break; }
    }

    beta
}

/// Row-wise softmax: (rows × cols) → probabilities.
#[wasm_bindgen]
pub fn softmax_rows(data: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut result = vec![0.0; rows * cols];
    for i in 0..rows {
        let off = i * cols;
        let mut max_val = f64::NEG_INFINITY;
        for j in 0..cols {
            if data[off + j] > max_val { max_val = data[off + j]; }
        }
        let mut sum = 0.0;
        for j in 0..cols {
            result[off + j] = (data[off + j] - max_val).exp();
            sum += result[off + j];
        }
        for j in 0..cols { result[off + j] /= sum; }
    }
    result
}

/// Euclidean distance matrix: test (n_test × dim) vs train (n_train × dim).
/// Returns flat n_test × n_train matrix.
#[wasm_bindgen]
pub fn euclidean_distances(
    train: &[f64], test: &[f64],
    n_train: usize, n_test: usize, dim: usize,
) -> Vec<f64> {
    let mut result = vec![0.0; n_test * n_train];
    let mut difference = vec![0.0; dim];
    for i in 0..n_test {
        for j in 0..n_train {
            for d in 0..dim { difference[d] = test[i * dim + d] - train[j * dim + d]; }
            result[i * n_train + j] = norm2(&difference);
        }
    }
    result
}

/// Manhattan distance matrix.
#[wasm_bindgen]
pub fn manhattan_distances(
    train: &[f64], test: &[f64],
    n_train: usize, n_test: usize, dim: usize,
) -> Vec<f64> {
    let mut result = vec![0.0; n_test * n_train];
    for i in 0..n_test {
        for j in 0..n_train {
            let mut sum = 0.0;
            for d in 0..dim {
                sum += (test[i * dim + d] - train[j * dim + d]).abs();
            }
            result[i * n_train + j] = sum;
        }
    }
    result
}

/// Pearson correlation matrix from flat row-major X (n × p). Returns flat p × p.
#[wasm_bindgen]
pub fn correlation_matrix(x: &[f64], n: usize, p: usize) -> Vec<f64> {
    correlation_internal(x, n, p)
}

/// Bootstrap OLS: run n_bootstrap resamples, each solved by Householder QR (no Q formation).
/// Returns flat (n_bootstrap × n_params). NaN rows = singular sample.
#[wasm_bindgen]
pub fn bootstrap_ols(
    x: &[f64], y: &[f64],
    n: usize, p: usize,
    fit_intercept: bool,
    n_bootstrap: usize,
    seed: u32,
) -> Vec<f64> {
    let k = if fit_intercept { p + 1 } else { p };
    let mut result = vec![f64::NAN; n_bootstrap * k];

    let mut rng_state = seed as u64;
    let lcg_next = |state: &mut u64| -> usize {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 33) as usize) % n
    };

    let mut x_sample = vec![0.0; n * p];
    let mut y_sample = vec![0.0; n];

    for b in 0..n_bootstrap {
        for i in 0..n {
            let idx = lcg_next(&mut rng_state);
            x_sample[i * p..(i + 1) * p].copy_from_slice(&x[idx * p..(idx + 1) * p]);
            y_sample[i] = y[idx];
        }

        let fit = Design::new(&x_sample, n, p, fit_intercept, None).and_then(|d| d.fit(&y_sample));
        if let Some(beta) = fit {
            result[b * k..(b + 1) * k].copy_from_slice(&beta[(p + 1 - k)..]);
        }
    }

    result
}

/// VIF of each column of X (n × p), all infinite when the columns are collinear. A constant column is
/// part of the intercept: it is left out, and is 1.
#[wasm_bindgen]
pub fn vif(x: &[f64], n: usize, p: usize) -> Vec<f64> {
    if p < 2 { return vec![1.0]; }
    let varying: Vec<usize> =
        (0..p).filter(|&j| scale_column(x, n, p, j, true, None, n as f64).scale > 0.0).collect();
    let kept: Vec<f64> =
        (0..n).flat_map(|i| varying.iter().map(move |&j| x[i * p + j])).collect();
    let Some(design) = Design::new(&kept, n, varying.len(), true, None) else {
        return vec![f64::INFINITY; p];
    };

    let mut result = vec![1.0; p];
    for (row, &feature) in design.inverse.iter().zip(&varying) {
        result[feature] = norm2(row).powi(2);
    }
    result
}

/// Full IRLS (Newton-Raphson) for binary logistic regression.
/// x: features scaled to unit spread (n × p, row-major, no intercept column), known to determine
/// the coefficients. y: binary labels (0/1), length n.
/// Returns the log-odds at x = 0, then the p coefficients.
#[wasm_bindgen]
pub fn irls_logistic(
    x: &[f64], y: &[f64],
    n: usize, p: usize,
    fit_intercept: bool,
    max_iter: usize, tolerance: f64,
) -> Vec<f64> {
    let mut beta = vec![0.0; p + 1];
    let mut weights = vec![0.0; n];
    let mut z = vec![0.0; n];

    for _iter in 0..max_iter {
        for i in 0..n {
            let mut eta = beta[0];
            for j in 0..p { eta += x[i * p + j] * beta[j + 1]; }
            let pi = sigmoid(eta).max(1e-15).min(1.0 - 1e-15);
            let wi = pi * (1.0 - pi);
            weights[i] = wi.max(1e-10);
            z[i] = eta + (y[i] - pi) / wi;
        }

        // The features themselves are not collinear: when this fails it is the classes that are
        // separated. The weights vanish and the last estimate stands.
        let fit = Design::new(x, n, p, fit_intercept, Some(&weights)).and_then(|d| d.fit(&z));
        let Some(next) = fit else { break };

        let max_change =
            next.iter().zip(&beta).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        beta = next;

        if max_change < tolerance { break; }
    }

    beta
}
