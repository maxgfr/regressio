/* tslint:disable */
/* eslint-disable */

/**
 * Bootstrap OLS: run n_bootstrap resamples, each solved by Householder QR (no Q formation).
 * Returns flat (n_bootstrap × n_params). NaN rows = singular sample.
 */
export function bootstrap_ols(x: Float64Array, y: Float64Array, n: number, p: number, fit_intercept: boolean, n_bootstrap: number, seed: number): Float64Array;

/**
 * Cholesky decomposition: A = L·L^T. Returns L (n*n flat), empty when A is not positive-definite.
 */
export function cholesky(data: Float64Array, n: number): Float64Array;

/**
 * Lasso / Elastic Net coordinate descent.
 * Input: scaled columns of X one after the other (p×n), zero when constant, and centered y (n).
 * Returns the coefficients of the scaled columns.
 */
export function coordinate_descent(columns: Float64Array, y: Float64Array, alpha: number, l1_ratio: number, max_iter: number, tolerance: number, n: number, p: number): Float64Array;

/**
 * Pearson correlation matrix from flat row-major X (n × p). Returns flat p × p.
 */
export function correlation_matrix(x: Float64Array, n: number, p: number): Float64Array;

export function determinant(data: Float64Array, n: number): number;

/**
 * Eigenvalues of a symmetric matrix via Householder tridiagonalization + QL iteration.
 * O(n³) tridiag + O(n·iter) QL, much faster than the old O(n³·iter) full QR approach.
 * Sorted descending.
 */
export function eigenvalues(data: Float64Array, n: number): Float64Array;

/**
 * Euclidean distance matrix: test (n_test × dim) vs train (n_train × dim).
 * Returns flat n_test × n_train matrix.
 */
export function euclidean_distances(train: Float64Array, test: Float64Array, n_train: number, n_test: number, dim: number): Float64Array;

/**
 * Forward substitution: Lx = b (lower triangular).
 */
export function forward_substitution(l: Float64Array, b: Float64Array, n: number): Float64Array;

export function frobenius_norm(a: Float64Array): number;

/**
 * Full IRLS (Newton-Raphson) for binary logistic regression.
 * x: features scaled to unit spread (n × p, row-major, no intercept column), known to determine
 * the coefficients. y: binary labels (0/1), length n.
 * Returns the log-odds at x = 0, then the p coefficients.
 */
export function irls_logistic(x: Float64Array, y: Float64Array, n: number, p: number, fit_intercept: boolean, max_iter: number, tolerance: number): Float64Array;

/**
 * Manhattan distance matrix.
 */
export function manhattan_distances(train: Float64Array, test: Float64Array, n_train: number, n_test: number, dim: number): Float64Array;

export function matrix_add(a: Float64Array, b: Float64Array): Float64Array;

export function matrix_multiply(a: Float64Array, a_rows: number, a_cols: number, b: Float64Array, b_rows: number, b_cols: number): Float64Array;

export function matrix_scale(a: Float64Array, scalar: number): Float64Array;

export function matrix_subtract(a: Float64Array, b: Float64Array): Float64Array;

export function matrix_transpose(data: Float64Array, rows: number, cols: number): Float64Array;

/**
 * QR decomposition. Returns Q (m*m) ‖ R (m*n) packed.
 */
export function qr_decompose(data: Float64Array, rows: number, cols: number): Float64Array;

/**
 * Row-wise softmax: (rows × cols) → probabilities.
 */
export function softmax_rows(data: Float64Array, rows: number, cols: number): Float64Array;

/**
 * Back substitution: Rx = b (upper triangular).
 */
export function solve_triangular(r: Float64Array, b: Float64Array, n: number): Float64Array;

/**
 * SVD via one-sided Jacobi. Returns U (m*k) ‖ S (k) ‖ V (n*k), k = min(m,n).
 */
export function svd(data: Float64Array, rows: number, cols: number): Float64Array;

export function vector_dot(a: Float64Array, b: Float64Array): number;

/**
 * VIF of each column of X (n × p), all infinite when the columns are collinear. A constant column is
 * part of the intercept: it is left out, and is 1.
 */
export function vif(x: Float64Array, n: number, p: number): Float64Array;
