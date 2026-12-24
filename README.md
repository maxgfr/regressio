# regressio

Zero-dependency TypeScript regression, classification & statistics library with full statistical outputs, diagnostics, and preprocessing. Ships with an optional Rust/WASM engine for the iterative and resampling methods.

[![Demo: 36 noisy points fitted with three lines, their equations and quality checks, then the code that ran, ready to copy](docs/demo.webp)](https://regressio.maxgfr.fr/)

[Open the live browser proof suite](https://regressio.maxgfr.fr/) to run all 37 public exports against synthetic datasets, inspect fitted traces and diagnostics, and confirm the WebAssembly engine is active.

## Install

```bash
bun add regressio
# or
npm install regressio
# or
pnpm add regressio
```

## Quick Start

```typescript
import { LinearRegression } from 'regressio';

const model = new LinearRegression();
model.fit([1, 2, 3, 4, 5], [2.1, 3.9, 6.2, 7.8, 10.1]);

console.log(model.coefficients);  // [1.99]
console.log(model.intercept);     // 0.05
console.log(model.predict([6]));  // [11.99]
console.log(model.summary());     // R-style formatted summary table
```

## Models

### Regression

| Model | Class | What it does |
|-------|-------|--------------|
| **OLS** | `LinearRegression` | Fits a linear relationship between features and target using Ordinary Least Squares solved via QR decomposition. The foundational regression method. |
| **Polynomial** | `PolynomialRegression` | Fits non-linear curves by expanding a single feature into polynomial terms (x, x², x³, ...) then applying OLS. The terms are computed around the mean of x, so years or timestamps can be used as they are; the coefficients are those of x. |
| **Ridge (L2)** | `RidgeRegression` | Adds an L2 penalty (sum of squared coefficients) to OLS to handle multicollinearity and prevent overfitting. Shrinks coefficients toward zero but never exactly to zero. |
| **Lasso (L1)** | `LassoRegression` | Adds an L1 penalty (sum of absolute coefficients) via coordinate descent. Forces some coefficients to exactly zero, performing automatic feature selection. |
| **Elastic Net** | `ElasticNet` | Combines L1 and L2 penalties. Balances Lasso's feature selection with Ridge's stability for correlated features. |
| **WLS** | `WeightedRegression` | Weighted Least Squares. Assigns different importance to each observation. Useful when some data points are more reliable than others. |
| **Robust** | `RobustRegression` | Resistant to outliers. Uses Iteratively Reweighted Least Squares (IRLS) with Huber or Tukey bisquare M-estimators to downweight extreme values. |

### Classification

| Model | Class | What it does |
|-------|-------|--------------|
| **Logistic** | `LogisticRegression` | Binary classification (0/1). Models the probability of class membership using a sigmoid function, fitted via Newton-Raphson/IRLS. |
| **Multiclass Logistic** | `MulticlassLogisticRegression` | Extends logistic regression to K classes using softmax. Fitted via gradient descent on the cross-entropy loss, on features scaled internally to unit spread. |
| **K-Nearest Neighbors** | `KNearestNeighbors` | Non-parametric method. Predicts by majority vote (classification) or mean (regression) of the k closest training points. Supports Euclidean and Manhattan distances. |

### Neural Network

| Model | Class | What it does |
|-------|-------|--------------|
| **Feedforward NN** | `NeuralNetwork` | Multi-layer perceptron with backpropagation. Configurable hidden layers, activations (relu, sigmoid, tanh, softmax), and learning rate. Supports both regression and classification tasks. |

### Usage

```typescript
import {
  LinearRegression,
  PolynomialRegression,
  RidgeRegression,
  LassoRegression,
  ElasticNet,
  WeightedRegression,
  RobustRegression,
  LogisticRegression,
  MulticlassLogisticRegression,
  KNearestNeighbors,
  NeuralNetwork,
} from 'regressio';

// --- Regression ---

// OLS: multiple regression
const ols = new LinearRegression();
ols.fit([[1, 2], [2, 1], [3, 4], [4, 3]], [9, 8, 19, 18]); // y = 1 + 2·x1 + 3·x2

// Polynomial: fit a cubic curve
const poly = new PolynomialRegression({ degree: 3 });
poly.fit([1, 2, 3, 4, 5], [1, 8, 27, 64, 125]);

// Ridge: regularized regression for correlated features
const ridge = new RidgeRegression({ alpha: 0.5 });
ridge.fit(X, y);

// Lasso: automatic feature selection
const lasso = new LassoRegression({ alpha: 0.1 });
lasso.fit(X, y);
// Some coefficients will be exactly 0

// Elastic Net: mix of L1 and L2
const enet = new ElasticNet({ alpha: 0.1, l1Ratio: 0.5 });
enet.fit(X, y);

// Weighted Least Squares: different reliability per observation
const wls = new WeightedRegression();
wls.fit(X, y, weights);

// Robust: resistant to outliers
const robust = new RobustRegression({ method: 'huber' });
robust.fit(X, y);

// --- Classification ---

// Binary logistic regression
const logit = new LogisticRegression();
logit.fit(X, y); // y must be 0/1
logit.predictProbability(Xnew); // [0.12, 0.87, ...]

// Multiclass logistic regression (softmax)
const multi = new MulticlassLogisticRegression({ learningRate: 0.05 });
multi.fit(X, y); // y = 0, 1, 2, ...
multi.predictProbability(Xnew); // [[0.7, 0.2, 0.1], ...]

// K-Nearest Neighbors (classification or regression)
const knn = new KNearestNeighbors({ k: 5, mode: 'classification' });
knn.fit(X, y);
knn.predict(Xnew);

// --- Neural Network ---

// Regression with a neural network
const nn = new NeuralNetwork({
  layers: [
    { units: 16, activation: 'relu' },
    { units: 8, activation: 'relu' },
  ],
  learningRate: 0.01,
  epochs: 200,
  task: 'regression',
});
nn.fit(X, y);
nn.predict(Xnew);

// Classification with a neural network
const clf = new NeuralNetwork({
  layers: [{ units: 10, activation: 'sigmoid' }],
  learningRate: 0.1,
  epochs: 100,
  task: 'classification',
});
clf.fit(X, y); // y = 0, 1, 2, ...
clf.predict(Xnew);
```

## Statistical Outputs

Every linear model (OLS, Ridge, Lasso, Elastic Net, WLS, Robust, Polynomial) provides `statistics()` and `summary()`:

```typescript
const stats = model.statistics();
// {
//   rSquared,              -- proportion of variance explained (0 to 1)
//   adjustedRSquared,      -- R² penalized for number of predictors
//   standardErrors,        -- uncertainty of each coefficient estimate
//   tStatistics,           -- coefficient / standard error for each predictor
//   pValues,               -- probability of observing the t-stat under H0 (no effect)
//   confidenceIntervals,   -- 95% confidence range for each coefficient
//   fStatistic,            -- overall model significance test
//   fPValue,               -- p-value for the F-test
//   residualStandardError, -- estimated standard deviation of residuals
//   aic,                   -- Akaike Information Criterion (lower = better fit/complexity trade-off)
//   bic,                   -- Bayesian Information Criterion (stronger complexity penalty than AIC)
//   degreesOfFreedom,      -- n - k (observations minus parameters)
//   nObservations,         -- number of data points
// }

console.log(model.summary());
// Coefficients:
//                 Estimate    Std. Error  t value   Pr(>|t|)
// (Intercept)     0.0500      0.1981      0.25      0.8170
// x1              1.9900      0.0597      33.32     0.0001 ***
// ---
// Signif. codes: 0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
```

Binary logistic regression provides classification metrics:

```typescript
const stats = logit.statistics();
// { accuracy, precision, recall, f1Score, confusionMatrix,
//   pseudoRSquared, logLikelihood, aic, bic }
```

Multiclass logistic regression provides per-class metrics:

```typescript
const stats = multi.statistics();
// { accuracy, precision (per class), recall (per class),
//   nClasses, logLikelihood }
```

### Accuracy and degenerate input

The test suite checks the results against published values, not against the library's own output: the [NIST StRD](https://www.itl.nist.gov/div898/strd/) linear regression datasets (Norris, Pontius, NoInt1, NoInt2, Longley, Wampler1 to 5, and Filip) and closed forms. The Rust and TypeScript engines run the same cases.

- Fewer observations than parameters, or constant and collinear features: `LinearRegression`, `WeightedRegression`, `RobustRegression`, `PolynomialRegression` and `LogisticRegression` throw instead of returning arbitrary coefficients. The penalized models still fit; a statistic that does not exist is `NaN`.
- Features are centered (the intercept absorbs the shift) and scaled before every fit, interval and diagnostic: their origin, their units and their order do not change the result. There is no need to center timestamps by hand. Without an intercept nothing can absorb a shift: only the scale and the order are free.
- Features are refused as collinear when columns that differ from them by rounding error could be exactly dependent: a share `max(1e-12, 10·n·ε)` of the spread of each column, plus `2·ε` of its magnitude for the digits that the data themselves have lost (n rows, ε = 2.2e-16). `vif` uses the same rule and returns `Infinity`. The hardest NIST design (Filip) stays 300 times below the limit.
- A fit that throws leaves the model as it was: the previous fit is still there.
- The tolerance of `LogisticRegression` applies to the coefficients of the scaled features, the one of `RobustRegression` to the change of the predictions, as a share of the residual scale.
- `LassoRegression` and `ElasticNet` stop once no coefficient of the scaled features moves by more than `tolerance` (1e-4), so the order of the features shows below that precision, and further when they are strongly correlated. A smaller `tolerance` with more `maxIterations` removes the difference.
- `durbinWatson`, `shapiroWilk`, `breuschPagan`, `vif`, `correlationMatrix`, `conditionNumber`, `leverage` and `standardize` throw on `NaN` and infinite values: use `dropMissing`, `imputeMean` or `imputeMedian` first.
- `alpha`: `LassoRegression` and `ElasticNet` standardize the features before they apply the penalty (coefficients are returned on the original scale), `RidgeRegression` penalizes the features as given: standardize them first when their scales differ.
- `aic` and `bic` of the linear models are `n·ln(RSS/n) + 2k` and `n·ln(RSS/n) + k·ln(n)`, without the constant `n·(ln(2π) + 1)`: compare them with each other, not with the values of R's `AIC()` or of statsmodels.
- Constant target: R² is 0 and the F-test p-value is 1.
- `fitIntercept: false`: R² and F use uncentered sums of squares, like R and NIST.
- `WeightedRegression`: weights must be finite and non-negative; the statistics use the weighted residuals.

## Diagnostics

Functions to validate model assumptions and detect problems.

| Function | What it does |
|----------|--------------|
| `residualDiagnostics(X, y, yHat)` | Returns raw residuals, studentized residuals, Cook's distance, and leverage for each observation. |
| `studentizedResiduals(X, y, yHat)` | Residuals scaled by their estimated standard deviation. Values > 2-3 suggest outliers. |
| `cooksDistance(X, y, yHat)` | Measures how much each observation influences the fitted model. Values > 4/n flag influential points. |
| `leverage(X)` | Hat matrix diagonal. Measures how far each observation's features are from the center. High leverage = unusual feature values. |
| `durbinWatson(residuals)` | Tests for autocorrelation in residuals. Returns statistic in [0,4]: ~2 = no autocorrelation, <2 = positive, >2 = negative. Critical for time series. |
| `breuschPagan(X, residuals)` | Tests for heteroscedasticity (non-constant variance). Low p-value = variance depends on X, meaning standard errors are unreliable. |
| `shapiroWilk(data)` | Tests whether data follows a normal distribution. Low p-value = non-normal. Important because p-values and CIs assume normal residuals. |
| `vif(X)` | Variance Inflation Factor for each feature. VIF > 10 signals multicollinearity (features are too correlated). |
| `correlationMatrix(X)` | Pairwise Pearson correlation matrix. Pairs with |r| > 0.9 suggest redundant features. |
| `conditionNumber(X)` | Ratio of largest to smallest singular value of X. Values > 30 signal numerical instability from multicollinearity. |

```typescript
import {
  residualDiagnostics, leverage, cooksDistance, studentizedResiduals,
  durbinWatson, breuschPagan, shapiroWilk,
  vif, correlationMatrix, conditionNumber,
} from 'regressio';

const diag = residualDiagnostics(X, y, yHat);
const dw = durbinWatson(model.residuals());
const bp = breuschPagan(X, model.residuals());
const sw = shapiroWilk(model.residuals());
const vifs = vif(X);
const corr = correlationMatrix(X);
const kappa = conditionNumber(X);
```

## Preprocessing

Functions to prepare data before fitting models.

| Function | What it does |
|----------|--------------|
| `standardize(X)` | Z-score normalization: transforms each feature to mean=0, std=1. Essential for Lasso/Ridge/Elastic Net and neural networks. |
| `unstandardize(X, params)` | Reverses standardization back to the original scale. |
| `normalize(X)` | Min-max scaling: transforms each feature to [0, 1] range. |
| `unnormalize(X, params)` | Reverses normalization back to the original scale. |
| `oneHotEncode(column, categories?, dropFirst?)` | Converts categorical values to binary columns. Use `dropFirst=true` to avoid the multicollinearity trap. |
| `polynomialFeatures(X, degree)` | Generates polynomial terms (x, x², x³, ...) for each feature. Use with `LinearRegression` for polynomial fitting with multiple features. |
| `interactionFeatures(X, pairs?)` | Generates interaction terms (xi * xj) for all or specified feature pairs. |
| `dropMissing(X, y?)` | Removes rows containing NaN or null values. |
| `imputeMean(X)` | Replaces NaN values with the column mean. |
| `imputeMedian(X)` | Replaces NaN values with the column median. More robust to outliers than mean imputation. |

```typescript
import {
  standardize, unstandardize, normalize, unnormalize,
  oneHotEncode, polynomialFeatures, interactionFeatures,
  dropMissing, imputeMean, imputeMedian,
} from 'regressio';

const { transformed, means, stds } = standardize(X);
const original = unstandardize(transformed, { means, stds });
const { transformed: normed, mins, maxs } = normalize(X);
const dummies = oneHotEncode(['cat', 'dog', 'cat'], undefined, true);
const polyX = polynomialFeatures(X, 3);
const interX = interactionFeatures(X);
const clean = dropMissing(X, y);
const imputed = imputeMean(X);
```

## Prediction Intervals

Functions to quantify prediction uncertainty.

| Function | What it does |
|----------|--------------|
| `confidenceInterval(X, y, yHat, newX, newYHat)` | Confidence interval on the **mean** prediction. Answers: "where is the true regression line?" Narrower near the center of the training data. |
| `predictionInterval(X, y, yHat, newX, newYHat)` | Prediction interval for a **new individual** observation. Always wider than the confidence interval because it includes observation noise. |
| `bootstrapCoefficients(X, y, nBootstrap?)` | Non-parametric bootstrap: resamples data with replacement, refits the model many times, and returns empirical confidence intervals on coefficients. No distributional assumptions. |

```typescript
import { confidenceInterval, predictionInterval, bootstrapCoefficients } from 'regressio';

const ci = confidenceInterval(X, y, yHat, newX, newYHat);
// [{ predicted, lower, upper }, ...]

const pi = predictionInterval(X, y, yHat, newX, newYHat);
// Always wider than ci

const boot = bootstrapCoefficients(X, y, 1000);
// { coefficients, confidenceIntervals, standardErrors }
```

## Advanced: Matrix Class

Low-level matrix operations for advanced users. Backed by `Float64Array` in row-major order.

```typescript
import { Matrix } from 'regressio';

const A = Matrix.fromArray([[1, 2], [3, 4]]);
const B = Matrix.identity(2);
const C = A.multiply(B);
console.log(C.determinant());  // -2
console.log(C.trace());        // 5
console.log(C.transpose().toArray());
```

## WASM Acceleration

regressio ships with a pre-compiled Rust/WASM engine that activates automatically — no configuration needed. It takes over the operations that iterate over the data many times; the others run in TypeScript, whether the engine is active or not.

- **In Rust once the engine is active:** `LassoRegression` and `ElasticNet` (coordinate descent), `LogisticRegression` (IRLS), `MulticlassLogisticRegression` (matrix products and softmax), `KNearestNeighbors` (distances), `bootstrapCoefficients` (all resamples in one call), `vif`, `correlationMatrix`, `conditionNumber` (SVD), and the `Matrix` operations multiply, transpose, add, subtract, scale, dot, norm and determinant.
- **In TypeScript:** `LinearRegression`, `PolynomialRegression`, `RidgeRegression`, `WeightedRegression`, `RobustRegression` and `NeuralNetwork`, the statistics of every model, the residual diagnostics and tests, the intervals and the preprocessing.

If WASM is unavailable (e.g. unsupported runtime), all operations fall back silently to pure TypeScript. The binary loads in the background: calls made before it is ready run in TypeScript, with the same results.

```typescript
import { isWasmActive, LassoRegression, wasmReady } from 'regressio';

console.log(isWasmActive()); // false right after the import, true once WASM has loaded

// Optional: wait for the engine. True once it is active, false if it could not load; never rejects
const active = await wasmReady();

// Nothing to change in the code: the same call runs in Rust once the engine is active
const model = new LassoRegression({ alpha: 0.1 });
model.fit(X, y); // coordinate descent runs in Rust
```

### Rebuilding WASM

The pre-built WASM binary is included in the package. To rebuild from Rust source (requires [Rust](https://rustup.rs/) with `wasm32-unknown-unknown` target):

```bash
bun run build:wasm
```

## Browser proof suite

The site in [`site/`](site/) is a Vite application that runs regressio in a Web Worker. Its scenario registry covers every runtime export and every declared public class method. The generated charts and values come from the library itself; no result is hard-coded.

```bash
bun run dev:site       # local development
bun run build:site     # production output in site-dist/
bun run test:site      # export and public-method coverage
bun run test:e2e       # Chromium + mobile WebKit, WASM + fallback
```

GitHub Pages is deployed from `.github/workflows/pages.yml` after the unit, browser, and accessibility checks pass.

## License

MIT
