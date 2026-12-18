<p align="center">
  <img src="assets/heixiong-logo.png" alt="heixiong (台灣黑熊) logo" width="160" />
</p>

<h1 align="center">heixiong（台灣黑熊）</h1>

<p align="center">
  <strong>Zero-Unnest Bivariate Array Statistics, OLS Regression, Vector Metrics, Two-Sample Hypothesis Tests &amp; Outlier Detection for PostgreSQL 19</strong><br/>
  Written in Rust with <code>pgrx 0.19.5</code> · PostgreSQL License · 19 Function Families (38 SQL Functions)
</p>

<p align="center">
  <img src="assets/heixiong-hero.png" alt="heixiong hero banner" width="100%" />
</p>

## Why `heixiong`?

PostgreSQL arrays (`float8[]`, `numeric[]`) are a compact, natural way to store paired sensor windows, A/B test buckets, feature profiles, or per-campaign series. Yet calculating Pearson/Spearman/Kendall correlation, linear regression (OLS), cosine/L2 vector similarity, Welch's t-test, Mann-Whitney U, or robust outlier detection in pure SQL forces expensive `LATERAL unnest()` tuple explosions—and PostgreSQL has no native exact two-sided p-value or $O(n \log n)$ Kendall $\tau_b$ functions.

**heixiong（台灣黑熊）** eliminates `unnest()` overhead by reading PostgreSQL array payloads directly in memory—including a zero-allocation `NumericShort`/`NumericLong` base-10000 fast path for `numeric[]`—and delivers **2.00× to 12.37×** single-core speedups over `LATERAL unnest()` on PostgreSQL 19.0 while passing **751 / 751** differential oracle checks against Python (`NumPy`/`SciPy`) and Base R (`0` failures).

## Function Reference (19 Families · 38 Functions)

Every function is `IMMUTABLE PARALLEL SAFE` and ships with both `double precision[]` (`float8[]`) and `numeric[]` overloads.

### 1. Correlation & Covariance
| Function | Signature | Notes |
|---|---|---|
| `heixiong_covar_samp(x, y)` | `(arr[], arr[]) -> float8` | Sample covariance ($n - 1$ denominator), pairwise finite filtering |
| `heixiong_covar_pop(x, y)` | `(arr[], arr[]) -> float8` | Population covariance ($n$ denominator) |
| `heixiong_corr(x, y)` | `(arr[], arr[]) -> float8` | Pearson product-moment correlation $r$ |
| `heixiong_spearman(x, y)` | `(arr[], arr[]) -> float8` | Spearman rank correlation $\rho$ with exact average-rank ties |
| `heixiong_kendall(x, y)` | `(arr[], arr[]) -> float8` | $O(n \log n)$ merge-sort Kendall $\tau_b$ with exact tie correction |

### 2. Ordinary Least Squares (OLS) Regression
Argument order `(y, x)` follows PostgreSQL's built-in `regr_*(Y, X)` convention.

| Function | Signature | Returns |
|---|---|---|
| `heixiong_ols(y, x)` | `(arr[], arr[]) -> TABLE(...)` | `n, slope, intercept, r, r2, std_err_slope, residual_stddev` |
| `heixiong_ols_slope(y, x)` | `(arr[], arr[]) -> float8` | Fitted slope $\hat{\beta}_1$ |
| `heixiong_ols_intercept(y, x)` | `(arr[], arr[]) -> float8` | Fitted intercept $\hat{\beta}_0$ |
| `heixiong_ols_r2(y, x)` | `(arr[], arr[]) -> float8` | Coefficient of determination $R^2$ |
| `heixiong_ols_predict(y, x, x_new)` | `(arr[], arr[], float8) -> float8` | $\hat{\beta}_0 + \hat{\beta}_1 \cdot x_{\text{new}}$ |

### 3. Vector Similarity & Distance
| Function | Signature | Notes |
|---|---|---|
| `heixiong_dot(x, y)` | `(arr[], arr[]) -> float8` | Dot product $\sum x_i y_i$ |
| `heixiong_l2_distance(x, y)` | `(arr[], arr[]) -> float8` | Euclidean distance $\|x - y\|_2$ |
| `heixiong_l1_distance(x, y)` | `(arr[], arr[]) -> float8` | Manhattan distance $\|x - y\|_1$ |
| `heixiong_cosine_sim(x, y)` | `(arr[], arr[]) -> float8` | Cosine similarity $\frac{x \cdot y}{\|x\|_2 \|y\|_2}$ |

### 4. Two-Sample Hypothesis Tests
| Function | Signature | Returns |
|---|---|---|
| `heixiong_welch_t(a, b)` | `(arr[], arr[]) -> TABLE(...)` | `n1, n2, mean1, mean2, diff, t_stat, df, p_value` (exact two-sided via regularized incomplete beta) |
| `heixiong_mann_whitney(a, b)` | `(arr[], arr[]) -> TABLE(...)` | `n1, n2, u_stat, z_stat, p_value` (asymptotic normal with tie correction, matching SciPy/R) |

### 5. Standardization & Outlier Detection
| Function | Signature | Returns |
|---|---|---|
| `heixiong_zscore(arr)` | `(arr[]) -> float8[]` | NULL-preserving Z-score standardized array |
| `heixiong_outliers_iqr(arr, k DEFAULT 1.5)` | `(arr[], float8) -> TABLE(...)` | 1-based `(idx, val, bound)` (`'low'` / `'high'`) |
| `heixiong_outliers_mad(arr, threshold DEFAULT 3.5)` | `(arr[], float8) -> TABLE(...)` | 1-based `(idx, val, mod_zscore)` via Iglewicz & Hoaglin $0.6745 \cdot (x - \text{med}) / \text{MAD}$ |

## Quick Example

```sql
CREATE EXTENSION heixiong;

WITH study(student, hours, scores) AS (
    VALUES
        ('小明', ARRAY[1, 2, 3, 4]::float8[], ARRAY[60, 70, 80, 90]::float8[]),
        ('小華', ARRAY[1, 2, 3, 4]::float8[], ARRAY[62, 68, 79, 91]::float8[]),
        ('小美', ARRAY[1, 2, 3, 4]::float8[], ARRAY[90, 80, 70, 60]::float8[])
)
SELECT
    student,
    round(heixiong_corr(hours, scores)::numeric, 4)             AS pearson_r,
    round(heixiong_ols_slope(scores, hours)::numeric, 4)        AS slope,
    round(heixiong_ols_predict(scores, hours, 5.0)::numeric, 2) AS pred_5h
FROM study;
```

See [`examples/mini_demo.sql`](examples/mini_demo.sql) and [`BENCHMARK.md`](BENCHMARK.md) for full examples and single-core PostgreSQL 19.0 benchmark results.

## Build & Install (PostgreSQL 19)

```bash
cargo install cargo-pgrx --version 0.19.5 --locked
cargo pgrx package --pg-config /usr/pgsql-19/bin/pg_config
# Copy packaged .so, .control, and .sql files into your PostgreSQL 19 lib/ and share/extension/ directories
```

## Changes in 0.1.1 / Known Issues

- **Fixed:** `heixiong_kendall` treated `-0.0` and `+0.0` as different values when sorting pairs, so inputs
  containing both could return a wrong tau-b (for example `-1` instead of `-0.9128709291752769`).
  0.1.1 sorts with IEEE-754 ordering, where `-0.0 = +0.0`. See [CHANGELOG.md](CHANGELOG.md).
- Upgrade from 0.1.0: `ALTER EXTENSION heixiong UPDATE TO '0.1.1';`

## Taiwan Wildlife PostgreSQL 19 Extension Family
- **[yunbao（雲豹）](https://github.com/bunko666-cloud/yunbao)** — Time-series, state duration, ASOF join & 64-bit monotonic counter analysis
- **[shihu（石虎）](https://github.com/bunko666-cloud/shihu)** — Zero-unnest univariate array statistics, percentiles, histograms & modes
- **[heixiong（台灣黑熊）](https://github.com/bunko666-cloud/heixiong)** — Zero-unnest bivariate correlation, OLS regression, vector metrics, A/B tests & outlier detection

## Contributors & License

See [`CONTRIBUTORS.md`](CONTRIBUTORS.md). Licensed under the [PostgreSQL License](LICENSE).
