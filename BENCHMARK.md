# heixiong (台灣黑熊) v0.1.0 Benchmark Report

- **Environment**: Rocky Linux 10.3 (`x86_64`), PostgreSQL 19.0, `heixiong 0.1.0` (`pgrx 0.19.5`, Rust `1.100.1`, release build)
- **Dataset**: 50,000 rows × 20 elements (`1,000,000` paired values, `50,000 / 50,000` 100% unique random arrays)
- **Execution Mode**: Single-core (`SET max_parallel_workers_per_gather = 0`), warm cache, 5-run median

| Case | `heixiong` (ms) | `LATERAL unnest()` (ms) | Speedup |
|---|---:|---:|---:|
| `float8[]` / Q1 Pearson + OLS (`corr`, `slope`, `intercept`, `r2`) | 69.76 | 168.65 | **2.42×** |
| `float8[]` / Q2 OLS 7-metric Summary (`heixiong_ols`) | 71.40 | 142.72 | **2.00×** |
| `float8[]` / Q3 Vector Dot + L2 + Cosine | 49.72 | 178.18 | **3.58×** |
| `float8[]` / Q4 Spearman + Kendall $\tau_b$ *(SQL baseline computes Spearman only)* | 113.21 | 1399.88 | **12.37×** |
| `float8[]` / Q5 Welch's t-test *(heixiong includes exact 2-sided p-value; SQL baseline computes t-stat only)* | 86.21 | 189.97 | **2.20×** |
| `numeric[]` / Q1 Pearson + OLS (`corr`, `slope`, `intercept`, `r2`) | 98.36 | 454.67 | **4.62×** |
| `numeric[]` / Q2 Vector Dot + L2 + Cosine | 72.81 | 895.66 | **12.30×** |
| `numeric[]` / Q3 Welch's t-test *(heixiong includes exact 2-sided p-value; SQL baseline computes t-stat only)* | 94.94 | 335.98 | **3.54×** |

## Dual-Engine Oracle Verification

Every function family and overload (`float8[]` and `numeric[]`) was differentially verified against both **Python (`numpy 2.5.5` + `scipy 1.18.1`)** and **Base R (`4.6.2`)** across linear, non-linear, tied-rank, extreme-outlier, NULL-element, NaN/Inf-guard, and degenerate-input cases:

- **Total checks**: `751 / 751` passed (**0 failures**)
- **Max relative error vs Python (NumPy/SciPy)**: `1.640e-12`
- **Max relative error vs Base R**: `9.179e-12`
