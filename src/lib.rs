mod numeric_fast;
mod stats;

use numeric_fast::{
    collect_nonnull_f64_numeric, collect_opt_f64_numeric, collect_paired_f64_numeric,
};
use pgrx::prelude::*;
use stats::{
    check_finite_f64, check_same_len, cosine_sim, covar, dot_product, kendall_tau_b, l1_distance,
    l2_distance, mann_whitney_u, ols, outliers_iqr, outliers_mad, pearson_corr, spearman_corr,
    welch_t_test, zscore_array,
};

::pgrx::pg_module_magic!();

#[inline]
fn collect_paired_f64(x: Array<f64>, y: Array<f64>, fn_name: &str) -> (Vec<f64>, Vec<f64>) {
    let nx = x.len();
    let ny = y.len();
    check_same_len(nx, ny, fn_name);
    let mut ox = Vec::with_capacity(nx);
    let mut oy = Vec::with_capacity(ny);
    for (ax, ay) in x.iter().zip(y.iter()) {
        match (ax, ay) {
            (Some(vx), Some(vy)) => {
                ox.push(check_finite_f64(vx));
                oy.push(check_finite_f64(vy));
            }
            (Some(vx), None) => { check_finite_f64(vx); }
            (None, Some(vy)) => { check_finite_f64(vy); }
            (None, None) => {}
        }
    }
    (ox, oy)
}

#[inline]
fn collect_nonnull_f64(arr: Array<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(arr.len());
    for v in arr.iter() {
        if let Some(x) = v {
            out.push(check_finite_f64(x));
        }
    }
    out
}

#[inline]
fn collect_opt_f64(arr: Array<f64>) -> Vec<Option<f64>> {
    let mut out = Vec::with_capacity(arr.len());
    for v in arr.iter() {
        out.push(v.map(check_finite_f64));
    }
    out
}

// =========================================================================
// 1. Correlation & Covariance
// =========================================================================

#[pg_extern(immutable, parallel_safe, name = "heixiong_covar_samp")]
fn heixiong_covar_samp_f64(x: Array<f64>, y: Array<f64>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64(x, y, "heixiong_covar_samp");
    covar(&ox, &oy, true)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_covar_samp")]
fn heixiong_covar_samp_num(x: Array<AnyNumeric>, y: Array<AnyNumeric>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64_numeric(x, y, "heixiong_covar_samp");
    covar(&ox, &oy, true)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_covar_pop")]
fn heixiong_covar_pop_f64(x: Array<f64>, y: Array<f64>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64(x, y, "heixiong_covar_pop");
    covar(&ox, &oy, false)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_covar_pop")]
fn heixiong_covar_pop_num(x: Array<AnyNumeric>, y: Array<AnyNumeric>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64_numeric(x, y, "heixiong_covar_pop");
    covar(&ox, &oy, false)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_corr")]
fn heixiong_corr_f64(x: Array<f64>, y: Array<f64>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64(x, y, "heixiong_corr");
    pearson_corr(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_corr")]
fn heixiong_corr_num(x: Array<AnyNumeric>, y: Array<AnyNumeric>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64_numeric(x, y, "heixiong_corr");
    pearson_corr(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_spearman")]
fn heixiong_spearman_f64(x: Array<f64>, y: Array<f64>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64(x, y, "heixiong_spearman");
    spearman_corr(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_spearman")]
fn heixiong_spearman_num(x: Array<AnyNumeric>, y: Array<AnyNumeric>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64_numeric(x, y, "heixiong_spearman");
    spearman_corr(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_kendall")]
fn heixiong_kendall_f64(x: Array<f64>, y: Array<f64>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64(x, y, "heixiong_kendall");
    kendall_tau_b(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_kendall")]
fn heixiong_kendall_num(x: Array<AnyNumeric>, y: Array<AnyNumeric>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64_numeric(x, y, "heixiong_kendall");
    kendall_tau_b(&ox, &oy)
}

// =========================================================================
// 2. Simple Linear Regression (OLS): parameter order (y, x) matches PG regr_*
// =========================================================================

#[pg_extern(immutable, parallel_safe, name = "heixiong_ols")]
fn heixiong_ols_f64(y: Array<f64>, x: Array<f64>) -> TableIterator<
    'static,
    (
        name!(n, i64),
        name!(slope, Option<f64>),
        name!(intercept, Option<f64>),
        name!(r, Option<f64>),
        name!(r2, Option<f64>),
        name!(std_err_slope, Option<f64>),
        name!(residual_stddev, Option<f64>),
    ),
> {
    let (oy, ox) = collect_paired_f64(y, x, "heixiong_ols");
    let res = ols(&oy, &ox);
    TableIterator::once((
        res.n,
        res.slope,
        res.intercept,
        res.r,
        res.r2,
        res.std_err_slope,
        res.residual_stddev,
    ))
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_ols")]
fn heixiong_ols_num(y: Array<AnyNumeric>, x: Array<AnyNumeric>) -> TableIterator<
    'static,
    (
        name!(n, i64),
        name!(slope, Option<f64>),
        name!(intercept, Option<f64>),
        name!(r, Option<f64>),
        name!(r2, Option<f64>),
        name!(std_err_slope, Option<f64>),
        name!(residual_stddev, Option<f64>),
    ),
> {
    let (oy, ox) = collect_paired_f64_numeric(y, x, "heixiong_ols");
    let res = ols(&oy, &ox);
    TableIterator::once((
        res.n,
        res.slope,
        res.intercept,
        res.r,
        res.r2,
        res.std_err_slope,
        res.residual_stddev,
    ))
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_ols_slope")]
fn heixiong_ols_slope_f64(y: Array<f64>, x: Array<f64>) -> Option<f64> {
    let (oy, ox) = collect_paired_f64(y, x, "heixiong_ols_slope");
    ols(&oy, &ox).slope
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_ols_slope")]
fn heixiong_ols_slope_num(y: Array<AnyNumeric>, x: Array<AnyNumeric>) -> Option<f64> {
    let (oy, ox) = collect_paired_f64_numeric(y, x, "heixiong_ols_slope");
    ols(&oy, &ox).slope
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_ols_intercept")]
fn heixiong_ols_intercept_f64(y: Array<f64>, x: Array<f64>) -> Option<f64> {
    let (oy, ox) = collect_paired_f64(y, x, "heixiong_ols_intercept");
    ols(&oy, &ox).intercept
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_ols_intercept")]
fn heixiong_ols_intercept_num(y: Array<AnyNumeric>, x: Array<AnyNumeric>) -> Option<f64> {
    let (oy, ox) = collect_paired_f64_numeric(y, x, "heixiong_ols_intercept");
    ols(&oy, &ox).intercept
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_ols_r2")]
fn heixiong_ols_r2_f64(y: Array<f64>, x: Array<f64>) -> Option<f64> {
    let (oy, ox) = collect_paired_f64(y, x, "heixiong_ols_r2");
    ols(&oy, &ox).r2
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_ols_r2")]
fn heixiong_ols_r2_num(y: Array<AnyNumeric>, x: Array<AnyNumeric>) -> Option<f64> {
    let (oy, ox) = collect_paired_f64_numeric(y, x, "heixiong_ols_r2");
    ols(&oy, &ox).r2
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_ols_predict")]
fn heixiong_ols_predict_f64(y: Array<f64>, x: Array<f64>, x_new: f64) -> Option<f64> {
    check_finite_f64(x_new);
    let (oy, ox) = collect_paired_f64(y, x, "heixiong_ols_predict");
    let res = ols(&oy, &ox);
    match (res.intercept, res.slope) {
        (Some(b0), Some(b1)) => Some(b0 + b1 * x_new),
        _ => None,
    }
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_ols_predict")]
fn heixiong_ols_predict_num(y: Array<AnyNumeric>, x: Array<AnyNumeric>, x_new: f64) -> Option<f64> {
    check_finite_f64(x_new);
    let (oy, ox) = collect_paired_f64_numeric(y, x, "heixiong_ols_predict");
    let res = ols(&oy, &ox);
    match (res.intercept, res.slope) {
        (Some(b0), Some(b1)) => Some(b0 + b1 * x_new),
        _ => None,
    }
}

// =========================================================================
// 3. Vector Metrics
// =========================================================================

#[pg_extern(immutable, parallel_safe, name = "heixiong_dot")]
fn heixiong_dot_f64(x: Array<f64>, y: Array<f64>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64(x, y, "heixiong_dot");
    dot_product(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_dot")]
fn heixiong_dot_num(x: Array<AnyNumeric>, y: Array<AnyNumeric>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64_numeric(x, y, "heixiong_dot");
    dot_product(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_l2_distance")]
fn heixiong_l2_distance_f64(x: Array<f64>, y: Array<f64>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64(x, y, "heixiong_l2_distance");
    l2_distance(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_l2_distance")]
fn heixiong_l2_distance_num(x: Array<AnyNumeric>, y: Array<AnyNumeric>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64_numeric(x, y, "heixiong_l2_distance");
    l2_distance(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_l1_distance")]
fn heixiong_l1_distance_f64(x: Array<f64>, y: Array<f64>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64(x, y, "heixiong_l1_distance");
    l1_distance(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_l1_distance")]
fn heixiong_l1_distance_num(x: Array<AnyNumeric>, y: Array<AnyNumeric>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64_numeric(x, y, "heixiong_l1_distance");
    l1_distance(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_cosine_sim")]
fn heixiong_cosine_sim_f64(x: Array<f64>, y: Array<f64>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64(x, y, "heixiong_cosine_sim");
    cosine_sim(&ox, &oy)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_cosine_sim")]
fn heixiong_cosine_sim_num(x: Array<AnyNumeric>, y: Array<AnyNumeric>) -> Option<f64> {
    let (ox, oy) = collect_paired_f64_numeric(x, y, "heixiong_cosine_sim");
    cosine_sim(&ox, &oy)
}

// =========================================================================
// 4. Two-Sample Hypothesis Tests
// =========================================================================

#[pg_extern(immutable, parallel_safe, name = "heixiong_welch_t")]
fn heixiong_welch_t_f64(a: Array<f64>, b: Array<f64>) -> TableIterator<
    'static,
    (
        name!(n1, i64),
        name!(n2, i64),
        name!(mean1, Option<f64>),
        name!(mean2, Option<f64>),
        name!(diff, Option<f64>),
        name!(t_stat, Option<f64>),
        name!(df, Option<f64>),
        name!(p_value, Option<f64>),
    ),
> {
    let va = collect_nonnull_f64(a);
    let vb = collect_nonnull_f64(b);
    let r = welch_t_test(&va, &vb);
    TableIterator::once((r.n1, r.n2, r.mean1, r.mean2, r.diff, r.t_stat, r.df, r.p_value))
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_welch_t")]
fn heixiong_welch_t_num(a: Array<AnyNumeric>, b: Array<AnyNumeric>) -> TableIterator<
    'static,
    (
        name!(n1, i64),
        name!(n2, i64),
        name!(mean1, Option<f64>),
        name!(mean2, Option<f64>),
        name!(diff, Option<f64>),
        name!(t_stat, Option<f64>),
        name!(df, Option<f64>),
        name!(p_value, Option<f64>),
    ),
> {
    let va = collect_nonnull_f64_numeric(a);
    let vb = collect_nonnull_f64_numeric(b);
    let r = welch_t_test(&va, &vb);
    TableIterator::once((r.n1, r.n2, r.mean1, r.mean2, r.diff, r.t_stat, r.df, r.p_value))
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_mann_whitney")]
fn heixiong_mann_whitney_f64(a: Array<f64>, b: Array<f64>) -> TableIterator<
    'static,
    (
        name!(n1, i64),
        name!(n2, i64),
        name!(u_stat, Option<f64>),
        name!(z_stat, Option<f64>),
        name!(p_value, Option<f64>),
    ),
> {
    let va = collect_nonnull_f64(a);
    let vb = collect_nonnull_f64(b);
    let r = mann_whitney_u(&va, &vb);
    TableIterator::once((r.n1, r.n2, r.u_stat, r.z_stat, r.p_value))
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_mann_whitney")]
fn heixiong_mann_whitney_num(a: Array<AnyNumeric>, b: Array<AnyNumeric>) -> TableIterator<
    'static,
    (
        name!(n1, i64),
        name!(n2, i64),
        name!(u_stat, Option<f64>),
        name!(z_stat, Option<f64>),
        name!(p_value, Option<f64>),
    ),
> {
    let va = collect_nonnull_f64_numeric(a);
    let vb = collect_nonnull_f64_numeric(b);
    let r = mann_whitney_u(&va, &vb);
    TableIterator::once((r.n1, r.n2, r.u_stat, r.z_stat, r.p_value))
}

// =========================================================================
// 5. Outlier Detection & Z-score Scaling
// =========================================================================

#[pg_extern(immutable, parallel_safe, name = "heixiong_zscore")]
fn heixiong_zscore_f64(arr: Array<f64>) -> Option<Vec<Option<f64>>> {
    let vals = collect_opt_f64(arr);
    zscore_array(&vals)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_zscore")]
fn heixiong_zscore_num(arr: Array<AnyNumeric>) -> Option<Vec<Option<f64>>> {
    let vals = collect_opt_f64_numeric(arr);
    zscore_array(&vals)
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_outliers_iqr")]
fn heixiong_outliers_iqr_f64(
    arr: Array<f64>,
    k: default!(f64, 1.5),
) -> TableIterator<
    'static,
    (name!(idx, i32), name!(val, f64), name!(bound, String)),
> {
    let vals = collect_opt_f64(arr);
    TableIterator::new(outliers_iqr(&vals, k).into_iter())
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_outliers_iqr")]
fn heixiong_outliers_iqr_num(
    arr: Array<AnyNumeric>,
    k: default!(f64, 1.5),
) -> TableIterator<
    'static,
    (name!(idx, i32), name!(val, f64), name!(bound, String)),
> {
    let vals = collect_opt_f64_numeric(arr);
    TableIterator::new(outliers_iqr(&vals, k).into_iter())
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_outliers_mad")]
fn heixiong_outliers_mad_f64(
    arr: Array<f64>,
    threshold: default!(f64, 3.5),
) -> TableIterator<
    'static,
    (name!(idx, i32), name!(val, f64), name!(mod_zscore, f64)),
> {
    let vals = collect_opt_f64(arr);
    TableIterator::new(outliers_mad(&vals, threshold).into_iter())
}

#[pg_extern(immutable, parallel_safe, name = "heixiong_outliers_mad")]
fn heixiong_outliers_mad_num(
    arr: Array<AnyNumeric>,
    threshold: default!(f64, 3.5),
) -> TableIterator<
    'static,
    (name!(idx, i32), name!(val, f64), name!(mod_zscore, f64)),
> {
    let vals = collect_opt_f64_numeric(arr);
    TableIterator::new(outliers_mad(&vals, threshold).into_iter())
}
