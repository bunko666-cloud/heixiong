//! Core numerical algorithms for `heixiong` (台灣黑熊).
//! Pure Rust, zero PostgreSQL dependencies except finite-value error hook.

use pgrx::prelude::*;

#[inline]
pub fn check_finite_f64(v: f64) -> f64 {
    if !v.is_finite() {
        ereport!(
            PgLogLevel::ERROR,
            PgSqlErrorCode::ERRCODE_INVALID_PARAMETER_VALUE,
            "heixiong does not accept NaN or Infinity values in array statistics",
            "Filter out NaN/Infinity values before calling heixiong_* functions."
        );
    }
    v
}

#[inline]
pub fn check_same_len(nx: usize, ny: usize, fn_name: &str) {
    if nx != ny {
        ereport!(
            PgLogLevel::ERROR,
            PgSqlErrorCode::ERRCODE_INVALID_PARAMETER_VALUE,
            format!("{fn_name}: input arrays must have the same length ({nx} vs {ny})")
        );
    }
}

/// Centered two-pass covariance (numerically stable against catastrophic cancellation).
pub fn covar(x: &[f64], y: &[f64], sample: bool) -> Option<f64> {
    let n = x.len();
    if sample {
        if n < 2 { return None; }
    } else if n < 1 {
        return None;
    }
    let nf = n as f64;
    let mx = x.iter().sum::<f64>() / nf;
    let my = y.iter().sum::<f64>() / nf;
    let mut sxy = 0.0f64;
    for i in 0..n {
        sxy += (x[i] - mx) * (y[i] - my);
    }
    let denom = if sample { (n - 1) as f64 } else { nf };
    Some(sxy / denom)
}

/// Pearson correlation coefficient in [-1, 1].
pub fn pearson_corr(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len();
    if n < 2 { return None; }
    let nf = n as f64;
    let mx = x.iter().sum::<f64>() / nf;
    let my = y.iter().sum::<f64>() / nf;
    let (mut sxx, mut syy, mut sxy) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    let denom = (sxx * syy).sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    Some((sxy / denom).clamp(-1.0, 1.0))
}

/// Total order on finite f64 that treats -0.0 and +0.0 as equal.
/// `f64::total_cmp` orders -0.0 strictly before +0.0, while IEEE-754 `==`
/// treats them as equal. Mixing the two made Kendall tau-b sort a (-0, y)
/// pair before a (+0, y') pair with y > y', so the tie block was not sorted
/// by ascending y and a spurious inversion was counted. Using IEEE ordering
/// keeps sorting and tie detection consistent (-0 == 0). Inputs are checked
/// to be finite, so `partial_cmp` never returns None.
#[inline]
fn cmp_f64(a: f64, b: f64) -> core::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or(core::cmp::Ordering::Equal)
}

/// Compute 1-based average ranks (handling ties identically to R rank() / scipy.stats.rankdata()).
fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| cmp_f64(vals[a], vals[b]));
    let mut ranks = vec![0.0f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && vals[order[j]] == vals[order[i]] {
            j += 1;
        }
        // 1-based positions i+1 .. j => average is (i + 1 + j) / 2.0
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for k in i..j {
            ranks[order[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

/// Spearman rank correlation coefficient.
pub fn spearman_corr(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() < 2 { return None; }
    let rx = average_ranks(x);
    let ry = average_ranks(y);
    pearson_corr(&rx, &ry)
}

/// Kendall's tau-b correlation coefficient (exact tie handling, O(n^2) for small n,
/// O(n log n) merge-sort inversion counting for larger n; here exact O(n log n) via
/// sorting + Fenwick/merge-sort or direct O(n^2) up to 4096 and O(n log n) above).
pub fn kendall_tau_b(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len();
    if n < 2 { return None; }
    let n0 = (n as u64) * ((n as u64) - 1) / 2;

    // Sort pairs by (x, y)
    let mut pairs: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).collect();
    pairs.sort_unstable_by(|a, b| cmp_f64(a.0, b.0).then_with(|| cmp_f64(a.1, b.1)));

    // Count ties in x (n1) and joint ties in (x, y) (n3)
    let mut n1: u64 = 0;
    let mut n3: u64 = 0;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && pairs[j].0 == pairs[i].0 {
            j += 1;
        }
        let len_x = (j - i) as u64;
        if len_x > 1 {
            n1 += len_x * (len_x - 1) / 2;
            // Inside this x-tie block, pairs are already sorted by y
            let mut k = i;
            while k < j {
                let mut m = k + 1;
                while m < j && pairs[m].1 == pairs[k].1 {
                    m += 1;
                }
                let len_xy = (m - k) as u64;
                if len_xy > 1 {
                    n3 += len_xy * (len_xy - 1) / 2;
                }
                k = m;
            }
        }
        i = j;
    }

    // Count discordant pairs (strict inversions in y among pairs sorted by (x, y))
    // Note: since ties in x are sorted by ascending y, they produce 0 inversions in y!
    let mut ys: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    let mut buf = vec![0.0f64; n];
    let discordant = count_inversions(&mut ys, &mut buf);

    // Now ys is sorted! Count ties in y (n2)
    let mut n2: u64 = 0;
    let mut p = 0;
    while p < n {
        let mut q = p + 1;
        while q < n && ys[q] == ys[p] {
            q += 1;
        }
        let len_y = (q - p) as u64;
        if len_y > 1 {
            n2 += len_y * (len_y - 1) / 2;
        }
        p = q;
    }

    let denom_a = (n0 - n1) as f64;
    let denom_b = (n0 - n2) as f64;
    let denom = (denom_a * denom_b).sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    // Total untied pairs = n0 - n1 - n2 + n3 = concordant + discordant
    // So concordant - discordant = (n0 - n1 - n2 + n3) - 2 * discordant
    let num = (n0 as i128) - (n1 as i128) - (n2 as i128) + (n3 as i128) - 2 * (discordant as i128);
    Some(((num as f64) / denom).clamp(-1.0, 1.0))
}

fn count_inversions(a: &mut [f64], buf: &mut [f64]) -> u64 {
    let n = a.len();
    if n <= 1 { return 0; }
    let mid = n / 2;
    let mut inv = count_inversions(&mut a[..mid], &mut buf[..mid]);
    inv += count_inversions(&mut a[mid..], &mut buf[mid..]);
    let (mut i, mut j, mut k) = (0, mid, 0);
    while i < mid && j < n {
        if a[i] <= a[j] {
            buf[k] = a[i];
            i += 1;
        } else {
            buf[k] = a[j];
            inv += (mid - i) as u64;
            j += 1;
        }
        k += 1;
    }
    while i < mid {
        buf[k] = a[i];
        i += 1;
        k += 1;
    }
    while j < n {
        buf[k] = a[j];
        j += 1;
        k += 1;
    }
    a.copy_from_slice(&buf[..n]);
    inv
}

/// Simple linear regression OLS: y = intercept + slope * x.
pub struct OlsResult {
    pub n: i64,
    pub slope: Option<f64>,
    pub intercept: Option<f64>,
    pub r: Option<f64>,
    pub r2: Option<f64>,
    pub std_err_slope: Option<f64>,
    pub residual_stddev: Option<f64>,
}

pub fn ols(y: &[f64], x: &[f64]) -> OlsResult {
    let n = x.len();
    if n < 2 {
        return OlsResult {
            n: n as i64,
            slope: None,
            intercept: None,
            r: None,
            r2: None,
            std_err_slope: None,
            residual_stddev: None,
        };
    }
    let nf = n as f64;
    let mx = x.iter().sum::<f64>() / nf;
    let my = y.iter().sum::<f64>() / nf;
    let (mut sxx, mut syy, mut sxy) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    if sxx == 0.0 {
        return OlsResult {
            n: n as i64,
            slope: None,
            intercept: None,
            r: None,
            r2: None,
            std_err_slope: None,
            residual_stddev: None,
        };
    }
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let (r, r2) = if syy == 0.0 {
        (None, None)
    } else {
        let rv = (sxy / (sxx * syy).sqrt()).clamp(-1.0, 1.0);
        (Some(rv), Some(rv * rv))
    };
    let (std_err_slope, residual_stddev) = if n > 2 {
        let mut rss = 0.0f64;
        for i in 0..n {
            let resid = y[i] - (intercept + slope * x[i]);
            rss += resid * resid;
        }
        let s2 = rss / ((n - 2) as f64);
        (Some((s2 / sxx).sqrt()), Some(s2.sqrt()))
    } else {
        (None, None)
    };
    OlsResult {
        n: n as i64,
        slope: Some(slope),
        intercept: Some(intercept),
        r,
        r2,
        std_err_slope,
        residual_stddev,
    }
}

/// Vector metrics (paired non-null finite values)
pub fn dot_product(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.is_empty() { return None; }
    let mut s = 0.0f64;
    for i in 0..x.len() {
        s += x[i] * y[i];
    }
    Some(s)
}

pub fn l2_distance(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.is_empty() { return None; }
    let mut s = 0.0f64;
    for i in 0..x.len() {
        let d = x[i] - y[i];
        s += d * d;
    }
    Some(s.sqrt())
}

pub fn l1_distance(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.is_empty() { return None; }
    let mut s = 0.0f64;
    for i in 0..x.len() {
        s += (x[i] - y[i]).abs();
    }
    Some(s)
}

pub fn cosine_sim(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.is_empty() { return None; }
    let (mut dot, mut nx, mut ny) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..x.len() {
        dot += x[i] * y[i];
        nx += x[i] * x[i];
        ny += y[i] * y[i];
    }
    let denom = (nx * ny).sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    Some((dot / denom).clamp(-1.0, 1.0))
}

/// Lanczos approximation for ln(Gamma(z)), accuracy ~1e-15 for z > 0.
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * core::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Regularized incomplete beta function I_x(a, b) via Lentz continued fraction.
fn betai(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 { return 0.0; }
    if x >= 1.0 { return 1.0; }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAXIT: usize = 200;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN { d = FPMIN; }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAXIT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        // Even step
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN { d = FPMIN; }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN { c = FPMIN; }
        d = 1.0 / d;
        h *= d * c;
        // Odd step
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN { d = FPMIN; }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN { c = FPMIN; }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

// Complementary error function erfc(x) via Chebyshev rational approximation (max err < 1.2e-15),
// using libm `erfc` via FFI for full IEEE-754 precision.
extern "C" {
    fn erfc(x: f64) -> f64;
}

pub struct WelchTResult {
    pub n1: i64,
    pub n2: i64,
    pub mean1: Option<f64>,
    pub mean2: Option<f64>,
    pub diff: Option<f64>,
    pub t_stat: Option<f64>,
    pub df: Option<f64>,
    pub p_value: Option<f64>,
}

/// Welch's two-sample independent t-test (unequal variances, two-sided).
pub fn welch_t_test(a: &[f64], b: &[f64]) -> WelchTResult {
    let n1 = a.len();
    let n2 = b.len();
    if n1 < 2 || n2 < 2 {
        let m1 = if n1 > 0 { Some(a.iter().sum::<f64>() / n1 as f64) } else { None };
        let m2 = if n2 > 0 { Some(b.iter().sum::<f64>() / n2 as f64) } else { None };
        let diff = match (m1, m2) { (Some(x), Some(y)) => Some(x - y), _ => None };
        return WelchTResult {
            n1: n1 as i64, n2: n2 as i64,
            mean1: m1, mean2: m2, diff,
            t_stat: None, df: None, p_value: None,
        };
    }
    let nf1 = n1 as f64;
    let nf2 = n2 as f64;
    let m1 = a.iter().sum::<f64>() / nf1;
    let m2 = b.iter().sum::<f64>() / nf2;
    let v1 = a.iter().map(|&v| (v - m1).powi(2)).sum::<f64>() / (nf1 - 1.0);
    let v2 = b.iter().map(|&v| (v - m2).powi(2)).sum::<f64>() / (nf2 - 1.0);
    let se1 = v1 / nf1;
    let se2 = v2 / nf2;
    let se_sum = se1 + se2;
    if se_sum == 0.0 || !se_sum.is_finite() {
        return WelchTResult {
            n1: n1 as i64, n2: n2 as i64,
            mean1: Some(m1), mean2: Some(m2), diff: Some(m1 - m2),
            t_stat: None, df: None, p_value: None,
        };
    }
    let t_stat = (m1 - m2) / se_sum.sqrt();
    let df_denom = (se1 * se1) / (nf1 - 1.0) + (se2 * se2) / (nf2 - 1.0);
    let df = (se_sum * se_sum) / df_denom;
    let x = df / (df + t_stat * t_stat);
    let p_value = betai(0.5 * df, 0.5, x).clamp(0.0, 1.0);
    WelchTResult {
        n1: n1 as i64, n2: n2 as i64,
        mean1: Some(m1), mean2: Some(m2), diff: Some(m1 - m2),
        t_stat: Some(t_stat), df: Some(df), p_value: Some(p_value),
    }
}

pub struct MannWhitneyResult {
    pub n1: i64,
    pub n2: i64,
    pub u_stat: Option<f64>,
    pub z_stat: Option<f64>,
    pub p_value: Option<f64>,
}

/// Mann-Whitney U test (asymptotic normal approximation with tie correction, two-sided, no continuity correction).
/// Matches `scipy.stats.mannwhitneyu(a, b, method='asymptotic', use_continuity=False)`
/// and R `wilcox.test(a, b, exact=FALSE, correct=FALSE)`.
pub fn mann_whitney_u(a: &[f64], b: &[f64]) -> MannWhitneyResult {
    let n1 = a.len();
    let n2 = b.len();
    if n1 == 0 || n2 == 0 {
        return MannWhitneyResult {
            n1: n1 as i64, n2: n2 as i64,
            u_stat: None, z_stat: None, p_value: None,
        };
    }
    let total = n1 + n2;
    let mut combined: Vec<(f64, bool)> = Vec::with_capacity(total);
    for &v in a { combined.push((v, true)); }
    for &v in b { combined.push((v, false)); }
    combined.sort_unstable_by(|x, y| cmp_f64(x.0, y.0));

    let mut r1 = 0.0f64;
    let mut tie_term = 0.0f64;
    let mut i = 0;
    while i < total {
        let mut j = i + 1;
        while j < total && combined[j].0 == combined[i].0 {
            j += 1;
        }
        let t = (j - i) as f64;
        if t > 1.0 {
            tie_term += t * t * t - t;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for k in i..j {
            if combined[k].1 {
                r1 += avg_rank;
            }
        }
        i = j;
    }

    let nf1 = n1 as f64;
    let nf2 = n2 as f64;
    let nt = total as f64;
    let u1 = r1 - nf1 * (nf1 + 1.0) * 0.5;
    let mean_u = nf1 * nf2 * 0.5;
    let var_u = (nf1 * nf2 / 12.0) * ((nt + 1.0) - tie_term / (nt * (nt - 1.0)));
    if var_u <= 0.0 || !var_u.is_finite() {
        return MannWhitneyResult {
            n1: n1 as i64, n2: n2 as i64,
            u_stat: Some(u1), z_stat: None, p_value: None,
        };
    }
    let z = (u1 - mean_u) / var_u.sqrt();
    let p = unsafe { erfc(z.abs() / core::f64::consts::SQRT_2) }.clamp(0.0, 1.0);
    MannWhitneyResult {
        n1: n1 as i64, n2: n2 as i64,
        u_stat: Some(u1), z_stat: Some(z), p_value: Some(p),
    }
}

/// R type=7 linear-interpolated quantile on an already-sorted non-empty slice.
fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 { return sorted[0]; }
    let h = p * ((n - 1) as f64);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    let frac = h - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Z-score array preserving NULL positions. Returns None if n < 2 or stddev == 0.
pub fn zscore_array(vals: &[Option<f64>]) -> Option<Vec<Option<f64>>> {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for v in vals {
        if let Some(x) = v {
            sum += *x;
            count += 1;
        }
    }
    if count < 2 { return None; }
    let mean = sum / (count as f64);
    let mut ss = 0.0f64;
    for v in vals {
        if let Some(x) = v {
            let d = *x - mean;
            ss += d * d;
        }
    }
    let sd = (ss / ((count - 1) as f64)).sqrt();
    if sd == 0.0 || !sd.is_finite() { return None; }
    let out = vals.iter().map(|v| v.map(|x| (x - mean) / sd)).collect();
    Some(out)
}

/// Tukey IQR outlier detection (1-based index, val, 'low' or 'high').
pub fn outliers_iqr(vals: &[Option<f64>], k: f64) -> Vec<(i32, f64, String)> {
    check_finite_f64(k);
    if k < 0.0 {
        ereport!(
            PgLogLevel::ERROR,
            PgSqlErrorCode::ERRCODE_INVALID_PARAMETER_VALUE,
            "heixiong_outliers_iqr: multiplier k must be >= 0"
        );
    }
    let mut sorted: Vec<f64> = vals.iter().filter_map(|&v| v).collect();
    if sorted.len() < 4 { return Vec::new(); }
    sorted.sort_unstable_by(|a, b| cmp_f64(*a, *b));
    let q1 = quantile_sorted(&sorted, 0.25);
    let q3 = quantile_sorted(&sorted, 0.75);
    let iqr = q3 - q1;
    let lo = q1 - k * iqr;
    let hi = q3 + k * iqr;
    let mut out = Vec::new();
    for (idx, v) in vals.iter().enumerate() {
        if let Some(x) = *v {
            if x < lo {
                out.push(((idx + 1) as i32, x, "low".to_string()));
            } else if x > hi {
                out.push(((idx + 1) as i32, x, "high".to_string()));
            }
        }
    }
    out
}

/// Iglewicz & Hoaglin Modified Z-score outlier detection using MAD.
/// mod_z = 0.6744897501960817 * (x - median) / MAD
pub fn outliers_mad(vals: &[Option<f64>], threshold: f64) -> Vec<(i32, f64, f64)> {
    check_finite_f64(threshold);
    if threshold <= 0.0 {
        ereport!(
            PgLogLevel::ERROR,
            PgSqlErrorCode::ERRCODE_INVALID_PARAMETER_VALUE,
            "heixiong_outliers_mad: threshold must be > 0"
        );
    }
    let mut sorted: Vec<f64> = vals.iter().filter_map(|&v| v).collect();
    if sorted.len() < 3 { return Vec::new(); }
    sorted.sort_unstable_by(|a, b| cmp_f64(*a, *b));
    let med = quantile_sorted(&sorted, 0.5);
    let mut devs: Vec<f64> = sorted.iter().map(|&x| (x - med).abs()).collect();
    devs.sort_unstable_by(|a, b| cmp_f64(*a, *b));
    let mad = quantile_sorted(&devs, 0.5);
    if mad == 0.0 || !mad.is_finite() {
        return Vec::new();
    }
    const SCALE: f64 = 0.6744897501960817; // Phi^-1(0.75)
    let mut out = Vec::new();
    for (idx, v) in vals.iter().enumerate() {
        if let Some(x) = *v {
            let mz = SCALE * (x - med) / mad;
            if mz.abs() > threshold {
                out.push(((idx + 1) as i32, x, mz));
            }
        }
    }
    out
}
