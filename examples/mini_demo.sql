-- heixiong (台灣黑熊) v0.1.0 — 5-Minute Mini Demo
-- Run after: CREATE EXTENSION heixiong;

WITH study(student, hours, scores) AS (
    VALUES
        ('小明', ARRAY[1, 2, 3, 4]::float8[], ARRAY[60, 70, 80, 90]::float8[]),
        ('小華', ARRAY[1, 2, 3, 4]::float8[], ARRAY[62, 68, 79, 91]::float8[]),
        ('小美', ARRAY[1, 2, 3, 4]::float8[], ARRAY[90, 80, 70, 60]::float8[])
)
SELECT
    student,
    round(heixiong_corr(hours, scores)::numeric, 4)              AS pearson_r,
    round(heixiong_ols_slope(scores, hours)::numeric, 4)         AS slope,
    round(heixiong_ols_intercept(scores, hours)::numeric, 4)     AS intercept,
    round(heixiong_ols_r2(scores, hours)::numeric, 4)            AS r2,
    round(heixiong_ols_predict(scores, hours, 5.0)::numeric, 2)  AS pred_5h
FROM study;

-- Two-sample A/B test (Welch's t-test + Mann-Whitney U)
SELECT * FROM heixiong_welch_t(
    ARRAY[120, 135, 128, 142, 118, 130, 125, 138, 129, 133]::float8[],
    ARRAY[ 95, 102,  98, 108,  92, 100,  97, 105,  99, 101]::float8[]
);

SELECT * FROM heixiong_mann_whitney(
    ARRAY[100, 105, 102, 108, 101, 104, 103, 106, 102, 2500]::float8[],
    ARRAY[ 90,  92,  91,  94,  89,  93,  92,  95,  91,   94]::float8[]
);

-- Outlier detection (IQR & MAD Modified Z-score)
SELECT * FROM heixiong_outliers_iqr(ARRAY[25.1, 25.3, 24.9, 25.2, 25.0, 25.4, 24.8, 25.1, 68.5, 25.2]::float8[], 1.5);
SELECT * FROM heixiong_outliers_mad(ARRAY[25.1, 25.3, 24.9, 25.2, 25.0, 25.4, 24.8, 25.1, 68.5, 25.2]::float8[], 3.5);
