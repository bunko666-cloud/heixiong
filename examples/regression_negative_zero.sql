-- heixiong 0.1.1 regression: -0.0 and +0.0 must be treated as tied.
SET statement_timeout = '30s';
SET temp_file_limit = '1GB';

-- 0.1.0 returned -1; 0.1.1 returns -0.9128709291752769 (same as R cor(method="kendall") and scipy.stats.kendalltau)
SELECT heixiong_kendall(ARRAY['-0'::float8, 0, 1, 2], ARRAY[3,2,1,0]::float8[]) AS kendall_f8;
SELECT heixiong_kendall(ARRAY['-0'::numeric, 0, 1, 2], ARRAY[3,2,1,0]::numeric[]) AS kendall_num;
-- tie on y instead of x
SELECT heixiong_kendall(ARRAY[3,2,1,0]::float8[], ARRAY['-0'::float8, 0, 1, 2]) AS kendall_y_tie;
-- other rank-based functions already treated -0 = 0 in 0.1.0; kept as regression guards
SELECT heixiong_spearman(ARRAY['-0'::float8, 0, 1, 2], ARRAY[3,2,1,0]::float8[]) AS spearman;  -- -0.9486832980505138
SELECT * FROM heixiong_mann_whitney(ARRAY['-0'::float8, 0, 1], ARRAY[0, 2, 3]::float8[]);       -- u_stat 2
SELECT * FROM heixiong_outliers_mad(ARRAY['-0'::float8, 0, 0, 0, 1, 1, 1, 2, 50]::float8[]);
