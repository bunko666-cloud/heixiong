# Changelog

## 0.1.1 — 2026-12-18

### Fixed
- `heixiong_kendall(float8[], float8[])` / `heixiong_kendall(numeric[], numeric[])`: `-0.0` and `+0.0` were not
  treated as tied. The pair list was sorted with `f64::total_cmp`, which orders `-0.0` strictly before `+0.0`,
  while tie detection used IEEE-754 `==`, which treats them as equal. When the `(-0, y)` pair came before a
  `(+0, y')` pair with `y > y'`, the x-tie block was not ordered by ascending y, so one spurious inversion
  (discordant pair) was counted. Example: `heixiong_kendall(ARRAY['-0'::float8, 0, 1, 2], ARRAY[3,2,1,0])`
  returned `-1` in 0.1.0; it now returns `-0.9128709291752769`, matching R `cor(method = "kendall")`,
  SciPy `kendalltau`, Python and the portable PL/pgSQL edition.
- All other `total_cmp` sorts (Spearman average ranks, Mann-Whitney combined ranks, IQR/MAD outlier quantiles
  and MAD deviations) now use the same IEEE ordering helper, so sorting and tie detection agree on `-0`/`+0`.
  These functions already gave correct results in 0.1.0; the change is defensive.

### Upgrade
- `ALTER EXTENSION heixiong UPDATE TO '0.1.1';` (no SQL objects change; install the 0.1.1 library first).
- Regression cases: [`examples/regression_negative_zero.sql`](examples/regression_negative_zero.sql).

## 0.1.0
- Initial release.
