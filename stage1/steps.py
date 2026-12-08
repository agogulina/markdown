"""SQL-шаги этапа 1. Каждый шаг читает исходный parquet (или панель) и пишет небольшой CSV.

Проходы по исходному файлу продаж:
  dates      — список дат (для автоматического определения блоков дат);
  screen     — показатели всех категорий и форматов (обоснование выбора области анализа);
  promo_fit  — проверка, как promo_discount отражается в выручке (доля, проценты или уже в цене);
  aggregate  — качество данных и потери по категории × формату × блоку × сроку годности (все магазины области);
  depth      — гистограмма глубины зелёной скидки;
  sku        — характеристики товаров (постоянство срока годности, единицы, кванта);
  stores     — показатели по магазинам (распределение потерь, база для выборки);
  panel      — панель «магазин × товар × день» для выборки магазинов (используется и этапами 2–5).
Проходы по панели: panel_checks (дубли ключа, перенос остатков между днями, наивная оценка дефицита).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .common import Params, q, rows_cte, scope_where, src

TOLS_PRICE = (0.01, 0.02, 0.05)


def _copy(con, sql: str, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    con.execute(f"COPY ({sql}) TO '{tmp.as_posix()}' (HEADER, DELIMITER ',')")
    tmp.replace(path)


def block_sql(periods: pd.DataFrame) -> str:
    """Номер блока по дате. Блок — непрерывная серия дат (определяется в post.detect_blocks)."""
    if periods is None or periods.empty:
        return "0"
    parts = [f"WHEN d BETWEEN DATE '{r.start}' AND DATE '{r.end}' THEN {int(r.block)}" for r in periods.itertuples()]
    return "CASE " + " ".join(parts) + " ELSE 0 END"


# ------------------------------------------------------------------ проходы по исходному файлу
# поля, которые используют следующие шаги (остальные поля исходного файла в очищенную выборку не попадают)
CLEAN_COLS = ["tt_format", "type_tt", "group_lv1", "group_lv2", "retail_price", "sebest", "all_sales_amt",
              "sales", "sales_gp", "supply", "morning_leftovers", "evening_leftovers", "write_off",
              "exp_date", "promo_discount", "is_promo"]


def clean(con, p: Params, out: Path, log=print):
    """Одна строка на ключ «дата × магазин × товар» в области анализа.
    Работает по частям: магазины делятся на clean_chunks групп по id_tt, каждая группа обрабатывается отдельно,
    поэтому памяти нужно примерно в clean_chunks раз меньше. Готовые части при повторном запуске пропускаются.
    n_copies — сколько одинаковых строк было (удалено n_copies − 1); n_versions — сколько различающихся по деловым
    полям строк осталось с этим ключом (1 — повторы были точными копиями)."""
    d = Path(p.scope_file)
    d.mkdir(parents=True, exist_ok=True)
    k = int(p.clean_chunks)
    cols = ", ".join(['"date"', "id_tt", "id_sku"] + CLEAN_COLS)
    for i in range(k):
        part = d / f"part_{i:03d}.parquet"
        if part.exists():
            continue
        tmp = d / f"part_{i:03d}.tmp"
        sql = f"""
WITH g AS (
  SELECT {cols},
    CASE WHEN bonus_card IS NOT NULL AND length(trim(CAST(bonus_card AS VARCHAR), '{{}}[] ')) > 0 THEN 'card' END AS bonus_card,
    COUNT(*) AS n_copies
  FROM {src(p.sales)}
  WHERE {scope_where(p)} AND id_tt % {k} = {i}
  GROUP BY ALL
)
SELECT *, COUNT(*) OVER (PARTITION BY "date", id_tt, id_sku) AS n_versions FROM g
"""
        con.execute(f"COPY ({sql}) TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)")
        tmp.replace(part)
        log(f"  часть {i + 1} из {k} готова")


def dates(con, p: Params, out: Path):
    sql = f"WITH {rows_cte(p)} SELECT d, COUNT(*) AS rows_n FROM t1 WHERE d IS NOT NULL GROUP BY d ORDER BY d"
    _copy(con, sql, out / "s1_dates.csv")


def screen(con, p: Params, out: Path):
    sql = f"""
WITH {rows_cte(p, scope=False)}
SELECT
  CASE WHEN GROUPING(cat) = 0 THEN 'category' ELSE 'format' END AS level,
  cat, fmt, type_tt,
  COUNT(*) AS rows_n,
  approx_count_distinct(id_tt) AS n_stores,
  approx_count_distinct(id_sku) AS n_sku,
  SUM(units) AS units, SUM(sg) AS green_units,
  COUNT(*) FILTER (WHERE green) AS green_rows,
  SUM(amt) AS revenue,
  SUM(wo) AS wo_units, SUM(wo * cost) AS wo_cost,
  SUM(amt) FILTER (WHERE exp_days <= 30) AS revenue_exp_le30,
  SUM(amt) FILTER (WHERE exp_days IS NOT NULL) AS revenue_exp_known
FROM t1
GROUP BY GROUPING SETS ((cat), (fmt, type_tt))
"""
    _copy(con, sql, out / "s1_screen_raw.csv")


def promo_fit(con, p: Params, out: Path):
    """Доля строк, где выручка совпадает с количеством × цена при каждой гипотезе о promo_discount.
    Берутся только строки без зелёных продаж, чтобы скидка зелёного ценника не смешивалась с промо."""
    ratio = "amt / (s * price)"
    hyp = {"fraction": "(1 - pd)", "percent": "(1 - pd / 100)", "none": "1"}
    cols = []
    for h, f in hyp.items():
        for t in TOLS_PRICE:
            cols.append(f"AVG(CASE WHEN ABS({ratio} - {f}) <= {t} THEN 1.0 ELSE 0.0 END) AS \"{h}@{t}\"")
    sel = ",\n  ".join(cols)
    base = "s > 0 AND sg = 0 AND price > 0 AND amt > 0"
    sql = f"""
WITH {rows_cte(p)}
SELECT 'promo' AS rows_kind, COUNT(*) AS n,
  approx_quantile(pd, 0.05) AS pd_q05, approx_quantile(pd, 0.5) AS pd_q50, approx_quantile(pd, 0.95) AS pd_q95,
  {sel}
FROM t1 WHERE is_promo = 1 AND pd IS NOT NULL AND {base}
UNION ALL
SELECT 'regular' AS rows_kind, COUNT(*) AS n, NULL, NULL, NULL,
  {sel}
FROM t1 WHERE is_promo = 0 AND {base}
"""
    _copy(con, sql, out / "s1_promo_fit.csv")


def aggregate(con, p: Params, out: Path, promo_mode: str, periods: pd.DataFrame):
    t_cols = ",\n  ".join(
        f"COUNT(*) FILTER (WHERE m IS NOT NULL AND e IS NOT NULL AND ABS(bal_gap) <= {t}) AS \"bal_ok@{t}\""
        for t in p.tol_grid)
    sql = f"""
WITH {rows_cte(p, promo_mode=promo_mode)},
x AS (
  SELECT *, {block_sql(periods)} AS block, strftime(d, '%Y-%m') AS month,
    LEAST(1.0, GREATEST(0.0, depth)) AS depth_c,
    (m IS NOT NULL AND e IS NOT NULL AND ABS(bal_gap) <= {p.tol}) AS bal_ok
  FROM t1
)
SELECT cat, fmt, block, month, exp_bucket,
  COUNT(*) AS rows_n,
  -- качество: пропуски
  COUNT(*) FILTER (WHERE null_price) AS null_price, COUNT(*) FILTER (WHERE null_cost) AS null_cost,
  COUNT(*) FILTER (WHERE null_s) AS null_sales, COUNT(*) FILTER (WHERE null_sg) AS null_sales_gp,
  COUNT(*) FILTER (WHERE null_supply) AS null_supply, COUNT(*) FILTER (WHERE null_wo) AS null_write_off,
  COUNT(*) FILTER (WHERE null_m) AS null_morning, COUNT(*) FILTER (WHERE null_e) AS null_evening,
  COUNT(*) FILTER (WHERE null_exp) AS null_exp,
  COUNT(*) FILTER (WHERE exp_raw >= {p.exp_max}) AS exp_service_value,
  -- качество: отрицательные значения
  COUNT(*) FILTER (WHERE s < 0) AS neg_sales, COUNT(*) FILTER (WHERE sg < 0) AS neg_sales_gp,
  COUNT(*) FILTER (WHERE supply < 0) AS neg_supply, COUNT(*) FILTER (WHERE m < 0) AS neg_morning,
  COUNT(*) FILTER (WHERE e < 0) AS neg_evening, COUNT(*) FILTER (WHERE wo < 0) AS neg_write_off,
  COUNT(*) FILTER (WHERE amt < 0) AS neg_amt, COUNT(*) FILTER (WHERE has_neg) AS any_neg,
  -- качество: цены и баланс остатков
  COUNT(*) FILTER (WHERE price <= 0) AS price_le0, COUNT(*) FILTER (WHERE cost > price AND price > 0) AS cost_gt_price,
  COUNT(*) FILTER (WHERE m IS NOT NULL AND e IS NOT NULL) AS bal_evaluable,
  {t_cols},
  COUNT(*) FILTER (WHERE m IS NOT NULL AND e IS NOT NULL AND ABS(bal_gap) <= {p.tol} + 0.01 * ABS(avail)) AS bal_ok_rel1pct,
  COUNT(*) FILTER (WHERE NOT green AND s > 0 AND price > 0) AS rev_evaluable,
  COUNT(*) FILTER (WHERE NOT green AND s > 0 AND price > 0 AND ABS(amt - s * p_full) <= {p.price_tol} * s * p_full) AS rev_consistent,
  -- повторы ключа в исходном файле (удалены шагом clean)
  SUM(n_copies - 1) AS removed_copies, SUM(n_copies - 1) FILTER (WHERE is_promo = 1) AS removed_copies_promo,
  COUNT(*) FILTER (WHERE n_versions > 1) AS keys_with_different_versions,
  -- объёмы
  COUNT(*) FILTER (WHERE avail > 0) AS rows_avail,
  SUM(units) AS units, SUM(s) AS sales, SUM(sg) AS sales_gp, SUM(wo) AS wo_units,
  SUM(amt) AS revenue, SUM(units * price) AS revenue_at_shelf_price, SUM(units * cost) AS cogs,
  SUM(GREATEST(avail, 0) * cost) AS stock_cost, SUM(GREATEST(avail, 0) * price) AS stock_retail,
  -- списания
  SUM(wo * cost) AS wo_cost, SUM(wo * price) AS wo_retail,
  COUNT(*) FILTER (WHERE wo > {p.eps}) AS wo_rows,
  -- зелёный ценник
  COUNT(*) FILTER (WHERE green) AS green_rows,
  COUNT(*) FILTER (WHERE green AND s <= 0) AS green_only_rows,
  COUNT(*) FILTER (WHERE green AND (depth < 0 OR depth > 1)) AS green_depth_out,
  SUM(sg * price * depth_c) AS green_disc,
  SUM(s * p_full + sg * price - amt) FILTER (WHERE green) AS green_disc_accounting,
  SUM(sg * price * (1 - depth_c)) AS green_revenue,
  SUM(sg * cost) AS green_cogs,
  SUM(sg) FILTER (WHERE green AND price * (1 - depth_c) < cost) AS green_units_below_cost,
  -- фактическая скидка относительно retail_price в строках без зелёных продаж (может быть отрицательной)
  SUM(s * price - amt) FILTER (WHERE is_promo = 1 AND NOT green) AS promo_disc_realized,
  SUM(s * price) FILTER (WHERE is_promo = 1 AND NOT green) AS promo_shelf_value,
  SUM(s * price - amt) FILTER (WHERE is_promo = 0 AND NOT green) AS regular_price_gap,
  SUM(s * price) FILTER (WHERE is_promo = 0 AND NOT green) AS regular_shelf_value,
  -- промо
  COUNT(*) FILTER (WHERE is_promo = 1) AS promo_rows,
  SUM(s * (price - p_full)) FILTER (WHERE is_promo = 1) AS promo_disc,
  -- дефицит (товар распродан): строки и выручка в такие дни
  COUNT(*) FILTER (WHERE stockout) AS stockout_rows,
  SUM(amt) FILTER (WHERE stockout) AS stockout_revenue,
  -- вклад сомнительных строк (отрицательные значения или несходящийся баланс)
  COUNT(*) FILTER (WHERE has_neg OR NOT bal_ok) AS flagged_rows,
  SUM(wo * cost) FILTER (WHERE has_neg OR NOT bal_ok) AS flagged_wo_cost,
  SUM(sg * price * depth_c) FILTER (WHERE has_neg OR NOT bal_ok) AS flagged_green_disc,
  SUM(amt) FILTER (WHERE has_neg OR NOT bal_ok) AS flagged_revenue
FROM x
GROUP BY ALL
"""
    _copy(con, sql, out / "s1_agg.csv")


def depth(con, p: Params, out: Path, promo_mode: str):
    sql = f"""
WITH {rows_cte(p, promo_mode=promo_mode)}
SELECT cat, CASE WHEN s <= 0 THEN 'only_green' ELSE 'mixed' END AS kind, is_promo,
  CASE WHEN depth < -1 THEN -1.05 WHEN depth > 2 THEN 2.05 ELSE FLOOR(depth * 20) / 20 END AS depth_bin,
  COUNT(*) AS rows_n, SUM(sg) AS green_units
FROM t1 WHERE green AND depth IS NOT NULL
GROUP BY ALL
"""
    _copy(con, sql, out / "s1_depth_hist.csv")


def sku(con, p: Params, out: Path):
    sql = f"""
WITH {rows_cte(p)}
SELECT id_sku, ANY_VALUE(cat) AS cat, ANY_VALUE(subcat) AS subcat,
  COUNT(DISTINCT exp_raw) AS n_exp_values, MIN(exp_raw) AS exp_min, MAX(exp_raw) AS exp_max,
  COUNT(*) AS rows_n, SUM(amt) AS revenue, SUM(wo * cost) AS wo_cost, SUM(sg) AS green_units, SUM(units) AS units
FROM t1 GROUP BY id_sku
"""
    _copy(con, sql, out / "s1_sku_raw.csv")
    sql2 = f"""
SELECT id_sku, COUNT(DISTINCT CAST(unit AS VARCHAR)) AS n_units, ANY_VALUE(CAST(unit AS VARCHAR)) AS unit,
  MIN(TRY_CAST(quantum AS DOUBLE)) AS quantum_min, MAX(TRY_CAST(quantum AS DOUBLE)) AS quantum_max,
  ANY_VALUE(name_tov) AS name_tov
FROM {src(p.sales)}
WHERE lower(group_lv1) IN ({", ".join(q(c.lower()) for c in p.categories)})
GROUP BY id_sku
"""
    _copy(con, sql2, out / "s1_sku_attr.csv")


def stores(con, p: Params, out: Path, promo_mode: str, periods: pd.DataFrame):
    sql = f"""
WITH {rows_cte(p, promo_mode=promo_mode)},
x AS (SELECT *, {block_sql(periods)} AS block, LEAST(1.0, GREATEST(0.0, depth)) AS depth_c FROM t1)
SELECT id_tt, fmt, block, cat, COUNT(*) AS rows_n, SUM(amt) AS revenue, SUM(units) AS units,
  SUM(GREATEST(avail, 0) * cost) AS stock_cost, SUM(wo * cost) AS wo_cost,
  SUM(sg * price * depth_c) AS green_disc, COUNT(*) FILTER (WHERE green) AS green_rows,
  COUNT(*) FILTER (WHERE avail > 0) AS rows_avail, COUNT(*) FILTER (WHERE stockout) AS stockout_rows
FROM x GROUP BY ALL
"""
    _copy(con, sql, out / "s1_stores.csv")


def panel(con, p: Params, out: Path, promo_mode: str, periods: pd.DataFrame, store_ids):
    ids = ", ".join(str(int(i)) for i in store_ids)
    path = Path(p.panel)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    sql = f"""
WITH {rows_cte(p, promo_mode=promo_mode, extra_where=f"id_tt IN ({ids})")}
SELECT d, {block_sql(periods)} AS block, dayofweek(d) AS dow, id_tt, fmt, id_sku, cat, subcat,
  price, cost, amt, s AS sales, sg AS sales_gp, units, supply, m AS morning_leftovers, e AS evening_leftovers,
  wo AS write_off, avail, bal_gap, has_neg, exp_raw, exp_days, exp_bucket, is_promo, pd AS promo_discount,
  p_full, green, depth, stockout
FROM t1
"""
    con.execute(f"COPY ({sql}) TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)")
    tmp.replace(path)


# ------------------------------------------------------------------ проходы по панели
def panel_checks(con, p: Params, out: Path):
    P = src(p.panel)
    dup = con.execute(f"""
SELECT (SELECT COUNT(*) FROM {P}) AS rows_n,
       (SELECT COUNT(*) FROM (SELECT DISTINCT d, id_tt, id_sku FROM {P})) AS distinct_keys,
       (SELECT COUNT(*) FROM {P} WHERE d IS NULL) AS null_date
""").df()
    dup.to_csv(out / "s1_panel_keys.csv", index=False)

    tol, eps = p.tol, p.eps
    sql = f"""
WITH x AS (
  SELECT cat, block, d, morning_leftovers AS m, write_off AS wo,
    LAG(evening_leftovers) OVER w AS e_prev, LAG(d) OVER w AS d_prev
  FROM {P} WINDOW w AS (PARTITION BY id_tt, id_sku ORDER BY d)
),
y AS (SELECT *, (d_prev IS NOT NULL AND date_diff('day', d_prev, d) = 1 AND m IS NOT NULL AND e_prev IS NOT NULL) AS nxt FROM x)
SELECT cat, block,
  COUNT(*) FILTER (WHERE nxt) AS pairs_next_day,
  COUNT(*) FILTER (WHERE nxt AND ABS(m - e_prev) <= {tol}) AS morning_eq_prev_evening,
  COUNT(*) FILTER (WHERE nxt AND m < e_prev - {tol}) AS morning_below_prev_evening,
  COUNT(*) FILTER (WHERE nxt AND m > e_prev + {tol}) AS morning_above_prev_evening,
  SUM(e_prev - m) FILTER (WHERE nxt AND m < e_prev - {tol}) AS units_gone_overnight,
  COUNT(*) FILTER (WHERE nxt AND e_prev > {eps}) AS carried_rows,
  SUM(e_prev) FILTER (WHERE nxt AND e_prev > {eps}) AS carried_units,
  COUNT(*) FILTER (WHERE nxt AND e_prev > {eps} AND wo > {eps}) AS carried_rows_with_wo_next_day,
  SUM(LEAST(GREATEST(wo, 0), e_prev)) FILTER (WHERE nxt AND e_prev > {eps}) AS carried_units_wo_next_day_cap
FROM y GROUP BY ALL
"""
    _copy(con, sql, out / "s1_carryover.csv")

    # наивная оценка упущенных продаж в дни дефицита: базовый уровень пары «магазин × товар» в блоке —
    # средние продажи в дни без дефицита и без зелёного ценника при наличии товара.
    sql = f"""
WITH base AS (
  SELECT id_tt, id_sku, block,
    AVG(units) FILTER (WHERE NOT stockout AND NOT green AND avail > 0) AS mu,
    COUNT(*) FILTER (WHERE NOT stockout AND NOT green AND avail > 0) AS n_base
  FROM {P} GROUP BY ALL
),
x AS (
  SELECT t.*, b.mu, b.n_base,
    CASE WHEN t.stockout AND b.n_base >= {p.min_base_days} THEN GREATEST(b.mu - t.units, 0) END AS lost
  FROM {P} t JOIN base b ON t.id_tt = b.id_tt AND t.id_sku = b.id_sku AND t.block = b.block
)
SELECT id_tt, fmt, cat, block,
  SUM(amt) AS revenue, COUNT(*) FILTER (WHERE avail > 0) AS rows_avail,
  COUNT(*) FILTER (WHERE stockout) AS stockout_rows,
  COUNT(*) FILTER (WHERE stockout AND n_base >= {p.min_base_days}) AS stockout_rows_with_base,
  SUM(amt) FILTER (WHERE stockout) AS stockout_revenue,
  SUM(lost) AS lost_units,
  SUM(lost * price) AS lost_revenue,
  SUM(lost * (price - cost)) AS lost_margin
FROM x GROUP BY ALL
"""
    _copy(con, sql, out / "s1_deficit_store.csv")


# ------------------------------------------------------------------ дополнительные проверки
def dups(con, p: Params, out: Path):
    """Повторы ключа «дата × магазин × товар» в панели: сколько их, полные ли это копии, какие поля различаются."""
    P = src(p.panel)
    fields = ["price", "cost", "amt", "sales", "sales_gp", "supply", "morning_leftovers", "evening_leftovers", "write_off", "is_promo"]
    rowhash = "md5(concat_ws('|', " + ", ".join(f"COALESCE(CAST({f} AS VARCHAR), 'NA')" for f in fields) + "))"
    diff = ",\n    ".join(f"COUNT(DISTINCT {f}) > 1 AS diff_{f}" for f in fields)
    sql = f"""
WITH k AS (
  SELECT d, id_tt, id_sku, ANY_VALUE(cat) AS cat, COUNT(*) AS n, COUNT(DISTINCT {rowhash}) AS n_distinct,
    SUM(amt) AS amt_sum, SUM(write_off * cost) AS wo_cost_sum, SUM(units) AS units_sum,
    {diff}
  FROM {P} GROUP BY d, id_tt, id_sku HAVING COUNT(*) > 1
)
SELECT cat, COUNT(*) AS dup_keys, SUM(n) AS rows_in_dup_keys, SUM(n - 1) AS extra_rows,
  COUNT(*) FILTER (WHERE n_distinct = 1) AS exact_copy_keys,
  SUM(amt_sum - amt_sum / n) AS extra_revenue_if_copies, SUM(wo_cost_sum - wo_cost_sum / n) AS extra_wo_cost_if_copies,
  approx_count_distinct(id_tt) AS n_stores, approx_count_distinct(id_sku) AS n_sku, COUNT(DISTINCT d) AS n_dates,
  {", ".join(f"COUNT(*) FILTER (WHERE diff_{f}) AS keys_diff_{f}" for f in fields)}
FROM k GROUP BY cat
"""
    _copy(con, sql, out / "s1_dups.csv")
    sql = f"""
WITH k AS (SELECT d, id_tt, id_sku FROM {P} GROUP BY d, id_tt, id_sku HAVING COUNT(*) > 1 ORDER BY md5(CAST(id_tt AS VARCHAR) || CAST(id_sku AS VARCHAR) || CAST(d AS VARCHAR)) LIMIT 15)
SELECT t.d, t.id_tt, t.id_sku, t.cat, t.fmt, t.price, t.cost, t.amt, t.sales, t.sales_gp, t.supply,
  t.morning_leftovers, t.evening_leftovers, t.write_off, t.is_promo, t.exp_raw
FROM {P} t JOIN k ON t.d = k.d AND t.id_tt = k.id_tt AND t.id_sku = k.id_sku
ORDER BY t.id_tt, t.id_sku, t.d
"""
    _copy(con, sql, out / "s1_dups_examples.csv")
    sql = f"""
SELECT d, COUNT(*) AS rows_n, COUNT(*) - COUNT(DISTINCT id_tt * 1000000000 + id_sku) AS extra_rows
FROM {P} GROUP BY d ORDER BY d
"""
    _copy(con, sql, out / "s1_dups_by_date.csv")


def price_ratio(con, p: Params, out: Path):
    """Распределение отношения выручки к «количество × retail_price» в строках без зелёных продаж:
    по наличию бонусной карты и промо. Показывает, является ли retail_price фактической ценой продажи."""
    sql = f"""
WITH {rows_cte(p)}
SELECT cat, is_promo, has_card,
  CASE WHEN amt / (s * price) < 0 THEN -0.01 WHEN amt / (s * price) > 2 THEN 2.01
       ELSE ROUND(amt / (s * price), 2) END AS ratio_bin,
  COUNT(*) AS rows_n, SUM(amt) AS revenue, SUM(s * price) AS revenue_at_shelf_price,
  approx_quantile(pd, 0.5) AS pd_median
FROM t1 WHERE NOT green AND s > 0 AND price > 0
GROUP BY ALL
"""
    _copy(con, sql, out / "s1_price_ratio.csv")
