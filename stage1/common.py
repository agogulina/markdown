"""Общие части этапа 1: подключение DuckDB, очистка строк, вычисляемые поля.

Все параметры, влияющие на результат, собраны в Params и записываются в meta.json.
Обоснование каждого значения по умолчанию — в stage1/README.md (раздел «Параметры и их обоснование»).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


# Утверждённый в ТЗ состав категорий скоропорта. Сравнение идёт без учёта регистра,
# чтобы небольшие различия в написании между годами не ломали отбор.
DEFAULT_CATEGORIES = [
    "Овощи. Фрукты. Грибы. Зелень",
    "Кулинария",
    "Молочная Продукция",
    "Мясо. Птица. П/ф охл. Яйца",
]
DEFAULT_FORMATS = ["2", "12", "22"]
DEFAULT_TYPE_TT = "торговая"

# Корзины общего срока годности (дни): сутки-трое, неделя, две недели, месяц, квартал, дольше.
EXP_EDGES = [(1, 3), (4, 7), (8, 14), (15, 30), (31, 90), (91, 3649)]


@dataclass
class Params:
    sales: str
    out: str
    panel: str
    categories: list = field(default_factory=lambda: list(DEFAULT_CATEGORIES))
    formats: list = field(default_factory=lambda: list(DEFAULT_FORMATS))
    type_tt: str = DEFAULT_TYPE_TT
    scope_file: str | None = None  # папка с очищенной от повторов ключа выборкой области анализа (шаг clean)
    clean_chunks: int = 8          # на сколько групп магазинов делить удаление повторов (меньше памяти на шаг)
    stores: int = 500
    seed: int = 0
    eps: float = 0.001           # «ноль» для остатков и списаний: точность учёта весового товара 1 г
    tol: float = 0.01            # допуск баланса остатков в единицах товара (основной)
    tol_grid: tuple = (0.001, 0.01, 0.1)
    price_tol: float = 0.02      # допуск при проверке выручки = количество × цена
    exp_max: float = 3650        # срок годности ≥ 10 лет считается служебным значением
    min_base_days: int = 3       # минимум дней для базового уровня продаж пары (наивная оценка дефицита)
    promo_mode: str = "auto"     # auto | fraction | percent | none
    boot: int = 500
    dict_expiry: str | None = None
    dict_unit: str | None = None
    dict_quantum: str | None = None
    threads: int = 4
    memory_limit: str = "6GB"
    temp_dir: str | None = None


def q(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


def connect(p: Params):
    import duckdb

    con = duckdb.connect()
    con.execute(f"SET threads={int(p.threads)}")
    con.execute(f"SET memory_limit='{p.memory_limit}'")
    con.execute("SET preserve_insertion_order=false")
    tmp = p.temp_dir or str(Path(p.out) / "duckdb_tmp")
    Path(tmp).mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{Path(tmp).as_posix()}'")
    return con


def src(path: str) -> str:
    """Файл parquet или папка с частями parquet."""
    pth = Path(path)
    if pth.is_dir():
        return f"read_parquet('{(pth / '*.parquet').as_posix()}')"
    return f"read_parquet('{pth.as_posix()}')"


def exp_bucket_sql(col: str = "exp_days") -> str:
    parts = [f"WHEN {col} BETWEEN {a} AND {b} THEN '{i+1}_{a}-{b if b < 3649 else ''}'".replace("-'", "+'")
             for i, (a, b) in enumerate(EXP_EDGES)]
    return "CASE " + " ".join(parts) + " ELSE '0_нет' END"


def p_full_sql(mode: str) -> str:
    """Цена, по которой фактически продана единица «по полной цене» (sales).
    fraction: promo_discount — доля; percent: в процентах; none: retail_price уже цена продажи."""
    if mode == "fraction":
        return "CASE WHEN is_promo = 1 AND pd IS NOT NULL THEN price * (1 - pd) ELSE price END"
    if mode == "percent":
        return "CASE WHEN is_promo = 1 AND pd IS NOT NULL THEN price * (1 - pd / 100) ELSE price END"
    return "price"


def scope_where(p: Params) -> str:
    cats = ", ".join(q(c.lower()) for c in p.categories)
    fmts = ", ".join(q(f) for f in p.formats)
    return (f"lower(group_lv1) IN ({cats}) AND CAST(tt_format AS VARCHAR) IN ({fmts}) "
            f"AND CAST(type_tt AS VARCHAR) = {q(p.type_tt)}")


def rows_cte(p: Params, scope: bool = True, promo_mode: str = "none", extra_where: str = "") -> str:
    """CTE raw → t0 → t1: приведение типов и вычисляемые поля для каждой строки «магазин × товар × день».
    Потоки (продажи, поставка, списание) при пропуске считаются нулём: нет записи — нет движения.
    Остатки при пропуске остаются NULL, такие строки не участвуют в проверке баланса."""
    where = ["TRUE"]
    use_clean = scope and p.scope_file and Path(p.scope_file).is_dir() and any(Path(p.scope_file).glob('*.parquet'))
    source = src(p.scope_file) if use_clean else src(p.sales)
    copies = "n_copies, n_versions" if use_clean else "1 AS n_copies, 1 AS n_versions"
    if scope and not use_clean:
        where.append(scope_where(p))
    if extra_where:
        where.append(extra_where)
    e = p.eps
    return f"""
raw AS (
  SELECT
    TRY_CAST("date" AS DATE) AS d,
    id_tt, CAST(tt_format AS VARCHAR) AS fmt, CAST(type_tt AS VARCHAR) AS type_tt,
    id_sku, group_lv1 AS cat, group_lv2 AS subcat,
    TRY_CAST(retail_price AS DOUBLE) AS price,
    TRY_CAST(sebest AS DOUBLE) AS cost,
    COALESCE(TRY_CAST(all_sales_amt AS DOUBLE), 0) AS amt,
    COALESCE(TRY_CAST(sales AS DOUBLE), 0) AS s,
    COALESCE(TRY_CAST(sales_gp AS DOUBLE), 0) AS sg,
    COALESCE(TRY_CAST(supply AS DOUBLE), 0) AS supply,
    TRY_CAST(morning_leftovers AS DOUBLE) AS m,
    TRY_CAST(evening_leftovers AS DOUBLE) AS e,
    COALESCE(TRY_CAST(write_off AS DOUBLE), 0) AS wo,
    TRY_CAST(exp_date AS DOUBLE) AS exp_raw,
    TRY_CAST(promo_discount AS DOUBLE) AS pd,
    CASE WHEN lower(CAST(is_promo AS VARCHAR)) IN ('true','1','t') THEN 1 ELSE 0 END AS is_promo,
    (bonus_card IS NOT NULL AND length(trim(CAST(bonus_card AS VARCHAR), '{{}}[] ')) > 0) AS has_card,
    (retail_price IS NULL) AS null_price, (sebest IS NULL) AS null_cost,
    (sales IS NULL) AS null_s, (sales_gp IS NULL) AS null_sg,
    (morning_leftovers IS NULL) AS null_m, (evening_leftovers IS NULL) AS null_e,
    (exp_date IS NULL) AS null_exp, (supply IS NULL) AS null_supply, (write_off IS NULL) AS null_wo,
    {copies}
  FROM {source}
  WHERE {' AND '.join(where)}
),
t0 AS (
  SELECT *,
    s + sg AS units,
    m + supply AS avail,
    CASE WHEN exp_raw > 0 AND exp_raw < {p.exp_max} THEN exp_raw END AS exp_days,
    ({p_full_sql(promo_mode)}) AS p_full,
    (s < 0 OR sg < 0 OR supply < 0 OR COALESCE(m, 0) < 0 OR COALESCE(e, 0) < 0 OR wo < 0) AS has_neg,
    m + supply - (s + sg) - wo - e AS bal_gap
  FROM raw
),
t1 AS (
  SELECT *,
    {exp_bucket_sql()} AS exp_bucket,
    (sg > 0) AS green,
    CASE WHEN sg > 0 AND price > 0 THEN 1 - (amt - s * p_full) / (sg * price) END AS depth,
    (avail > 0 AND e <= {e} AND wo <= {e} AND units > 0) AS stockout
  FROM t0
)"""


class Step:
    """Кэширование шагов: если все файлы шага уже есть, шаг пропускается (флаг --force пересчитывает)."""

    def __init__(self, out: Path, force: bool, log):
        self.out, self.force, self.log = out, force, log

    def __call__(self, title, files, fn):
        paths = [self.out / f for f in files]
        if not self.force and all(x.exists() for x in paths):
            self.log(f"— {title}: уже готово, пропускаю")
            return
        self.log(f"— {title}...")
        t0 = time.time()
        fn()
        self.log(f"  готово за {time.time() - t0:.0f} с")


def save_meta(p: Params, extra: dict):
    import duckdb

    meta = asdict(p) | extra | {"duckdb_version": duckdb.__version__}
    (Path(p.out) / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
