"""Запуск исследования целиком: python run_study.py --source panel --panel panel_core.parquet

Этапы: A спрос с цензурированием, B поведение магазинов, C эталонная политика и разрыв,
D причинный эффект (пилот). Результаты — CSV и report.md в папке results/.
Для проверки логики без реальных данных: python run_study.py --source synthetic
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import ms_behavior as B
import ms_causal as D
import ms_demand as A
import ms_policy as C
from ms_common import prepare, time_split

SQL = """
COPY (
WITH stores AS (
  SELECT id_tt FROM (SELECT DISTINCT id_tt FROM read_parquet('{panel}')) ORDER BY hash(id_tt + {seed}) LIMIT {n}
),
p AS (
  SELECT d, block, dow, id_tt, tt_format, id_sku, group_lv1 AS cat, price, cost, units, sales_gp,
         COALESCE(morning_leftovers, 0) + COALESCE(supply, 0) AS avail,
         morning_leftovers AS m_left, evening_leftovers AS e_left, write_off, exp_days,
         is_promo, is_green, depth_est, balance_gap
  FROM read_parquet('{panel}')
  WHERE id_tt IN (SELECT id_tt FROM stores) AND block IN ({blocks})
),
w AS (
  SELECT *,
    LAG(units, 1) OVER win AS lag1_units,
    LAG(is_green, 1) OVER win AS lag1_green,
    LAG(units / NULLIF(avail, 0), 1) OVER win AS lag1_st,
    AVG(units) OVER win7 AS lag7_units,
    COUNT(units) OVER win7 AS lag7_obs,
    AVG(is_green) OVER win7 AS lag7_green,
    LEAD(write_off, 1) OVER win AS lead_wo,
    date_diff('day', MIN(d) OVER (PARTITION BY block), d) AS t_in_block
  FROM p
  WINDOW win AS (PARTITION BY id_tt, id_sku, block ORDER BY d),
         win7 AS (PARTITION BY id_tt, id_sku, block ORDER BY d ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING)
)
SELECT *, COALESCE(ABS(balance_gap) <= GREATEST(0.5, 0.02 * avail), FALSE) AS bal_ok
FROM w
WHERE exp_days BETWEEN 1 AND 30 AND avail > 0 AND price > 0 AND cost > 0
) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)
"""


def load_panel(panel, stores, seed, blocks, cache):
    import duckdb

    # имя кэша включает параметры выборки, чтобы старый кэш не подменял новую выборку
    cache = Path(cache)
    tag = f"s{stores}_seed{seed}_b{str(blocks).replace(',', '-')}"
    cache = cache.with_name(f"{cache.stem}_{tag}{cache.suffix}")
    con = duckdb.connect()  # соединение держим в переменной, пока читаем результат
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        print(f"Строю выборку из панели ({stores} магазинов)...", flush=True)
        con.execute(SQL.format(panel=Path(panel).as_posix(), seed=seed, n=stores,
                               blocks=blocks, out=cache.as_posix()))
    df = con.sql(f"SELECT * FROM read_parquet('{cache.as_posix()}')").df()
    con.close()
    return df


def fmt(df, nd=4):
    return df.to_string(index=False, float_format=lambda x: f"{x:.{nd}f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["panel", "synthetic"], default="panel")
    ap.add_argument("--panel", default="panel_core.parquet")
    ap.add_argument("--cache", default="data/analysis_sample.parquet")
    ap.add_argument("--out", default="results")
    ap.add_argument("--stores", type=int, default=200)
    ap.add_argument("--blocks", default="3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stages", default="ABCD")
    ap.add_argument("--max-train", type=int, default=300_000)
    ap.add_argument("--boot", type=int, default=100)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []

    def save(name, df, title, nd=4):
        df.to_csv(out / f"{name}.csv", index=False)
        report.append(f"## {title}\n\n```\n{fmt(df if len(df) <= 40 else df.head(40), nd)}\n```\n")
        shown = df if len(df) <= 20 else df.head(20)
        print(f"\n--- {title} ---\n{fmt(shown, nd)}" + ("\n... (полностью в CSV)" if len(df) > 20 else ""), flush=True)

    t0 = time.time()
    if a.source == "synthetic":
        from ms_synth import make_synthetic
        raw = make_synthetic(seed=a.seed)
    else:
        raw = load_panel(a.panel, a.stores, a.seed, a.blocks, a.cache)
    # сколько в данных отрицательных значений и строк с несходящимся балансом (до очистки)
    q = pd.DataFrame({"cat": raw["cat"], "units_neg": raw["units"] < 0, "e_left_neg": raw["e_left"] < 0,
                      "write_off_neg": raw["write_off"] < 0, "balance_bad": ~raw["bal_ok"].fillna(False).astype(bool),
                      "green": raw["is_green"].astype(bool)})
    q["any_neg"] = q["units_neg"] | q["e_left_neg"] | q["write_off_neg"]
    qs = pd.concat([q.drop(columns="cat").mean().to_frame("all").T,
                    q.groupby("cat").mean(numeric_only=True)]).reset_index(names="group")
    save("data_quality", qs, "0. Качество данных: доля строк с отрицательными значениями и несходящимся балансом")
    df = prepare(raw)
    tr_m, te_m = time_split(df)
    print(f"Строк: {len(df):,}; обучение {tr_m.sum():,}, проверка {te_m.sum():,}; "
          f"доля уценок {df['is_green'].mean():.3f}; доля дефицита {df['censored'].mean():.3f}")

    # ---- A. спрос
    train, test = df[tr_m], df[te_m]
    models = A.fit_all(train, a.seed, max_rows=a.max_train)
    save("A_demand_metrics", A.evaluate_demand(models, test), "A1. Прогноз спроса: сравнение способов (проверочный период)")
    save("A_censoring_recovery", A.censoring_recovery_test(train, test, a.seed),
         "A2. Тест на искусственном цензурировании (известная правда)")
    dhat, _ = A.crossfit_demand(df, tr_m, te_m, a.seed, max_rows=min(a.max_train, 200_000))
    df = B.add_state(df, np.where(np.isnan(dhat), df["lag7_units"].fillna(1.0), dhat))
    train, test = df[tr_m], df[te_m]

    # ---- B. поведение
    if "B" in a.stages:
        r = B.run_behavior(train, test, a.seed, a.max_train, a.boot)
        save("B_decision_metrics", r["metrics"], "B1. Модели решения об уценке (проверочный период)")
        save("B_style_test", r["style_test"], "B2. Тест H1: прирост AUC от стиля магазина (B4 − B3), бутстрап по магазинам")
        save("B_feature_importance", r["importance"], "B3. Важность признаков (падение AUC при перемешивании)")
        save("B_calibration", r["calibration"], "B4. Калибровка лучшей модели")
        th = r["thresholds"]
        save("B_store_thresholds", th, "B5. Неявные пороги магазинов (запас в днях спроса при вероятности уценки 50%)")
        if len(th):
            q = th["threshold_cov_days"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).to_frame("threshold_cov_days").reset_index()
            save("B_threshold_summary", q, "B6. Разброс порогов между магазинами")

    # ---- C. политика
    if "C" in a.stages:
        t_ok = test[test["use_lag"]]
        save("C_model_check", C.model_check(t_ok), "C1. Проверка модели продаж: прогноз против факта (строки без уценки)")
        h_data = C.estimate_h_by_bucket(df)
        save("C_h_by_bucket", h_data.rename("h_lower_bound").reset_index(), "C2. Нижняя оценка h по сроку годности")
        grid, extra = C.policy_grid(t_ok, h_data=h_data)
        save("C_policy_grid", grid, "C3. Политики по сценариям (проценты стоимости запаса)", 3)
        save("C_agreement", extra, "C4. Совпадение фактической и оптимальной политики")
        sr = C.store_regret(t_ok, lam=2.0, h=0.5)  # базовый сценарий; остальные см. C_policy_grid
        save("C_store_regret", sr, "C5. Разрыв по магазинам (lam=2, h=0.5)")

    # ---- D. причинный эффект
    if "D" in a.stages:
        effects, diag, est = D.estimate_effects(df, seed=a.seed)
        save("D_causal_estimates", effects, "D1. Эффект зелёного ценника: сравнение методов")
        save("D_diagnostics", diag, "D2. Диагностика инструмента")
        if "true_st1" in df.columns:
            print(f"\nИстинный эффект на sell_through (синтетика): {D.true_effect(est):.4f}")

    (out / "report.md").write_text("# Результаты исследования\n\n" + "\n".join(report), encoding="utf-8")
    print(f"\nГотово за {time.time() - t0:.0f} с. Результаты: {out}/")


if __name__ == "__main__":
    main()
