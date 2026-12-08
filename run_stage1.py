"""Этап 1 НИР: подготовка данных и оценка потерь (списания, скидки, дефицит).

Пример:
    python run_stage1.py --sales sales_2026.parquet --out results_stage1_2026 --panel data/panel_2026.parquet

Для другого года меняются только пути:
    python run_stage1.py --sales sales_2025.parquet --out results_stage1_2025 --panel data/panel_2025.parquet

Подробности и обоснование параметров: stage1/README.md.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from stage1 import post, steps
from stage1.common import DEFAULT_CATEGORIES, DEFAULT_FORMATS, DEFAULT_TYPE_TT, Params, Step, connect, save_meta

ALL_STEPS = ["clean", "dates", "screen", "promo", "aggregate", "depth", "sku", "stores", "panel", "panel_checks", "dups", "price", "report"]


def parse():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--sales", required=True, help="исходный файл продаж (parquet)")
    a.add_argument("--out", required=True, help="папка результатов этапа 1")
    a.add_argument("--panel", default=None, help="куда записать панель (по умолчанию <out>/panel.parquet)")
    a.add_argument("--scope-file", default=None, help="папка очищенной выборки области анализа (по умолчанию <out>/scope_clean)")
    a.add_argument("--clean-chunks", type=int, default=8, help="на сколько групп магазинов делить удаление повторов")
    a.add_argument("--categories", default=";".join(DEFAULT_CATEGORIES), help="категории через «;»")
    a.add_argument("--formats", default=",".join(DEFAULT_FORMATS), help="форматы точек через запятую")
    a.add_argument("--type-tt", default=DEFAULT_TYPE_TT)
    a.add_argument("--stores", type=int, default=500, help="размер выборки магазинов для панели (0 = все)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--promo-mode", default="auto", choices=["auto", "fraction", "percent", "none"])
    a.add_argument("--tol", type=float, default=0.01, help="допуск баланса остатков, ед. товара")
    a.add_argument("--boot", type=int, default=500)
    a.add_argument("--dict-expiry"); a.add_argument("--dict-unit"); a.add_argument("--dict-quantum")
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--memory-limit", default="6GB")
    a.add_argument("--temp-dir", default=None)
    a.add_argument("--steps", default=",".join(ALL_STEPS), help="какие шаги выполнить")
    a.add_argument("--force", action="store_true", help="пересчитать готовые шаги")
    return a.parse_args()


def main():
    a = parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    p = Params(sales=a.sales, out=str(out), panel=a.panel or str(out / "panel.parquet"),
               scope_file=a.scope_file or str(out / "scope_clean"), clean_chunks=a.clean_chunks,
               categories=[c.strip() for c in a.categories.split(";") if c.strip()],
               formats=[f.strip() for f in a.formats.split(",") if f.strip()], type_tt=a.type_tt,
               stores=a.stores, seed=a.seed, tol=a.tol, promo_mode=a.promo_mode, boot=a.boot,
               dict_expiry=a.dict_expiry, dict_unit=a.dict_unit, dict_quantum=a.dict_quantum,
               threads=a.threads, memory_limit=a.memory_limit, temp_dir=a.temp_dir)
    if not Path(p.sales).exists():
        sys.exit(f"Не найден файл продаж: {p.sales}")
    want = set(a.steps.split(","))
    logf = out / "log_stage1.txt"

    def log(msg):
        print(msg, flush=True)
        with open(logf, "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n")

    con = connect(p)
    step = Step(out, a.force, log)
    log(f"Этап 1: {p.sales} → {out}")

    if "clean" in want:
        sc = Path(p.scope_file)
        if a.force and sc.is_dir():
            for f in sc.glob("part_*"):
                f.unlink()
        done_parts = len(list(sc.glob("part_*.parquet"))) if sc.is_dir() else 0
        if done_parts < p.clean_chunks:
            log(f"— Удаление повторов ключа → {p.scope_file} ({p.clean_chunks} частей, готово {done_parts})"); t0 = time.time()
            steps.clean(con, p, out, log)
            log(f"  готово за {time.time() - t0:.0f} с")
        else:
            log("— Очищенная выборка: уже есть, пропускаю")
    sc = Path(p.scope_file)
    if not (sc.is_dir() and len(list(sc.glob("part_*.parquet"))) >= p.clean_chunks):
        sys.exit("Очищенная выборка не готова: запустите шаг clean (он входит в набор шагов по умолчанию).")

    if "dates" in want:
        step("Даты и блоки", ["s1_dates.csv"], lambda: steps.dates(con, p, out))
    periods = post.detect_blocks(pd.read_csv(out / "s1_dates.csv"))
    periods.to_csv(out / "s1_periods.csv", index=False)
    log("  блоки дат: " + "; ".join(f"{r.block}: {r.start}…{r.end} ({r.n_days} дн.)" for r in periods.itertuples()))

    if "screen" in want:
        step("Скрининг категорий и форматов", ["s1_screen_raw.csv"], lambda: steps.screen(con, p, out))
    cats, fmts, missing = post.screen_tables(pd.read_csv(out / "s1_screen_raw.csv", dtype={"fmt": str}), p.categories, p.formats, p.type_tt)
    cats.to_csv(out / "s1_screen_categories.csv", index=False); fmts.to_csv(out / "s1_screen_formats.csv", index=False)
    if missing:
        log(f"  ВНИМАНИЕ: в данных нет категорий {missing}. Проверьте написание в s1_screen_categories.csv")

    if "promo" in want:
        step("Проверка promo_discount", ["s1_promo_fit.csv"], lambda: steps.promo_fit(con, p, out))
    mode, why = post.choose_promo_mode(pd.read_csv(out / "s1_promo_fit.csv"), p.promo_mode)
    log(f"  promo_discount: {why}")

    if "aggregate" in want:
        step("Качество и потери по всем магазинам области", ["s1_agg.csv"], lambda: steps.aggregate(con, p, out, mode, periods))
    if "depth" in want:
        step("Глубина зелёной скидки", ["s1_depth_hist.csv"], lambda: steps.depth(con, p, out, mode))
    if "sku" in want:
        step("Товары: срок годности, единица, квант", ["s1_sku_raw.csv", "s1_sku_attr.csv"], lambda: steps.sku(con, p, out))
    if "stores" in want:
        step("Показатели по магазинам", ["s1_stores.csv"], lambda: steps.stores(con, p, out, mode, periods))

    stores = pd.read_csv(out / "s1_stores.csv", dtype={"fmt": str})
    samp = post.sample_stores(stores, p.stores, p.seed)
    samp.to_csv(out / "s1_sample_stores.csv", index=False)
    ids = samp.loc[samp["in_sample"], "id_tt"].tolist()
    if "panel" in want:
        if a.force or not Path(p.panel).exists():
            log(f"— Панель для {len(ids)} магазинов → {p.panel}"); t0 = time.time()
            steps.panel(con, p, out, mode, periods, ids)
            log(f"  готово за {time.time() - t0:.0f} с")
        else:
            log("— Панель: уже есть, пропускаю")
    if "panel_checks" in want:
        step("Проверки панели и наивная оценка дефицита", ["s1_panel_keys.csv", "s1_carryover.csv", "s1_deficit_store.csv"],
             lambda: steps.panel_checks(con, p, out))

    if "dups" in want:
        step("Повторы ключа в панели", ["s1_dups.csv", "s1_dups_examples.csv", "s1_dups_by_date.csv"], lambda: steps.dups(con, p, out))
    if "price" in want:
        step("Выручка против количество × цена", ["s1_price_ratio.csv"], lambda: steps.price_ratio(con, p, out))

    if "report" in want:
        log("— Итоговые таблицы и отчёт")
        agg = pd.read_csv(out / "s1_agg.csv", dtype={"fmt": str})
        q = post.quality_table(agg, p.tol_grid, p.tol); q.to_csv(out / "s1_quality.csv", index=False)
        L = {"all": post.loss_table(agg, None), "category": post.loss_table(agg, ["cat"]),
             "format": post.loss_table(agg, ["fmt"]), "block": post.loss_table(agg, ["block"]),
             "month": post.loss_table(agg, ["month"]), "expiry": post.loss_table(agg, ["exp_bucket"]),
             "category_expiry": post.loss_table(agg, ["cat", "exp_bucket"])}
        for k, v in L.items():
            v.to_csv(out / f"s1_losses_{k}.csv", index=False)
        sd = post.store_distribution(stores); sd.to_csv(out / "s1_store_distribution.csv", index=False)
        comp = samp.groupby(["fmt", "in_sample"]).size().unstack(fill_value=0)
        comp.columns = ["не в выборке" if not c else "в выборке" for c in comp.columns]
        comp = comp.reset_index(); comp.to_csv(out / "s1_sample_composition.csv", index=False)
        sk, sku_full = post.sku_check(pd.read_csv(out / "s1_sku_raw.csv"), pd.read_csv(out / "s1_sku_attr.csv"),
                                      p.dict_expiry, p.dict_unit, p.dict_quantum)
        sk.to_csv(out / "s1_sku_checks.csv", index=False); sku_full.to_csv(out / "s1_sku.csv", index=False)
        sections = [
            ("Параметры запуска", f"Файл: `{p.sales}`. Категории: {p.categories}. Форматы: {p.formats} ({p.type_tt}). "
                                  f"Выборка магазинов для панели: {len(ids)} из {len(samp)}, seed={p.seed}. "
                                  f"promo_discount: {why}. Допуск баланса: {p.tol} ед.\n"),
            ("Блоки дат", periods),
            ("Скрининг категорий (все магазины и форматы)", cats),
            ("Скрининг форматов", fmts),
            ("Проверка promo_discount", pd.read_csv(out / "s1_promo_fit.csv")),
            ("Качество данных (доли строк)", q),
            ("Товары: постоянство полей и сверка со справочниками", sk),
            ("Потери: итог", L["all"]), ("Потери по категориям", L["category"]), ("Потери по форматам", L["format"]),
            ("Потери по блокам дат", L["block"]), ("Потери по корзинам срока годности", L["expiry"]),
            ("Распределение показателей по магазинам", sd), ("Состав выборки магазинов", comp),
        ]
        if (out / "s1_panel_keys.csv").exists():
            dfs = pd.read_csv(out / "s1_deficit_store.csv", dtype={"fmt": str})
            ds = post.deficit_summary(dfs, p.boot, p.seed); ds.to_csv(out / "s1_deficit_naive.csv", index=False)
            co = post.carryover_summary(pd.read_csv(out / "s1_carryover.csv")); co.to_csv(out / "s1_carryover_summary.csv", index=False)
            sections += [("Панель: ключи", pd.read_csv(out / "s1_panel_keys.csv")),
                         ("Перенос остатков между днями (панель)", co),
                         ("Дефицит: наивная оценка упущенной выручки (панель, уточняется на этапе 2)", ds)]
        if (out / "s1_dups.csv").exists():
            keys = pd.read_csv(out / "s1_panel_keys.csv").iloc[0]
            du = post.dups_summary(pd.read_csv(out / "s1_dups.csv"), int(keys["rows_n"]))
            du.to_csv(out / "s1_dups_summary.csv", index=False)
            sections.append(("Повторы ключа «дата × магазин × товар» (панель)", du))
        if (out / "s1_price_ratio.csv").exists():
            pr = post.price_ratio_summary(pd.read_csv(out / "s1_price_ratio.csv"))
            pr.to_csv(out / "s1_price_ratio_summary.csv", index=False)
            sections.append(("Выручка / (количество × retail_price), строки без зелёных продаж", pr))
        post.write_report(out, sections)
        save_meta(p, {"promo_mode_used": mode, "promo_mode_reason": why, "periods": periods.to_dict("records"),
                      "n_sample_stores": len(ids), "n_population_stores": int(len(samp))})
        log(f"Готово. Отчёт: {out / 'report_stage1.md'}")


if __name__ == "__main__":
    main()
