"""Проверка этапа 1 на синтетическом «сыром» файле продаж с известными значениями.

Файл строится в той же схеме, что sales_2026.parquet (даты строкой, tt_format строкой, is_promo логический,
promo_discount в процентах). Ожидаемые значения считаются независимо в pandas.
Запуск: python -m pytest -q tests/test_stage1.py  (нужен duckdb)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CATS = {1: "Кулинария", 2: "Молочная Продукция", 3: "Бакалея"}   # 3 — вне области анализа


def make_raw(seed=0):
    rng = np.random.default_rng(seed)
    dates = list(pd.date_range("2026-01-12", periods=6)) + list(pd.date_range("2026-02-09", periods=6))
    stores = {101: "2", 102: "2", 103: "12", 104: "22", 105: "4", 106: "2"}
    rows = []
    for tt, fmt in stores.items():
        for sku in (1, 2, 3):
            price, cost, exp = {1: (100.0, 60.0, 3.0), 2: (80.0, 50.0, 10.0), 3: (50.0, 20.0, 364635.0)}[sku]
            e_prev = 4.0
            for i, d in enumerate(dates):
                m = e_prev
                supply = 6.0 if i % 2 == 0 else 0.0
                avail = m + supply
                s = float(min(avail, rng.integers(1, 6)))
                sg = 2.0 if (sku == 1 and i % 3 == 2 and avail - s >= 2) else 0.0
                wo = 1.0 if (avail - s - sg) >= 1 and i % 4 == 3 else 0.0
                e = avail - s - sg - wo
                promo = (sku == 2 and i % 5 == 1)
                pdisc = 20.0 if promo else 0.0
                p_full = price * (1 - pdisc / 100)
                amt = s * p_full + sg * price * 0.6
                rows.append(dict(date=d.strftime("%Y-%m-%d"), id_tt=tt, tt_format=fmt, type_tt="торговая", id_sku=sku,
                                 name_tov=f"товар {sku}", group_lv1=CATS[sku], group_lv2="x", retail_price=price, sebest=cost,
                                 all_sales_amt=amt, sales=s, sales_gp=sg, supply=supply, morning_leftovers=m,
                                 evening_leftovers=e, write_off=wo, unit="шт", quantum=6.0, exp_date=exp,
                                 date_begin_promo="", date_end_promo="", promo_discount=pdisc, is_promo=promo,
                                 bonus_card="{}"))
                e_prev = e
    df = pd.DataFrame(rows)
    # испорченные строки: несходящийся баланс и отрицательный остаток
    df.loc[5, "evening_leftovers"] += 3.0
    df.loc[17, "evening_leftovers"] = -1.0
    # точные копии части промо-строк (как в реальных данных)
    dup = df[df.is_promo & (df.id_tt.isin([101, 103]))].copy()
    return pd.concat([df, dup], ignore_index=True)


def ref(df):
    """Независимый расчёт в pandas по определениям из README."""
    df = df.drop_duplicates(subset=["date", "id_tt", "id_sku"])
    sc = df[df.group_lv1.isin(["Кулинария", "Молочная Продукция"]) & df.tt_format.isin(["2", "12", "22"])].copy()
    sc["p_full"] = np.where(sc.is_promo, sc.retail_price * (1 - sc.promo_discount / 100), sc.retail_price)
    g = sc.sales_gp > 0
    depth = 1 - (sc.all_sales_amt - sc.sales * sc.p_full) / (sc.sales_gp * sc.retail_price)
    sc["green_disc"] = np.where(g, sc.sales_gp * sc.retail_price * depth.clip(0, 1), 0.0)
    sc["avail"] = sc.morning_leftovers + sc.supply
    sc["stockout"] = (sc.avail > 0) & (sc.evening_leftovers <= 0.001) & (sc.write_off <= 0.001) & (sc.sales + sc.sales_gp > 0)
    gap = sc.avail - sc.sales - sc.sales_gp - sc.write_off - sc.evening_leftovers
    return dict(rows=len(sc), wo_cost=(sc.write_off * sc.sebest).sum(), green_disc=sc.green_disc.sum(),
                revenue=sc.all_sales_amt.sum(), promo_disc=(sc.sales * (sc.retail_price - sc.p_full)).sum(),
                bal_ok=(gap.abs() <= 0.01).mean(), stockout=sc.stockout.sum(), stores=sc.id_tt.nunique())


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("s1")
    raw = make_raw()
    con = duckdb.connect()
    con.register("raw_df", raw)
    con.execute(f"COPY raw_df TO '{(tmp / 'sales.parquet').as_posix()}' (FORMAT PARQUET)")
    out = tmp / "res"
    cmd = [sys.executable, str(ROOT / "run_stage1.py"), "--sales", str(tmp / "sales.parquet"), "--out", str(out),
           "--stores", "3", "--boot", "50", "--threads", "1", "--memory-limit", "1GB"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return raw, out


def test_blocks_and_scope(run):
    raw, out = run
    per = pd.read_csv(out / "s1_periods.csv")
    assert list(per["n_days"]) == [6, 6]
    cats = pd.read_csv(out / "s1_screen_categories.csv")
    assert set(cats.loc[cats.selected, "cat"]) == {"Кулинария", "Молочная Продукция"}
    fm = pd.read_csv(out / "s1_screen_formats.csv", dtype={"fmt": str})
    assert not fm.loc[fm.fmt == "4", "selected"].any()


def test_promo_mode_detected(run):
    meta = json.loads((run[1] / "meta.json").read_text(encoding="utf-8"))
    assert meta["promo_mode_used"] == "percent"


def test_losses_match_reference(run):
    raw, out = run
    r = ref(raw)
    tot = pd.read_csv(out / "s1_losses_all.csv").iloc[0]
    assert tot["rows_n"] == r["rows"]
    assert np.isclose(tot["wo_cost"], r["wo_cost"])
    assert np.isclose(tot["green_disc"], r["green_disc"])
    assert np.isclose(tot["revenue"], r["revenue"])
    assert np.isclose(tot["promo_disc"], r["promo_disc"])
    assert tot["stockout_rows"] == r["stockout"]
    # глубина зелёной скидки в синтетике ровно 40%
    h = pd.read_csv(out / "s1_depth_hist.csv")
    assert abs((h["depth_bin"] * h["rows_n"]).sum() / h["rows_n"].sum() - 0.4) <= 0.05


def test_duplicates_removed(run):
    raw, out = run
    n_dup = raw.duplicated(subset=["date", "id_tt", "id_sku"]).sum()
    assert n_dup > 0
    tot = pd.read_csv(out / "s1_losses_all.csv").iloc[0]
    assert tot["removed_copies"] == n_dup
    assert tot["removed_copies_promo"] == n_dup
    assert tot["keys_with_different_versions"] == 0
    assert np.isclose(tot["promo_disc_realized_pct"], 0.2)    # промо-скидка 20% в синтетике


def test_quality(run):
    raw, out = run
    q = pd.read_csv(out / "s1_quality.csv").iloc[0]
    assert np.isclose(q["bal_ok@0.01"], ref(raw)["bal_ok"])
    assert q["neg_evening"] > 0
    assert np.isclose(q["rev_consistent"], 1.0)
    sk = pd.read_csv(out / "s1_sku_checks.csv").set_index("check")["value"]
    assert float(sk["share_sku_exp_constant"]) == 1.0


def test_sample_and_panel(run):
    raw, out = run
    s = pd.read_csv(out / "s1_sample_stores.csv")
    assert s["in_sample"].sum() == 3
    assert set(s["id_tt"]) == {101, 102, 103, 104, 106}          # формат 4 вне области
    panel = duckdb.sql(f"SELECT * FROM read_parquet('{(out / 'panel.parquet').as_posix()}')").df()
    assert set(panel["id_tt"]) == set(s.loc[s.in_sample, "id_tt"])
    keys = pd.read_csv(out / "s1_panel_keys.csv").iloc[0]
    assert keys["rows_n"] == keys["distinct_keys"]
    co = pd.read_csv(out / "s1_carryover_summary.csv").iloc[0]
    assert co["morning_eq_prev_evening"] > 0.9                  # утро = вечер прошлого дня по построению
    d = pd.read_csv(out / "s1_deficit_naive.csv")
    assert (d["lost_revenue"] >= 0).all()


def test_rerun_is_reproducible(run, tmp_path):
    raw, out = run
    a = pd.read_csv(out / "s1_sample_stores.csv")
    from stage1.post import sample_stores
    b = sample_stores(pd.read_csv(out / "s1_stores.csv"), 3, 0)
    assert list(a.loc[a.in_sample, "id_tt"]) == list(b.loc[b.in_sample, "id_tt"])


def test_extra_checks(run):
    raw, out = run
    du = pd.read_csv(out / "s1_dups_summary.csv")
    assert du["dup_keys"].fillna(0).sum() == 0                  # в синтетике повторов нет
    pr = pd.read_csv(out / "s1_price_ratio_summary.csv")
    assert np.isclose(pr.loc[pr.is_promo == 0, "ratio_ok_2pct"], 1.0).all()
