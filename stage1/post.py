"""Обработка результатов SQL-шагов в pandas: выбор параметров по данным, итоговые таблицы, отчёт report.md.
Функции работают с небольшими CSV и не требуют DuckDB, поэтому покрыты тестами напрямую."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

PERISHABLE_SHARE = 0.5     # категория скоропорта: ≥ 50% выручки от товаров со сроком годности ≤ 30 дней
GREEN_USED = 0.01          # зелёный ценник используется: ≥ 1% проданных единиц по зелёной цене
MIN_FORMAT_STORES = 50     # формат анализируется отдельно, если в нём не меньше 50 магазинов
PROMO_TOL = 0.02           # допуск при выборе гипотезы о promo_discount
PROMO_MIN_SHARE = 0.5      # гипотеза принимается, если ей соответствует ≥ 50% промо-строк


def detect_blocks(dates: pd.DataFrame) -> pd.DataFrame:
    """Блок — непрерывная серия дат: разрыв больше одного дня начинает новый блок."""
    d = pd.to_datetime(dates["d"]).sort_values().reset_index(drop=True)
    rows = dates.set_index(pd.to_datetime(dates["d"]))["rows_n"] if "rows_n" in dates else None
    blk = (d.diff().dt.days.fillna(1) > 1).cumsum() + 1
    res = []
    for b, g in d.groupby(blk):
        res.append({"block": int(b), "start": g.min().date().isoformat(), "end": g.max().date().isoformat(),
                    "n_days": int(len(g)), "calendar_days": int((g.max() - g.min()).days + 1),
                    "rows_n": int(rows.loc[g.values].sum()) if rows is not None else np.nan})
    return pd.DataFrame(res)


def choose_promo_mode(fit: pd.DataFrame, forced: str = "auto"):
    """Выбирает, как promo_discount входит в цену продажи, по доле промо-строк с выручкой = кол-во × цена."""
    if forced != "auto":
        return forced, f"задано вручную: {forced}"
    pr = fit[fit["rows_kind"] == "promo"]
    if pr.empty or pr["n"].iloc[0] == 0:
        return "none", "промо-строк без зелёных продаж нет; цена продажи = retail_price"
    r = pr.iloc[0]
    shares = {h: float(r[f"{h}@{PROMO_TOL}"]) for h in ("fraction", "percent", "none")}
    best = max(shares, key=shares.get)
    txt = ", ".join(f"{h}: {v:.1%}" for h, v in shares.items())
    if shares[best] < PROMO_MIN_SHARE:
        return "none", f"ни одна гипотеза не объясняет ≥ {PROMO_MIN_SHARE:.0%} промо-строк ({txt}); принято none"
    return best, f"доли промо-строк, где выручка = кол-во × цена с допуском {PROMO_TOL:.0%}: {txt}; выбрано {best}"


def screen_tables(raw: pd.DataFrame, categories, formats, type_tt):
    cat = raw[raw["level"] == "category"].copy()
    cat["green_share_units"] = cat["green_units"] / cat["units"]
    cat["wo_cost_to_revenue"] = cat["wo_cost"] / cat["revenue"]
    cat["share_revenue_exp_le30"] = cat["revenue_exp_le30"] / cat["revenue_exp_known"]
    cat["perishable"] = cat["share_revenue_exp_le30"] >= PERISHABLE_SHARE
    cat["green_used"] = cat["green_share_units"] >= GREEN_USED
    cand = cat[cat["perishable"] & cat["green_used"]].sort_values("revenue", ascending=False)
    cat["rank_among_perishable"] = cat["cat"].map({c: i + 1 for i, c in enumerate(cand["cat"])})
    low = {c.lower() for c in categories}
    cat["selected"] = cat["cat"].fillna("").str.lower().isin(low)
    cat = cat.sort_values("revenue", ascending=False)
    fmt = raw[raw["level"] == "format"].copy()
    fmt["green_share_units"] = fmt["green_units"] / fmt["units"]
    fmt["wo_cost_to_revenue"] = fmt["wo_cost"] / fmt["revenue"]
    fmt["rule_ok"] = (fmt["type_tt"] == type_tt) & (fmt["green_share_units"] >= GREEN_USED) & (fmt["n_stores"] >= MIN_FORMAT_STORES)
    fmt["selected"] = fmt["fmt"].astype(str).isin([str(f) for f in formats]) & (fmt["type_tt"] == type_tt)
    fmt = fmt.sort_values("rows_n", ascending=False)
    keep_c = ["cat", "rows_n", "n_stores", "n_sku", "revenue", "green_share_units", "wo_cost_to_revenue",
              "share_revenue_exp_le30", "perishable", "green_used", "rank_among_perishable", "selected"]
    keep_f = ["fmt", "type_tt", "rows_n", "n_stores", "revenue", "green_share_units", "wo_cost_to_revenue", "rule_ok", "selected"]
    missing = sorted(low - set(cat["cat"].fillna("").str.lower()))
    return cat[keep_c], fmt[keep_f], missing


def sample_stores(stores: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Случайная, но воспроизводимая выборка: порядок по md5(«seed:id_tt»). md5 не зависит от версии
    программ и года данных, поэтому магазин, попавший в выборку 2026, попадёт и в выборку 2025, если он там есть."""
    st = stores.groupby("id_tt", as_index=False).agg(fmt=("fmt", "first"), revenue=("revenue", "sum"))
    st["key"] = st["id_tt"].map(lambda i: hashlib.md5(f"{seed}:{int(i)}".encode()).hexdigest())
    st = st.sort_values("key")
    st["in_sample"] = False
    if n and n > 0:
        st.loc[st.index[:n], "in_sample"] = True
    else:
        st["in_sample"] = True
    return st.drop(columns="key")


def _ratio(a, b):
    return np.where(b != 0, a / np.where(b != 0, b, 1), np.nan)


QUALITY_FIELDS = {
    "null_price": "пропуск retail_price", "null_cost": "пропуск sebest", "null_sales": "пропуск sales",
    "null_sales_gp": "пропуск sales_gp", "null_supply": "пропуск supply", "null_write_off": "пропуск write_off",
    "null_morning": "пропуск morning_leftovers", "null_evening": "пропуск evening_leftovers",
    "null_exp": "пропуск exp_date", "exp_service_value": "exp_date ≥ 10 лет (служебное значение)",
    "neg_sales": "sales < 0", "neg_sales_gp": "sales_gp < 0", "neg_supply": "supply < 0",
    "neg_morning": "morning_leftovers < 0", "neg_evening": "evening_leftovers < 0", "neg_write_off": "write_off < 0",
    "neg_amt": "all_sales_amt < 0", "any_neg": "хотя бы одно отрицательное значение",
    "price_le0": "retail_price ≤ 0", "cost_gt_price": "sebest > retail_price",
}


def quality_table(agg: pd.DataFrame, tol_grid, tol) -> pd.DataFrame:
    def one(g, name):
        n = g["rows_n"].sum()
        row = {"group": name, "rows_n": n}
        for k in QUALITY_FIELDS:
            row[k] = g[k].sum() / n
        ev = g["bal_evaluable"].sum()
        for t in tol_grid:
            row[f"bal_ok@{t}"] = g[f"bal_ok@{t}"].sum() / ev if ev else np.nan
        row["bal_ok_rel1pct"] = g["bal_ok_rel1pct"].sum() / ev if ev else np.nan
        row["rev_consistent"] = g["rev_consistent"].sum() / g["rev_evaluable"].sum() if g["rev_evaluable"].sum() else np.nan
        row["green_depth_out_of_0_1"] = g["green_depth_out"].sum() / g["green_rows"].sum() if g["green_rows"].sum() else np.nan
        row["flagged_rows"] = g["flagged_rows"].sum() / n
        if "removed_copies" in g:
            rc = g["removed_copies"].sum()
            row["removed_copies_share"] = rc / (n + rc)
            row["removed_copies_promo_share"] = g["removed_copies_promo"].sum() / rc if rc else np.nan
            row["keys_with_different_versions"] = g["keys_with_different_versions"].sum() / n
        return row
    res = [one(agg, "Все категории")] + [one(g, c) for c, g in agg.groupby("cat")]
    return pd.DataFrame(res)


LOSS_SUMS = ["rows_n", "revenue", "revenue_at_shelf_price", "cogs", "stock_cost", "stock_retail", "wo_units", "wo_cost",
             "wo_retail", "green_rows", "sales_gp", "green_disc", "green_disc_accounting", "green_revenue", "green_cogs",
             "green_units_below_cost", "promo_disc", "rows_avail", "stockout_rows", "stockout_revenue",
             "flagged_wo_cost", "flagged_green_disc", "units", "removed_copies", "removed_copies_promo",
             "keys_with_different_versions", "promo_disc_realized", "promo_shelf_value", "regular_price_gap",
             "regular_shelf_value", "promo_rows"]


def loss_table(agg: pd.DataFrame, by) -> pd.DataFrame:
    if by is None:
        g = agg[LOSS_SUMS].sum().to_frame().T
        g.insert(0, "group", "Все")
    else:
        g = agg.groupby(by, as_index=False)[LOSS_SUMS].sum()
    g["wo_cost_pct_revenue"] = _ratio(g["wo_cost"], g["revenue"])
    g["wo_cost_pct_stock_cost"] = _ratio(g["wo_cost"], g["stock_cost"])
    g["green_disc_pct_revenue"] = _ratio(g["green_disc"], g["revenue"])
    g["green_share_rows"] = _ratio(g["green_rows"], g["rows_n"])
    g["green_share_units"] = _ratio(g["sales_gp"], g["units"])
    g["green_margin"] = g["green_revenue"] - g["green_cogs"]
    g["green_units_below_cost_share"] = _ratio(g["green_units_below_cost"], g["sales_gp"])
    g["promo_disc_pct_revenue"] = _ratio(g["promo_disc"], g["revenue"])
    g["stockout_share_rows_avail"] = _ratio(g["stockout_rows"], g["rows_avail"])
    g["stockout_revenue_share"] = _ratio(g["stockout_revenue"], g["revenue"])
    g["flagged_share_wo_cost"] = _ratio(g["flagged_wo_cost"], g["wo_cost"])
    g["flagged_share_green_disc"] = _ratio(g["flagged_green_disc"], g["green_disc"])
    g["green_disc_accounting_vs_robust"] = _ratio(g["green_disc_accounting"], g["green_disc"])
    g["promo_disc_realized_pct"] = _ratio(g["promo_disc_realized"], g["promo_shelf_value"])
    g["regular_price_gap_pct"] = _ratio(g["regular_price_gap"], g["regular_shelf_value"])
    g["removed_copies_share"] = _ratio(g["removed_copies"], g["rows_n"] + g["removed_copies"])
    return g


def store_distribution(stores: pd.DataFrame) -> pd.DataFrame:
    s = stores.groupby(["id_tt", "fmt"], as_index=False)[["revenue", "stock_cost", "wo_cost", "green_disc",
                                                          "rows_avail", "stockout_rows", "green_rows", "rows_n"]].sum()
    s["wo_cost_pct_revenue"] = _ratio(s["wo_cost"], s["revenue"])
    s["green_disc_pct_revenue"] = _ratio(s["green_disc"], s["revenue"])
    s["green_share_rows"] = _ratio(s["green_rows"], s["rows_n"])
    s["stockout_share"] = _ratio(s["stockout_rows"], s["rows_avail"])
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    out = []
    for name, g in [("все", s)] + [(f"формат {f}", g) for f, g in s.groupby("fmt")]:
        for m in ["wo_cost_pct_revenue", "green_disc_pct_revenue", "green_share_rows", "stockout_share"]:
            v = g[m].replace([np.inf, -np.inf], np.nan).dropna()
            out.append({"group": name, "metric": m, "n_stores": len(v),
                        **{f"p{int(x*100)}": v.quantile(x) for x in qs}})
    return pd.DataFrame(out)


def deficit_summary(dfs: pd.DataFrame, boot: int, seed: int) -> pd.DataFrame:
    """Наивная оценка упущенной выручки по выборке магазинов с бутстрап-интервалом по магазинам."""
    rng = np.random.default_rng(seed)
    cols = ["revenue", "lost_revenue", "lost_margin", "stockout_rows", "stockout_rows_with_base", "rows_avail"]
    res = []
    for name, g in [("Все категории", dfs)] + list(dfs.groupby("cat")):
        st = g.groupby("id_tt")[cols].sum()
        tot = st.sum()
        share = tot["lost_revenue"] / tot["revenue"] if tot["revenue"] else np.nan
        bs = []
        if boot and len(st) > 1:
            a = st[["lost_revenue", "revenue"]].to_numpy()
            for _ in range(boot):
                idx = rng.integers(0, len(st), len(st))
                s = a[idx].sum(axis=0)
                bs.append(s[0] / s[1] if s[1] else np.nan)
        res.append({"group": name, "n_stores": len(st), **tot.to_dict(),
                    "lost_revenue_pct_revenue": share,
                    "ci_low": np.nanpercentile(bs, 2.5) if bs else np.nan,
                    "ci_high": np.nanpercentile(bs, 97.5) if bs else np.nan,
                    "stockout_share_rows_avail": tot["stockout_rows"] / tot["rows_avail"] if tot["rows_avail"] else np.nan,
                    "stockout_with_base_share": tot["stockout_rows_with_base"] / tot["stockout_rows"] if tot["stockout_rows"] else np.nan})
    return pd.DataFrame(res)


def carryover_summary(co: pd.DataFrame) -> pd.DataFrame:
    res = []
    for name, g in [("Все категории", co)] + list(co.groupby("cat")):
        s = g.drop(columns=["cat", "block"]).sum()
        n = s["pairs_next_day"]
        res.append({"group": name, "pairs_next_day": n,
                    "morning_eq_prev_evening": s["morning_eq_prev_evening"] / n if n else np.nan,
                    "morning_below_prev_evening": s["morning_below_prev_evening"] / n if n else np.nan,
                    "morning_above_prev_evening": s["morning_above_prev_evening"] / n if n else np.nan,
                    "carried_rows": s["carried_rows"],
                    "share_carried_with_wo_next_day": s["carried_rows_with_wo_next_day"] / s["carried_rows"] if s["carried_rows"] else np.nan,
                    "wo_next_day_to_carried_units_cap": s["carried_units_wo_next_day_cap"] / s["carried_units"] if s["carried_units"] else np.nan,
                    "units_gone_overnight_to_carried": s["units_gone_overnight"] / s["carried_units"] if s["carried_units"] else np.nan})
    return pd.DataFrame(res)


def _read_dict(path, value_col):
    if not path:
        return None
    p = Path(path)
    d = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    d = d.rename(columns={"sku_id": "id_sku"})
    return d[["id_sku", value_col]]


def sku_check(raw: pd.DataFrame, attr: pd.DataFrame, dict_expiry=None, dict_unit=None, dict_quantum=None):
    s = raw.merge(attr, on="id_sku", how="left")
    summ = {
        "n_sku": len(s),
        "share_sku_exp_constant": float((s["n_exp_values"] <= 1).mean()),
        "share_rows_sku_exp_constant": float(s.loc[s["n_exp_values"] <= 1, "rows_n"].sum() / s["rows_n"].sum()),
        "share_sku_unit_constant": float((s["n_units"] <= 1).mean()),
        "share_sku_quantum_constant": float((s["quantum_min"] == s["quantum_max"]).mean()),
    }
    de = _read_dict(dict_expiry, "expiry_days")
    if de is not None:
        m = s.merge(de, on="id_sku", how="left")
        has = m["expiry_days"].notna()
        summ["dict_expiry_coverage"] = float(has.mean())
        summ["dict_expiry_match_sales"] = float(((m["expiry_days"] == m["exp_min"]) | (m["expiry_days"] == m["exp_max"]))[has].mean())
    du = _read_dict(dict_unit, "unit")
    if du is not None:
        du = du.rename(columns={"unit": "unit_dict"})
        m = s.merge(du, on="id_sku", how="left")
        has = m["unit_dict"].notna()
        summ["dict_unit_coverage"] = float(has.mean())
        summ["dict_unit_match_sales"] = float((m["unit_dict"].astype(str).str.lower() == m["unit"].astype(str).str.lower())[has].mean())
    dq = _read_dict(dict_quantum, "quantum")
    if dq is not None:
        dq = dq.groupby("id_sku", as_index=False)["quantum"].agg(lambda v: v.mode().iloc[0]).rename(columns={"quantum": "quantum_dict"})
        m = s.merge(dq, on="id_sku", how="left")
        has = m["quantum_dict"].notna()
        summ["dict_quantum_coverage"] = float(has.mean())
        summ["dict_quantum_match_sales"] = float(((m["quantum_dict"] >= m["quantum_min"] - 1e-9) & (m["quantum_dict"] <= m["quantum_max"] + 1e-9))[has].mean())
    return pd.DataFrame([summ]).T.reset_index().rename(columns={"index": "check", 0: "value"}), s


# ------------------------------------------------------------------ отчёт
def _md(df: pd.DataFrame, floatfmt=4) -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:,.{floatfmt}f}".replace(",", " "))
    return "```\n" + d.to_string(index=False) + "\n```\n"


def write_report(out: Path, sections: list[tuple[str, pd.DataFrame | str]]):
    lines = ["# Этап 1. Подготовка данных и оценка потерь: результаты\n"]
    for title, obj in sections:
        lines.append(f"## {title}\n")
        lines.append(obj if isinstance(obj, str) else _md(obj))
    (out / "report_stage1.md").write_text("\n".join(lines), encoding="utf-8")


def dups_summary(d: pd.DataFrame, panel_rows: int) -> pd.DataFrame:
    if d.empty:
        return pd.DataFrame([{"group": "Все категории", "dup_keys": 0, "extra_rows_share_panel": 0.0}])
    res = []
    for name, g in [("Все категории", d)] + list(d.groupby("cat")):
        s = g.drop(columns=["cat"]).sum(numeric_only=True)
        r = {"group": name, "dup_keys": s["dup_keys"], "extra_rows": s["extra_rows"],
             "extra_rows_share_panel": s["extra_rows"] / panel_rows if panel_rows else np.nan,
             "exact_copy_share": s["exact_copy_keys"] / s["dup_keys"] if s["dup_keys"] else np.nan,
             "extra_revenue_if_copies": s["extra_revenue_if_copies"], "extra_wo_cost_if_copies": s["extra_wo_cost_if_copies"]}
        for c in [c for c in g.columns if c.startswith("keys_diff_")]:
            r[c.replace("keys_diff_", "differs_")] = s[c] / s["dup_keys"] if s["dup_keys"] else np.nan
        res.append(r)
    return pd.DataFrame(res)


def price_ratio_summary(h: pd.DataFrame, tol: float = 0.02) -> pd.DataFrame:
    res = []
    h = h.copy()
    h["ok"] = (h["ratio_bin"] - 1).abs() <= tol + 1e-9
    h["below"] = h["ratio_bin"] < 1 - tol - 1e-9
    h["above"] = h["ratio_bin"] > 1 + tol + 1e-9
    for (promo, card), g in h.groupby(["is_promo", "has_card"]):
        w = g["rows_n"]; tot = w.sum()
        c = (g.sort_values("ratio_bin")["rows_n"].cumsum() / tot).to_numpy()
        bins = g.sort_values("ratio_bin")["ratio_bin"].to_numpy()
        q = lambda x: bins[np.searchsorted(c, x)]
        res.append({"is_promo": promo, "has_card": card, "rows_n": tot, "share_rows": tot / h["rows_n"].sum(),
                    "ratio_ok_2pct": w[g["ok"]].sum() / tot, "ratio_below": w[g["below"]].sum() / tot,
                    "ratio_above": w[g["above"]].sum() / tot, "ratio_q05": q(0.05), "ratio_q50": q(0.5), "ratio_q95": q(0.95),
                    "revenue_to_shelf": g["revenue"].sum() / g["revenue_at_shelf_price"].sum()})
    return pd.DataFrame(res)
