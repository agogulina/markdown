"""Этап D. Причинный эффект зелёного ценника (пилот).

Исход: sell_through = продано / запас на полке (0..1); stockout = товар закончился.
Оценки сравниваем между собой:
  naive   — разность средних (смещена: уценку ставят там, где остаток велик и спрос низкий);
  ols_adj — регрессия с контролями (запас, прогноз спроса, срок годности, цена, день недели...);
  fe_sku  — то же внутри пары «магазин × товар» (фиксированные эффекты);
  iv      — инструментальная переменная: «мягкость» магазина = среднее остатков решения уценки по остальным
            товарам магазина в категории (не включая сам товар), после вычитания того, что объясняет состояние.
            Три варианта, потому что у исходного (v1) есть слабое место: остатки других товаров за ТОТ ЖЕ день несут
            общий шок спроса магазина (трафик, погода), который влияет и на продажи самого товара:
              iv_v1_all_days   — исходный: другие товары, все дни, включая сегодняшний (без фиксированных эффектов);
              iv_v2_other_days — другие товары, другие дни (убирает дневной шок, но не постоянный спрос магазина);
              iv_v3_prior7_fe  — другие товары, предыдущие 7 дней, внутри «магазин × категория» (убирает и дневной шок,
                                 и постоянные различия магазинов; опирается на изменения политики магазина во времени).
Диагностика: F первой стадии и баланс инструмента по заранее заданным признакам (запас, срок годности, цена, маржа).
Плацебо на вчерашнем исходе мы пробовали, но оно «заражено» инерцией уценки и отбором, поэтому как проверка не годится.
Допущение исключения (стиль магазина влияет на исход только через уценку) проверить нельзя, это главный риск.
"""

import numpy as np
import pandas as pd

from ms_behavior import STATE, LogitModel


def _cluster_meat(Xh, u, g):
    S = pd.DataFrame(Xh * u[:, None]).groupby(g).sum().to_numpy()
    return S.T @ S


def _finish(bread, meat, N, K, G):
    V = bread @ meat @ bread.T * (G / max(G - 1, 1)) * ((N - 1) / max(N - K, 1))
    return V


def ols_cl(y, X, g):
    N, K = X.shape
    G = len(np.unique(g))
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    bread = np.linalg.pinv(X.T @ X)
    V = _finish(bread, _cluster_meat(X, u, g), N, K, G)
    return beta, np.sqrt(np.maximum(np.diag(V), 0))


def iv_cl(y, W, d, z, g):
    """2SLS с кластеризацией по магазинам. Возвращает (эффект, ст. ошибка, F первой стадии)."""
    N = len(y)
    G = len(np.unique(g))
    Z = np.column_stack([W, z])
    b1, se1 = ols_cl(d, Z, g)
    dhat = Z @ b1
    Xh = np.column_stack([W, dhat])
    X = np.column_stack([W, d])
    beta = np.linalg.solve(Xh.T @ X, Xh.T @ y)
    u = y - X @ beta
    bread = np.linalg.inv(Xh.T @ X)
    V = _finish(bread, _cluster_meat(Xh, u, g), N, X.shape[1], G)
    return float(beta[-1]), float(np.sqrt(max(V[-1, -1], 0))), float((b1[-1] / se1[-1]) ** 2)


def build_W(df, with_time_invariant=True):
    cols = {"const": np.ones(len(df)), "log_avail": df["log_avail"], "log_dhat": df["log_dhat"],
            "log_price": df["log_price"], "margin_pct": df["margin_pct"], "is_promo": df["is_promo"],
            "t_in_block": df["t_in_block"]}
    if with_time_invariant:
        cols["exp_cap"] = df["exp_cap"]
    W = pd.DataFrame(cols, index=df.index).astype(float)
    for c in ("dow", "cat_code", "fmt_code"):
        D = pd.get_dummies(df[c].astype(int).astype(str), prefix=c, drop_first=True, dtype=float)
        W = pd.concat([W, D], axis=1)
    keep = [c for c in W.columns if c == "const" or W[c].std() > 0]
    return W[keep]


def _decision_residual(df, seed=0, max_fit=500_000):
    fit = df if len(df) <= max_fit else df.sample(max_fit, random_state=seed)
    m = LogitModel(STATE).fit(fit, fit["is_green"].to_numpy())
    return df["is_green"].to_numpy(float) - m.predict_proba1(df)


def _window_sum(gid, t, r, lo, hi):
    """Сумма r и число строк в той же группе за дни t+lo ... t+hi (включительно)."""
    BIG = 10_000
    key = gid.astype("int64") * BIG + t.astype("int64")
    order = np.argsort(key, kind="mergesort")
    ks = key[order]
    cs = np.concatenate([[0.0], np.cumsum(r[order])])
    i_lo = np.searchsorted(ks, key + lo, side="left")
    i_hi = np.searchsorted(ks, key + hi, side="right")
    # индексы относятся к отсортированному массиву; для каждой исходной строки берём свой диапазон
    return cs[i_hi] - cs[i_lo], (i_hi - i_lo).astype(float)


def store_style_instrument(df, mode="all_days", seed=0, window=7):
    """z = среднее остатков решения по ДРУГИМ товарам магазина в категории.
    mode: all_days (все дни, исходный), other_days (все дни кроме сегодняшнего), prior (предыдущие `window` дней)."""
    r = _decision_residual(df, seed)
    blk = df["block"].to_numpy() if "block" in df else np.zeros(len(df))
    gsc, _ = pd.factorize(pd.Series(list(zip(df["id_tt"], df["cat_code"], blk))))
    gsk, _ = pd.factorize(pd.Series(list(zip(df["id_tt"], df["cat_code"], df["id_sku"], blk))))
    t = df["t_in_block"].to_numpy()
    if mode == "prior":
        s_all, n_all = _window_sum(gsc, t, r, -window, -1)
        s_own, n_own = _window_sum(gsk, t, r, -window, -1)
        num, den = s_all - s_own, n_all - n_own
    elif mode in ("all_days", "other_days"):
        t_ = pd.DataFrame({"r": r, "gsc": gsc, "gsk": gsk, "t": t})
        sc_s = t_.groupby("gsc")["r"].transform("sum"); sc_n = t_.groupby("gsc")["r"].transform("count")
        sk_s = t_.groupby("gsk")["r"].transform("sum"); sk_n = t_.groupby("gsk")["r"].transform("count")
        if mode == "all_days":      # исходный вариант: другие товары, все дни (включая сегодняшний)
            num, den = (sc_s - sk_s).to_numpy(), (sc_n - sk_n).to_numpy()
        else:                       # другие товары, только другие дни
            sd_s = t_.groupby(["gsc", "t"])["r"].transform("sum"); sd_n = t_.groupby(["gsc", "t"])["r"].transform("count")
            num = (sc_s - sk_s - sd_s + r).to_numpy()
            den = (sc_n - sk_n - sd_n + 1).to_numpy()
    else:
        raise ValueError(mode)
    den = np.asarray(den, float)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def demean(M, groups):
    return M - pd.DataFrame(M).groupby(groups).transform("mean").to_numpy()


def iv_fe(y, Wt, d, z, key, g):
    """2SLS внутри групп `key` (магазин × категория): всё вычитается из среднего по группе."""
    M = demean(np.column_stack([y, Wt, d, z]), key)
    yy, Wd, dd, zz = M[:, 0], M[:, 1:-2], M[:, -2], M[:, -1]
    keep = Wd.std(axis=0) > 1e-9
    return iv_cl(yy, Wd[:, keep], dd, zz, g)


IV_VARIANTS = [("iv_v1_all_days", "all_days", False),
               ("iv_v2_other_days", "other_days", False),
               ("iv_v3_prior7_fe", "prior", True)]


def estimate_effects(df, outcomes=("sell_through", "stockout"), min_avail=3, seed=0):
    """Главная функция: простые оценки эффекта зелёного ценника и три варианта инструмента для каждого исхода."""
    est = df[df["bal_ok"] & df["use_lag"] & (df["avail"] >= min_avail)].copy().reset_index(drop=True)
    for name, mode, _ in IV_VARIANTS:
        z = store_style_instrument(est, mode, seed)
        est["z_" + name] = (z - np.nanmean(z)) / np.nanstd(z)
    g_all = est["id_tt"].to_numpy()
    d_all = est["is_green"].to_numpy(float)
    W_all = build_W(est).to_numpy()
    key_sc = (est["id_tt"].astype("int64") * 100 + est["cat_code"].astype("int64")).to_numpy()
    key_sku = (est["id_tt"].astype("int64") * 1_000_000 + est["id_sku"].astype("int64")).to_numpy()
    Wt_all = build_W(est, with_time_invariant=False).drop(columns=["const"]).to_numpy()
    res = []
    for out in outcomes:
        y = est[out].to_numpy(float)
        ok = ~np.isnan(y)
        Xn = np.column_stack([np.ones(ok.sum()), d_all[ok]])
        b, se = ols_cl(y[ok], Xn, g_all[ok]); res.append(_row(out, "naive", b[1], se[1]))
        Xa = np.column_stack([W_all[ok], d_all[ok]])
        b, se = ols_cl(y[ok], Xa, g_all[ok]); res.append(_row(out, "ols_adj", b[-1], se[-1]))
        Xf = demean(np.column_stack([Wt_all[ok], d_all[ok]]), key_sku[ok])
        yf = demean(y[ok][:, None], key_sku[ok])[:, 0]
        b, se = ols_cl(yf, Xf, g_all[ok]); res.append(_row(out, "fe_sku", b[-1], se[-1]))
        for name, mode, fe in IV_VARIANTS:
            z = est["z_" + name].to_numpy()
            m = ok & ~np.isnan(z)
            if fe:
                b_iv, se_iv, F = iv_fe(y[m], Wt_all[m], d_all[m], z[m], key_sc[m], g_all[m])
            else:
                b_iv, se_iv, F = iv_cl(y[m], W_all[m], d_all[m], z[m], g_all[m])
            res.append(_row(out, name, b_iv, se_iv, F))
    effects = pd.DataFrame(res)

    # баланс инструментов по предопределённым признакам (для FE-варианта признаки очищаются от средних магазин × категория)
    diag = []
    cat_d = pd.get_dummies(est["cat_code"].astype(str), drop_first=True, dtype=float).to_numpy()
    fmt_d = pd.get_dummies(est["fmt_code"].astype(str), drop_first=True, dtype=float).to_numpy()
    for name, mode, fe in IV_VARIANTS:
        zc = est["z_" + name].to_numpy()
        m = ~np.isnan(zc)
        for col in ["log_avail", "exp_cap", "log_price", "margin_pct"]:
            v = est[col].to_numpy(float)
            v = (v - np.nanmean(v)) / np.nanstd(v)
            if fe:
                M = demean(np.column_stack([v[m], zc[m]]), key_sc[m])
                if M[:, 0].std() < 1e-9:
                    continue
                b, se = ols_cl(M[:, 0], M[:, 1:2], g_all[m]); bz, sz = b[0], se[0]
            else:
                Xz = np.column_stack([np.ones(m.sum()), zc[m], cat_d[m], fmt_d[m]])
                b, se = ols_cl(v[m], Xz, g_all[m]); bz, sz = b[1], se[1]
            diag.append({"check": f"{name}: баланс z против {col} (станд., ожидаем около 0)", "estimate": bz, "se": sz, "first_stage_F": np.nan})
    return effects, pd.DataFrame(diag), est


def _row(out, method, b, se, F=np.nan):
    return {"outcome": out, "method": method, "effect": b, "se": se,
            "ci_low": b - 1.96 * se, "ci_high": b + 1.96 * se, "first_stage_F": F}


def true_effect(df):
    """Для синтетики: истинный средний эффект на sell_through по строкам оценочной выборки."""
    m = df["bal_ok"] & df["use_lag"] & (df["avail"] >= 3)
    return float((df.loc[m, "true_st1"] - df.loc[m, "true_st0"]).mean())
