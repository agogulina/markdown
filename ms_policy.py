"""Этап C. Эталонная политика уценки и «разрыв» магазинов (модельная оценка).

Упрощённая модель одного дня для строки «магазин × товар × день»:
  A     — запас на полке, mu — ожидаемый спрос без уценки (из этапа A), спрос пуассоновский;
  delta — глубина скидки зелёного ценника (в данных почти всегда 0,4);
  h     — доля непроданного остатка, которая в итоге будет списана;
  lam   — во сколько раз зелёный ценник повышает спрос.
Ценность единицы, выраженная в долях полной цены: продана по полной цене — 1, по зелёной — 1-delta,
остаток переносится — 1-h (себестоимость одинакова во всех вариантах и сокращается).
  без уценки: R0 = S0 + (1-h) * (A - S0),    S0 = E[min(D, A)]
  с уценкой:  R1 = (1-delta) * Sg + (1-h) * (A - Sg),   Sg = E[min(D_g, A)], D_g ~ Пуассон(lam * mu)
Уценка выгодна, если (h - delta) * Sg > h * S0. Результат зависит от lam и h, поэтому считается по сетке.
Это сценарный расчёт, а не доказанный эффект: lam и h в данных напрямую не наблюдаются.
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson

from ms_common import bias, wape


def poisson_min_mean(mu, a):
    """E[min(N, a)] для N ~ Пуассон(mu), a — целое неотрицательное."""
    mu = np.asarray(mu, float)
    a = np.asarray(a, float)
    return mu * poisson.cdf(a - 2, mu) + a * poisson.sf(a - 1, mu)


def estimate_h_by_bucket(df):
    """Нижняя оценка h: доля остатка вечера, списанная на следующей записи, по корзинам срока годности."""
    d = df[df["lead_wo"].notna() & (df["e_left"] > 0)].copy()
    d["bucket"] = pd.cut(d["exp_cap"], [0, 3, 7, 14, 30], labels=["1-3", "4-7", "8-14", "15-30"])
    s = d.groupby("bucket", observed=True)[["lead_wo", "e_left"]].sum()
    return (s["lead_wo"] / s["e_left"].clip(lower=1e-9)).clip(0.05, 0.95)


def _values(df, lam, h, delta):
    mu = df["dhat"].to_numpy(float)
    A = np.maximum(np.floor(df["avail"].to_numpy(float) + 0.5), 1.0)
    S0 = poisson_min_mean(mu, A)
    Sg = poisson_min_mean(lam * mu, A)
    R0 = S0 + (1 - h) * (A - S0)
    R1 = (1 - delta) * Sg + (1 - h) * (A - Sg)
    return A, R0, R1


def evaluate_policies(df, lam, h, delta=0.4, taus=(1.0, 1.5, 2.0, 3.0, 4.0, 6.0)):
    """Сравнивает политики: фактическая, без уценки, всегда, оптимальная по модели, пороговые по запасу."""
    price = df["price"].to_numpy(float)
    A, R0, R1 = _values(df, lam, h, delta)
    stock_value = float((price * A).sum())
    obs = df["is_green"].to_numpy().astype(bool)
    h_arr = np.broadcast_to(np.asarray(h, float), obs.shape)
    S_ratio = None
    mu = df["dhat"].to_numpy(float)
    S0 = poisson_min_mean(mu, A)
    Sg = poisson_min_mean(lam * mu, A)
    opt = (h_arr - delta) * Sg > h_arr * S0
    cov = df["coverage"].to_numpy(float)

    def total(action):
        return float((price * np.where(action, R1, R0)).sum())

    base = total(np.zeros_like(obs))
    pols = {"never": np.zeros_like(obs), "observed": obs, "always": np.ones_like(obs), "model_optimal": opt}
    for t in taus:
        pols[f"threshold_cov>={t}"] = cov >= t
    best_total = total(opt)
    rows = []
    for name, a in pols.items():
        v = total(a)
        rows.append({"policy": name, "share_markdown": float(a.mean()),
                     "value_pct_of_stock": 100 * v / stock_value,
                     "gain_vs_never_pct_of_stock": 100 * (v - base) / stock_value,
                     "regret_vs_optimal_pct_of_stock": 100 * (best_total - v) / stock_value})
    over = obs & ~opt
    under = ~obs & opt
    extra = {"share_over_markdown": float(over.mean()), "share_under_markdown": float(under.mean()),
             "share_agree": float((obs == opt).mean()), "share_optimal_markdown": float(opt.mean())}
    return pd.DataFrame(rows), extra


def policy_grid(df, lams=(1.5, 2.0, 3.0), hs=(0.3, 0.5, 0.8), delta=0.4, h_data=None):
    out, extras = [], []
    scenarios = [(lam, h, f"h={h}") for lam in lams for h in hs]
    if h_data is not None and len(h_data):
        h_row = pd.cut(df["exp_cap"], [0, 3, 7, 14, 30], labels=["1-3", "4-7", "8-14", "15-30"]).astype(object).map(h_data.to_dict()).astype(float).fillna(float(h_data.mean())).to_numpy()
        scenarios += [(lam, h_row, "h=по_данным_нижняя") for lam in lams]
    for lam, h, label in scenarios:
        t, e = evaluate_policies(df, lam, h, delta)
        t.insert(0, "scenario_h", label)
        t.insert(0, "lam", lam)
        out.append(t)
        extras.append({"lam": lam, "scenario_h": label, **e})
    return pd.concat(out, ignore_index=True), pd.DataFrame(extras)


def store_regret(df, lam, h, delta=0.4):
    """Разрыв по магазинам: потеря фактической политики относительно оптимальной, % стоимости запаса."""
    price = df["price"].to_numpy(float)
    A, R0, R1 = _values(df, lam, h, delta)
    mu = df["dhat"].to_numpy(float)
    S0, Sg = poisson_min_mean(mu, A), poisson_min_mean(lam * mu, A)
    opt = (h - delta) * Sg > h * S0
    obs = df["is_green"].to_numpy().astype(bool)
    v_opt = price * np.where(opt, R1, R0)
    v_obs = price * np.where(obs, R1, R0)
    t = pd.DataFrame({"id_tt": df["id_tt"].to_numpy(), "regret": v_opt - v_obs, "stock": price * A,
                      "over": obs & ~opt, "under": ~obs & opt, "green": obs})
    g = t.groupby("id_tt").agg(regret=("regret", "sum"), stock=("stock", "sum"), over=("over", "mean"),
                               under=("under", "mean"), green_rate=("green", "mean"), n=("green", "size"))
    g["regret_pct_of_stock"] = 100 * g["regret"] / g["stock"]
    return g.reset_index()


def model_check(df):
    """Проверка самой модели: прогноз E[min(D, A)] против фактических продаж на строках без уценки и промо."""
    d = df[(df["is_green"] == 0) & (df["is_promo"] == 0)]
    A = np.maximum(np.floor(d["avail"].to_numpy(float) + 0.5), 1.0)
    pred = poisson_min_mean(d["dhat"].to_numpy(float), A)
    y = d["units"].to_numpy(float)
    return pd.DataFrame([{"n": len(d), "wape": wape(y, pred), "bias": bias(y, pred),
                          "mean_actual": float(y.mean()), "mean_pred": float(pred.mean())}])
