"""Общие функции: подготовка признаков, разбиение по времени, метрики."""

import numpy as np
import pandas as pd

EPS = 1e-9


def add_lag_features(df):
    """Лаги внутри пары «магазин × товар» (нужны для синтетики; для реальной панели их считает SQL).

    Лаги берутся по предыдущим записям пары, а не обязательно по предыдущим календарным дням.
    """
    d = df.sort_values(["id_tt", "id_sku", "d"]).copy()
    g = d.groupby(["id_tt", "id_sku"], sort=False)
    d["st"] = d["units"] / d["avail"].where(d["avail"] > 0)
    d["lag1_units"] = g["units"].shift(1)
    d["lag1_green"] = g["is_green"].shift(1)
    d["lag1_st"] = g["st"].shift(1)
    d["lead_wo"] = g["write_off"].shift(-1)
    for name, col in [("lag7_units", "units"), ("lag7_green", "is_green")]:
        d[name] = g[col].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    d["lag7_obs"] = g["units"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).count())
    d["t_in_block"] = (d["d"] - d["d"].min()).dt.days
    return d.drop(columns=["st"]).reset_index(drop=True)


def prepare(df):
    """Дополнительные признаки для всех этапов."""
    d = df.copy()
    # возвраты и ошибки учёта дают отрицательные значения: такие строки исключаем из причинных оценок,
    # а в моделях спроса заменяем нулём (пуассоновская модель требует неотрицательных значений)
    bad = (d["units"] < 0) | (d["e_left"] < 0) | (d["write_off"] < 0)
    d["bal_ok"] = d["bal_ok"].fillna(False).astype(bool) & ~bad  # неизвестный баланс считаем несходящимся
    for c in ("units", "e_left", "write_off", "lag1_units", "lag7_units", "lead_wo"):
        d[c] = d[c].clip(lower=0)
    d["is_green"] = d["is_green"].astype(int)
    d["is_promo"] = d["is_promo"].fillna(0).astype(int)
    d["cat_code"] = d["cat"].astype("category").cat.codes.astype(int)
    d["fmt_code"] = pd.to_numeric(d["tt_format"], errors="coerce").fillna(-1).astype(int)
    d["margin_pct"] = ((d["price"] - d["cost"]) / d["price"]).clip(-1, 1)
    d["exp_cap"] = d["exp_days"].clip(upper=30)
    # цензурирование: товар закончился, и остаток не списан, значит спрос мог быть выше продаж
    d["censored"] = (d["e_left"] <= EPS) & (d["avail"] > 0) & (d["write_off"] <= EPS)
    d["stockout"] = (d["e_left"] <= EPS) & (d["avail"] > 0)
    d["sell_through"] = (d["units"] / d["avail"].where(d["avail"] > 0)).clip(0, 1)
    d["use_lag"] = d["lag7_obs"].fillna(0) >= 3
    d["log_avail"] = np.log(d["avail"].clip(lower=0.1))
    d["log_price"] = np.log(d["price"].clip(lower=0.1))
    return d


def time_split(df, frac=0.7):
    """Обучение на ранних датах, проверка на поздних."""
    dates = np.sort(df["d"].unique())
    cut = dates[min(int(len(dates) * frac), len(dates) - 1)]
    train = (df["d"] < cut).to_numpy()
    return train, ~train


def wape(y, yhat):
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / max(y.sum(), EPS))


def bias(y, yhat):
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    return float((yhat.sum() - y.sum()) / max(y.sum(), EPS))
