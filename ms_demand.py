"""Этап A. Ожидаемый спрос с учётом цензурирования.

Главная метрика сравнения: wape_sales_all и bias_sales_all, то есть прогноз продаж E[min(спрос, запас)]
против фактических продаж на всех строках. Метрики на строках без дефицита (uncensored) смещены отбором:
в них попадают дни, когда спрос был ниже запаса, поэтому их нужно читать осторожно.

Сравниваем четыре способа оценить спрос без уценки:
  naive_7d  — среднее продаж за последние 7 записей;
  gbm_all   — градиентный бустинг (Пуассон), продажи считаются спросом даже при дефиците;
  gbm_drop  — то же, но строки с дефицитом выбрасываются;
  gbm_em    — бустинг с поправкой на цензурирование: для строк с дефицитом спрос заменяется
              ожидаемым значением при условии «спрос не ниже продаж» (пуассоновское усечение),
              затем модель переобучается несколько раз (EM).
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingRegressor

from ms_common import bias, wape
from ms_policy import poisson_min_mean

FEATS_D = ["lag7_units", "lag1_units", "lag7_obs", "dow", "exp_cap", "price", "margin_pct",
           "cat_code", "fmt_code", "is_promo", "t_in_block"]


def base_mask(df):
    """Строки для оценки спроса без уценки: без зелёного ценника и без промо."""
    return ((df["is_green"] == 0) & (df["is_promo"] == 0) & df["use_lag"]).to_numpy()


def truncated_mean(k, lam):
    """E[D | D >= k] для D ~ Пуассон(lam); k >= 1."""
    k = np.asarray(k, float)
    lam = np.asarray(lam, float)
    ratio = np.exp(poisson.logsf(k - 2, lam) - poisson.logsf(k - 1, lam))
    return np.minimum(lam * ratio, 3 * k + 3)


def _gbm(seed=0, max_iter=120):
    return HistGradientBoostingRegressor(loss="poisson", max_iter=max_iter, learning_rate=0.1,
                                         max_leaf_nodes=31, min_samples_leaf=50, random_state=seed)


def fit_em(X, y, cens, seed=0, n_iter=3, max_iter=120):
    y_cur = y.copy()
    model = _gbm(seed, max_iter).fit(X, y_cur)
    idx = np.where(cens)[0]
    for _ in range(n_iter):
        lam = np.maximum(model.predict(X.iloc[idx]), 0.05)
        k = np.maximum(np.ceil(y[idx] - 1e-9), 1)
        y_cur[idx] = np.maximum(y[idx], truncated_mean(k, lam))
        model = _gbm(seed, max_iter).fit(X, y_cur)
    return model


def fit_all(train, seed=0, n_em=3, max_rows=600_000, max_iter=120):
    """Обучает все четыре способа. Возвращает словарь имя -> функция прогноза."""
    tr = train[base_mask(train)]
    if len(tr) > max_rows:
        tr = tr.sample(max_rows, random_state=seed)
    X = tr[FEATS_D]
    y = np.clip(tr["units"].to_numpy(float), 0, None)
    cens = tr["censored"].to_numpy()
    fill = float(np.nanmean(y))
    m_all = _gbm(seed, max_iter).fit(X, y)
    m_drop = _gbm(seed, max_iter).fit(X[~cens], y[~cens])
    m_em = fit_em(X, y, cens, seed, n_em, max_iter)
    pred = lambda m: (lambda d: np.maximum(m.predict(d[FEATS_D]), 0.05))
    return {
        "naive_7d": lambda d: np.maximum(d["lag7_units"].fillna(fill).to_numpy(float), 0.05),
        "gbm_all": pred(m_all),
        "gbm_drop": pred(m_drop),
        "gbm_em": pred(m_em),
    }


def evaluate_demand(models, test):
    """Метрики на проверочной выборке: ошибка на строках без дефицита и поведение на строках с дефицитом."""
    t = test[base_mask(test)]
    cens = t["censored"].to_numpy()
    y = t["units"].to_numpy(float)
    A = np.maximum(np.floor(t["avail"].to_numpy(float) + 0.5), 1.0)
    rows = []
    for name, f in models.items():
        p = f(t)
        sales = poisson_min_mean(p, A)  # прогноз продаж с учётом запаса: единая метрика, не зависящая от цензурирования
        rows.append({
            "model": name,
            "wape_sales_all": wape(y, sales),
            "bias_sales_all": bias(y, sales),
            "wape_uncensored": wape(y[~cens], p[~cens]),
            "bias_uncensored": bias(y[~cens], p[~cens]),
            "share_pred_ge_obs_censored": float(np.mean(p[cens] >= y[cens] - 1e-9)) if cens.any() else np.nan,
            "mean_pred_to_obs_censored": float(np.mean(p[cens] / np.maximum(y[cens], 0.5))) if cens.any() else np.nan,
            "n_uncensored": int((~cens).sum()),
            "n_censored": int(cens.sum()),
        })
    return pd.DataFrame(rows)


def censoring_recovery_test(train, test, seed=0, p_cens=0.5, keep=0.6, max_rows=300_000, max_iter=100):
    """Контролируемый эксперимент: часть строк с известным спросом искусственно «обрезаем».

    Правда известна, поэтому можно честно сравнить способы по смещению и WAPE.
    """
    rng = np.random.default_rng(seed)
    tr = train[base_mask(train) & ~train["censored"].to_numpy() & (train["units"].to_numpy() >= 3)]
    if len(tr) > max_rows:
        tr = tr.sample(max_rows, random_state=seed)
    y_true = tr["units"].to_numpy(float)
    sel = rng.random(len(tr)) < p_cens
    cap = np.maximum(1.0, np.floor(keep * y_true))
    y_obs = np.where(sel, np.minimum(y_true, cap), y_true)
    cens = sel & (y_true > cap)
    X = tr[FEATS_D]
    m_all = _gbm(seed, max_iter).fit(X, y_obs)
    m_drop = _gbm(seed, max_iter).fit(X[~cens], y_obs[~cens])
    m_em = fit_em(X, y_obs, cens, seed, 3, max_iter)
    te = test[base_mask(test) & ~test["censored"].to_numpy() & (test["units"].to_numpy() >= 3)]
    y_te = te["units"].to_numpy(float)
    rows = []
    for name, m in [("gbm_all", m_all), ("gbm_drop", m_drop), ("gbm_em", m_em)]:
        p = np.maximum(m.predict(te[FEATS_D]), 0.05)
        rows.append({"model": name, "wape": wape(y_te, p), "bias": bias(y_te, p),
                     "share_censored_in_train": float(cens.mean())})
    return pd.DataFrame(rows)


def crossfit_demand(df, train_mask, test_mask, seed=0, folds=3, n_em=3, max_rows=400_000, max_iter=100):
    """Прогноз спроса без «подглядывания»: для обучающих строк по магазинам вне выборки, для проверочных по полной модели."""
    out = np.full(len(df), np.nan)
    train = df[train_mask]
    stores = np.array(sorted(train["id_tt"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(stores)
    parts = np.array_split(stores, folds)
    for i, part in enumerate(parts):
        hold = train["id_tt"].isin(part).to_numpy()
        models = fit_all(train[~hold], seed + i, n_em, max_rows, max_iter)
        idx = np.where(train_mask)[0][hold]
        out[idx] = models["gbm_em"](df.iloc[idx])
    full = fit_all(train, seed, n_em, max_rows, max_iter)
    idx_te = np.where(test_mask)[0]
    out[idx_te] = full["gbm_em"](df.iloc[idx_te])
    return out, full
