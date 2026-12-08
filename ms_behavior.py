"""Этап B. Как магазины принимают решение об уценке.

Модели решения «поставить зелёный ценник» (is_green), от простой к сложной:
  B0  константа (доля уценок),
  B1  логистическая регрессия на состоянии (запас к спросу, срок годности, цена, день недели...),
  B2  градиентный бустинг на состоянии,
  B3  бустинг на состоянии + вчерашняя и недельная уценка (инерция),
  B4  бустинг на состоянии + инерция + «стиль» магазина (доля уценок магазина в обучающем периоде).
Проверка на более поздних датах. Гипотеза H1: стиль магазина добавляет предсказательную силу (B4 лучше B3).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

STATE = ["log_cov", "exp_cap", "log_price", "margin_pct", "dow", "cat_code", "fmt_code",
         "is_promo", "log_avail", "log_dhat", "t_in_block"]
LAGS = ["lag1_green", "lag7_green"]
STYLE = ["store_rate", "store_cat_rate"]
CATS = ("dow", "cat_code", "fmt_code")


def add_state(df, dhat):
    """Признаки состояния, зависящие от прогноза спроса."""
    d = df.copy()
    d["dhat"] = np.maximum(np.asarray(dhat, float), 0.1)
    d["log_dhat"] = np.log(d["dhat"])
    d["coverage"] = d["avail"] / d["dhat"]
    d["log_cov"] = np.log(d["coverage"].clip(0.05, 50))
    return d


def add_style(train, test, k=20.0):
    """Доли уценок магазина и магазина в категории, посчитанные только по обучающему периоду."""
    g_rate = train["is_green"].mean()
    s = train.groupby("id_tt")["is_green"].agg(["sum", "count"])
    s["store_rate"] = (s["sum"] + k * g_rate) / (s["count"] + k)
    sc = train.groupby(["id_tt", "cat_code"])["is_green"].agg(["sum", "count"]).reset_index()
    sc = sc.merge(s[["store_rate"]], left_on="id_tt", right_index=True)
    sc["store_cat_rate"] = (sc["sum"] + k * sc["store_rate"]) / (sc["count"] + k)

    def attach(df):
        d = df.copy()
        d = d.merge(s[["store_rate"]], left_on="id_tt", right_index=True, how="left")
        d = d.merge(sc[["id_tt", "cat_code", "store_cat_rate"]], on=["id_tt", "cat_code"], how="left")
        d["store_rate"] = d["store_rate"].fillna(g_rate)
        d["store_cat_rate"] = d["store_cat_rate"].fillna(d["store_rate"])
        return d

    return attach(train), attach(test)


class LogitModel:
    """Логистическая регрессия со стандартизацией и дамми для категориальных признаков."""

    def __init__(self, cols, C=1.0):
        self.cols = cols
        self.num = [c for c in cols if c not in CATS]
        self.cat = [c for c in cols if c in CATS]
        self.C = C

    def _matrix(self, df, fit=False):
        X = df[self.num].astype(float)
        if fit:
            self.med = X.median()
        X = X.fillna(self.med)
        if fit:
            self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        X = (X - self.mu) / self.sd
        if self.cat:
            D = pd.get_dummies(df[self.cat].astype(int).astype(str), dtype=float)
            if fit:
                self.dcols = list(D.columns)
            D = D.reindex(columns=self.dcols, fill_value=0.0)
            X = pd.concat([X, D], axis=1)
        return X.to_numpy()

    def fit(self, df, y):
        self.m = LogisticRegression(C=self.C, max_iter=300).fit(self._matrix(df, True), y)
        return self

    def predict_proba1(self, df):
        return self.m.predict_proba(self._matrix(df))[:, 1]


def _gbm_clf(seed=0, max_iter=150):
    return HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.1, max_leaf_nodes=31,
                                          min_samples_leaf=100, random_state=seed)


def clf_metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "logloss": log_loss(y, p), "brier": brier_score_loss(y, p), "base_rate": float(np.mean(y))}


def calibration_table(y, p, bins=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    t = pd.DataFrame({"bin": q, "p": p, "y": y}).groupby("bin").agg(mean_pred=("p", "mean"), mean_obs=("y", "mean"), n=("y", "size"))
    return t.reset_index()


def store_thresholds(df, min_rows=300, min_pos=30):
    """Неявный порог магазина: при каком запасе в днях спроса вероятность уценки равна 50%."""
    rows = []
    for tt, g in df.groupby("id_tt"):
        y = g["is_green"].to_numpy()
        if len(g) < min_rows or y.sum() < min_pos or (len(y) - y.sum()) < min_pos:
            continue
        m = LogisticRegression(C=10.0, max_iter=200).fit(g[["log_cov"]].to_numpy(), y)
        b1, b0 = float(m.coef_[0, 0]), float(m.intercept_[0])
        rows.append({"id_tt": tt, "n": len(g), "green_rate": float(y.mean()), "slope": b1,
                     "threshold_cov_days": float(np.exp(-b0 / b1)) if b1 > 0.05 else np.nan})
    return pd.DataFrame(rows)


def style_bootstrap(test, p_base, p_style, B=100, seed=0, max_rows=300_000):
    """Доверительный интервал для прироста AUC от «стиля» магазина (бутстрап по магазинам)."""
    rng = np.random.default_rng(seed)
    t = test.reset_index(drop=True)
    if len(t) > max_rows:
        sel = rng.choice(len(t), max_rows, replace=False)
        t, p_base, p_style = t.iloc[sel].reset_index(drop=True), p_base[sel], p_style[sel]
    y = t["is_green"].to_numpy()
    groups = t.groupby("id_tt").indices
    keys = list(groups.keys())
    diffs = []
    for _ in range(B):
        pick = rng.choice(len(keys), len(keys), replace=True)
        idx = np.concatenate([groups[keys[i]] for i in pick])
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(roc_auc_score(y[idx], p_style[idx]) - roc_auc_score(y[idx], p_base[idx]))
    diffs = np.array(diffs)
    return {"delta_auc_mean": float(diffs.mean()), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "n_boot": int(len(diffs))}


def run_behavior(train, test, seed=0, max_train=600_000, boot=100):
    """Обучение и сравнение моделей решения. train/test уже содержат признаки состояния."""
    tr, te = add_style(train[train["use_lag"]], test[test["use_lag"]])
    if len(tr) > max_train:
        tr = tr.sample(max_train, random_state=seed)
    y_tr, y_te = tr["is_green"].to_numpy(), te["is_green"].to_numpy()

    preds, rows = {}, []
    preds["B0_base_rate"] = np.full(len(te), y_tr.mean())
    preds["B1_logit_state"] = LogitModel(STATE).fit(tr, y_tr).predict_proba1(te)
    sets = {"B2_gbm_state": STATE, "B3_gbm_state_lags": STATE + LAGS, "B4_gbm_state_lags_style": STATE + LAGS + STYLE}
    models = {}
    for name, cols in sets.items():
        models[name] = _gbm_clf(seed).fit(tr[cols], y_tr)
        preds[name] = models[name].predict_proba(te[cols])[:, 1]
    for name, p in preds.items():
        rows.append({"model": name, **clf_metrics(y_te, p)})
    metrics = pd.DataFrame(rows)

    sub = te.sample(min(50_000, len(te)), random_state=seed)
    cols3 = sets["B3_gbm_state_lags"]
    imp = permutation_importance(models["B3_gbm_state_lags"], sub[cols3], sub["is_green"], scoring="roc_auc",
                                 n_repeats=3, random_state=seed)
    importance = pd.DataFrame({"feature": cols3, "auc_drop": imp.importances_mean}).sort_values("auc_drop", ascending=False)

    style_test = style_bootstrap(te, preds["B3_gbm_state_lags"], preds["B4_gbm_state_lags_style"], B=boot, seed=seed)
    calib = calibration_table(y_te, preds["B4_gbm_state_lags_style"])
    return {"metrics": metrics, "importance": importance, "style_test": pd.DataFrame([style_test]),
            "calibration": calib, "thresholds": store_thresholds(pd.concat([tr, te]))}
