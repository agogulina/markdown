"""Синтетические данные с известной «правдой» для проверки методов.

Устроены как таблица анализа: магазин × товар × день. Внутри заложено:
  * менеджер видит скрытый шок спроса и уценивает, когда спрос низкий (эндогенность);
  * у магазинов разный «стиль» уценки (склонность), он и служит инструментом;
  * истинный эффект зелёного ценника: спрос умножается на lam;
  * отдельный исход y_lin с постоянным эффектом 0,2 и тем же скрытым смешением: на нём проверяется сама процедура IV.
Истинные потенциальные результаты лежат в true_st0 и true_st1.
"""

import numpy as np
import pandas as pd

from ms_common import add_lag_features


def make_synthetic(n_stores=120, n_sku=50, n_days=30, seed=0, lam=2.0, style_sd=0.9, common_sd=0.25, drift_sd=1.0):
    rng = np.random.default_rng(seed)
    S, K, T = n_stores, n_sku, n_days
    style = rng.normal(0, style_sd, S)
    size = rng.lognormal(0, 0.3, S)
    fmt = rng.choice([2, 12, 22], S, p=[0.6, 0.2, 0.2])
    sku_mu = rng.lognormal(1.0, 0.6, K)
    sku_cat = rng.integers(0, 4, K)
    sku_price = rng.lognormal(4.5, 0.5, K)
    sku_exp = rng.choice([3, 4, 5, 7, 10, 14], K)
    cats = np.array(["Овощи", "Кулинария", "Молочка", "Мясо"])

    ii = np.repeat(np.arange(S), K)
    kk = np.tile(np.arange(K), S)
    mu_pair = size[ii] * sku_mu[kk]
    prev_green = np.zeros(S * K)
    cat_i = sku_cat[kk]
    zeta = rng.normal(0, 0.2, (S, 4))   # постоянный спрос магазина по категориям (скрытый)
    drift = np.zeros((S, 4))            # меняющаяся во времени политика уценки магазина по категориям
    start = pd.Timestamp("2026-03-09")
    parts = []
    for t in range(T):
        dow_f = 1 + 0.2 * np.sin(2 * np.pi * (t % 7) / 7)
        eta = rng.normal(0, 0.3, S * K)
        gamma = rng.normal(0, common_sd, S)  # общий шок спроса магазина в этот день (скрытый)
        drift = 0.9 * drift + rng.normal(0, drift_sd * np.sqrt(1 - 0.81), (S, 4))
        g = gamma[ii] + zeta[ii, cat_i]      # общий скрытый спрос магазина: влияет и на уценку, и на продажи
        pol = drift[ii, cat_i]               # политика уценки: влияет только на решение
        mu_t = mu_pair * dow_f * np.exp(eta + g)
        A = np.maximum(2, np.round(mu_pair * dow_f * rng.lognormal(0.35, 0.45, S * K))).astype(float)
        cov = A / (mu_pair * dow_f)
        logit = -3.0 + 1.5 * np.log(cov) - 2.0 * (eta + g) + style[ii] + pol + 1.0 * prev_green
        green = (rng.random(S * K) < 1 / (1 + np.exp(-logit))).astype(int)
        u0 = np.minimum(rng.poisson(mu_t), A)
        u1 = np.minimum(rng.poisson(lam * mu_t), A)
        units = np.where(green == 1, u1, u0)
        wo = np.floor(0.3 * (A - units))
        supply = np.round(0.7 * A)
        parts.append(pd.DataFrame({
            "d": start + pd.Timedelta(days=t),
            "block": 3,
            "dow": (t + 1) % 7,
            "id_tt": ii,
            "tt_format": fmt[ii].astype(str),
            "id_sku": kk,
            "cat": cats[sku_cat[kk]],
            "price": sku_price[kk],
            "cost": 0.6 * sku_price[kk],
            "units": units,
            "sales_gp": np.where(green == 1, units, 0.0),
            "avail": A,
            "m_left": A - supply,
            "e_left": A - units - wo,
            "write_off": wo,
            "exp_days": sku_exp[kk].astype(float),
            "is_promo": 0,
            "is_green": green,
            "depth_est": np.where(green == 1, 0.4, np.nan),
            "balance_gap": 0.0,
            "bal_ok": True,
            "y_lin": 0.5 + 0.2 * green + 0.8 * (eta + g) + rng.normal(0, 0.3, S * K),  # константный эффект 0,2 и скрытое смешение
            "true_st0": u0 / A,
            "true_st1": u1 / A,
        }))
        prev_green = green
    df = pd.concat(parts, ignore_index=True)
    return add_lag_features(df)
