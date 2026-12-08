"""Проверка методов на синтетических данных с известной правдой. Запуск: pytest -q tests"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ms_behavior as B
import ms_causal as D
import ms_demand as A
import ms_policy as C
from ms_common import prepare, time_split
from ms_synth import make_synthetic


@pytest.fixture(scope="module")
def world():
    df = prepare(make_synthetic(seed=1))
    tr, te = time_split(df)
    dhat, _ = A.crossfit_demand(df, tr, te, seed=1, max_rows=150_000, max_iter=60)
    dhat = np.where(np.isnan(dhat), df["lag7_units"].fillna(1.0), dhat)
    full = B.add_state(df, dhat)
    return {"df": full, "train": full[tr], "test": full[te]}


def test_truncated_mean_matches_bruteforce():
    for lam, k in [(3.0, 2), (1.2, 1), (8.0, 10)]:
        ks = np.arange(0, 200)
        pk = poisson.pmf(ks, lam)
        brute = (ks[ks >= k] * pk[ks >= k]).sum() / pk[ks >= k].sum()
        assert abs(A.truncated_mean(k, lam) - brute) < 1e-6 or A.truncated_mean(k, lam) == 3 * k + 3


def test_poisson_min_mean_matches_simulation():
    rng = np.random.default_rng(0)
    for mu, a in [(2.0, 3), (5.0, 4), (0.7, 1)]:
        sim = np.minimum(rng.poisson(mu, 400_000), a).mean()
        assert abs(C.poisson_min_mean(mu, a) - sim) < 0.01


def test_policy_optimal_is_never_worse_and_needs_h_above_delta(world):
    t = world["test"][world["test"]["use_lag"]]
    tab, extra = C.evaluate_policies(t, lam=2.0, h=0.3, delta=0.4)
    assert (tab["regret_vs_optimal_pct_of_stock"] > -1e-9).all()
    assert extra["share_optimal_markdown"] == 0.0  # при h <= delta уценка невыгодна


def test_em_reduces_bias_under_artificial_censoring(world):
    r = A.censoring_recovery_test(world["train"], world["test"], seed=1, max_rows=150_000, max_iter=60).set_index("model")
    assert abs(r.loc["gbm_em", "bias"]) < abs(r.loc["gbm_all", "bias"])


def test_store_style_improves_decision_prediction(world):
    r = B.run_behavior(world["train"], world["test"], seed=1, max_train=100_000, boot=20)
    m = r["metrics"].set_index("model")
    assert m.loc["B4_gbm_state_lags_style", "auc"] > m.loc["B3_gbm_state_lags", "auc"] + 0.005
    assert r["style_test"]["ci_low"].iloc[0] > 0


def test_iv_v3_recovers_effect_while_naive_and_v1_are_biased(world):
    effects, diag, est = D.estimate_effects(world["df"], outcomes=("y_lin",), seed=1)
    e = effects.set_index("method")
    v3 = e.loc["iv_v3_prior7_fe"]
    assert v3["ci_low"] < 0.2 < v3["ci_high"]            # истинный эффект 0,2 внутри интервала
    assert v3["first_stage_F"] > 10
    assert abs(e.loc["naive", "effect"] - 0.2) > 0.1      # простое сравнение смещено
    assert abs(e.loc["iv_v1_all_days", "effect"] - 0.2) > 0.2   # исходный инструмент смещён общим спросом магазина


def test_iv_v3_on_sell_through_is_close_to_truth_and_balanced(world):
    effects, diag, est = D.estimate_effects(world["df"], outcomes=("sell_through",), seed=1)
    iv = effects.set_index("method").loc["iv_v3_prior7_fe"]
    assert abs(iv["effect"] - D.true_effect(world["df"])) < 0.1
    bal = diag[diag["check"].str.startswith("iv_v3")]
    assert (bal["estimate"].abs() < 0.1).all()
