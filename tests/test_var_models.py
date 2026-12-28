import numpy as np
import pytest
from scipy.stats import chi2

from options_lab import var_models as vm


def simulate_garch(n, omega, alpha, beta, seed=0):
    rng = np.random.default_rng(seed)
    v, r = omega / (1 - alpha - beta), np.empty(n)
    for i in range(n):
        r[i] = np.sqrt(v) * rng.standard_normal()
        v = omega + alpha * r[i] ** 2 + beta * v
    return r


def test_garch_recovers_persistence_and_forecasts_one_step():
    r = simulate_garch(5000, 2e-6, 0.10, 0.85)
    model, raw = vm.fit_garch(r)
    assert model.alpha == pytest.approx(0.10, abs=0.03)
    assert model.beta == pytest.approx(0.85, abs=0.05)
    v, forecast = model.variances(r)
    assert forecast == pytest.approx(model.omega + model.alpha * r[-1] ** 2 + model.beta * v[-1])
    again, _ = vm.fit_garch(r, start=raw)
    assert again.alpha == pytest.approx(model.alpha, abs=1e-3)
    with pytest.raises(ValueError, match="at least 50"):
        vm.fit_garch(r[:10])


def test_fhs_keeps_pairs_and_rescales_to_the_forecast():
    x = simulate_garch(600, 2e-6, 0.1, 0.85, seed=1)
    y = 0.5 * x + simulate_garch(600, 1e-6, 0.05, 0.9, seed=2)
    gx, gy = vm.fit_garch(x)[0], vm.fit_garch(y)[0]
    sx, sy = vm.fhs(x, y, gx, gy)
    assert sx.size == sy.size == 600
    assert np.corrcoef(sx, sy)[0, 1] == pytest.approx(
        np.corrcoef(x / np.sqrt(gx.variances(x)[0]), y / np.sqrt(gy.variances(y)[0]))[0, 1]
    )
    assert np.std(sx) == pytest.approx(np.sqrt(gx.variances(x)[1]), rel=0.15)


def test_student_draws_match_the_target_covariance():
    cov = np.array([[1e-4, -3e-5], [-3e-5, 4e-5]])
    x, y = vm.student(cov, 400_000, seed=3)
    assert np.cov(x, y) == pytest.approx(cov, rel=0.05)
    assert vm.ewma_cov(x[:2000], y[:2000]).shape == (2, 2)


def test_var_es_on_a_known_sample():
    losses = np.arange(1, 1001, dtype=float)
    vars_, es = vm.var_es(losses)
    assert vars_[0.99] == pytest.approx(np.quantile(losses, 0.99))
    assert es == pytest.approx(losses[losses >= np.quantile(losses, 0.975)].mean())


def test_kupiec_and_christoffersen_reference_values():
    hits = np.zeros(1000, bool)
    hits[::100] = True  # 10 hits, exactly 1%
    lr, p = vm.kupiec(hits, 0.01)
    assert lr == pytest.approx(0.0, abs=1e-9) and p == pytest.approx(1.0)
    lr, _ = vm.kupiec(hits, 0.05)
    x, n = 10, 1000
    ref = -2 * (
        (n - x) * np.log(0.95) + x * np.log(0.05) - (n - x) * np.log(0.99) - x * np.log(0.01)
    )
    assert lr == pytest.approx(ref)
    assert vm.kupiec(np.zeros(100, bool), 0.01)[0] == pytest.approx(-2 * 100 * np.log(0.99))
    spread = vm.christoffersen(hits, 0.01)
    clustered = np.zeros(1000, bool)
    clustered[500:510] = True
    together = vm.christoffersen(clustered, 0.01)
    assert spread["p_ind"] > 0.5 and together["p_ind"] < 1e-6
    assert together["p_cc"] == pytest.approx(chi2.sf(together["lr_cc"], 2))


def test_z2_is_centred_under_the_true_model_and_detects_a_small_es():
    rng = np.random.default_rng(4)
    days, scen = 400, rng.standard_normal((400, 2000))
    var975 = np.quantile(scen, 0.975, axis=1)
    es975 = np.array([s[s >= v].mean() for s, v in zip(scen, var975, strict=True)])
    true = rng.standard_normal(days)
    _, p_ok = vm.z2_test(true, var975, es975, scen, draws=1000)
    _, p_bad = vm.z2_test(2 * true, var975, es975, scen, draws=1000)
    assert p_ok > 0.05 and p_bad < 0.01
