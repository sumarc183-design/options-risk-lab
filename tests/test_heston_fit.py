import numpy as np
import pytest

from options_lab.heston import Heston
from options_lab.heston_fit import Chain, fit, run, select


def test_synthetic_parameter_recovery():
    target = Heston(0.035, 2.4, 0.055, 0.4, -0.5)
    strikes = np.linspace(0.94, 1.06, 9)
    chains = [
        Chain(t, strikes, target.prices(1, strikes, t), np.full(9, 0.1)) for t in (0.05, 0.15, 0.25)
    ]
    report = fit(chains)
    assert report["contracts"] == 27
    assert report["integration_ok"]
    assert report["rmse_bps"] < 0.001
    for name, value in report["parameters"].items():
        assert value == pytest.approx(getattr(target, name), rel=1e-3)


def test_refit_when_coarse_integration_is_unstable(monkeypatch):
    target = Heston(0.02, 1.5, 0.04, 0.35, -0.6)
    strikes = np.linspace(0.96, 1.04, 7)
    chains = [
        Chain(t, strikes, target.prices(1, strikes, t), np.full(7, 0.1)) for t in (0.05, 0.1, 0.2)
    ]
    original = Heston.prices

    def biased(self, forward, strikes, t, *, order):
        values = original(self, forward, strikes, t, order=order)
        return values + (1e-5 if order == 384 else 0)

    monkeypatch.setattr(Heston, "prices", biased)
    result = fit(chains)
    assert [row["order"] for row in result["integration_checks"]] == [384, 768]
    assert result["integration_ok"]
    assert result["rmse_bps"] < 0.001


def test_sampling_is_order_independent_and_respects_parity():
    rows = [
        (d, k, 100, 0.99, "put" if k < 100 else "call", 0.99, 0.2)
        for d in (14, 21, 35, 42, 49)
        for k in range(90, 111)
    ]
    result = select(reversed(rows))
    assert [round(c.t * 365) for c in result] == [14, 35, 49]
    first = result[0]
    assert len(first.calls) == 9
    assert first.calls[0] == pytest.approx(0.01 + 1 - first.strikes[0])
    assert first.calls[-1] == pytest.approx(0.01)
    assert np.all(np.diff(first.strikes) > 0)


def test_block_reserved_data_and_thin_chains(tmp_path):
    with pytest.raises(ValueError, match="Development"):
        run(2024, tmp_path)
    with pytest.raises(ValueError, match="Insufficient"):
        select([])
    with pytest.raises(ValueError, match="distinct"):
        fit([])
