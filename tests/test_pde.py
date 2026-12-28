import json
from math import exp, log, sqrt

import pytest
from scipy.stats import norm

from options_lab import pde
from options_lab.ingest import ROOT
from options_lab.localvol import SSVIModel

S, K, T, R, Q, VOL = 100.0, 100.0, 0.75, 0.03, 0.01, 0.25
FLAT = pde.Market.flat(S, VOL, R, Q)


def black_scholes(side, s=S, k=K, t=T, r=R, q=Q, vol=VOL):
    d1 = (log(s / k) + (r - q + vol * vol / 2) * t) / (vol * sqrt(t))
    d2 = d1 - vol * sqrt(t)
    if side == "call":
        return s * exp(-q * t) * norm.cdf(d1) - k * exp(-r * t) * norm.cdf(d2)
    return k * exp(-r * t) * norm.cdf(-d2) - s * exp(-q * t) * norm.cdf(-d1)


def down_and_in_call(h, s=S, k=K, t=T, r=R, q=Q, vol=VOL):
    """Merton/Reiner-Rubinstein, continuous barrier h <= k."""
    lam = (r - q + vol * vol / 2) / vol**2
    y = log(h * h / (s * k)) / (vol * sqrt(t)) + lam * vol * sqrt(t)
    return s * exp(-q * t) * (h / s) ** (2 * lam) * norm.cdf(y) - k * exp(-r * t) * (h / s) ** (
        2 * lam - 2
    ) * norm.cdf(y - vol * sqrt(t))


@pytest.mark.parametrize("side", ["call", "put"])
def test_vanilla_matches_black_scholes(side):
    assert pde.vanilla(FLAT, side, K, T) == pytest.approx(black_scholes(side), abs=2e-3)


def test_second_order_convergence():
    exact = black_scholes("call")
    errors = [
        abs(pde.vanilla(FLAT, "call", K, T, nodes=n, steps=n) - exact) for n in (50, 100, 200)
    ]
    assert errors[0] / errors[1] > 3 and errors[1] / errors[2] > 3


def test_down_and_out_call_matches_the_closed_form():
    h = 85.0
    expected = black_scholes("call") - down_and_in_call(h)
    assert pde.down_and_out(FLAT, "call", K, h, T) == pytest.approx(expected, abs=3e-3)
    assert pde.down_and_in(FLAT, "call", K, h, T) == pytest.approx(down_and_in_call(h), abs=3e-3)


def test_barrier_products_are_ordered():
    dnt = pde.double_no_touch(FLAT, 85.0, 115.0, 0.25)
    wide = pde.double_no_touch(FLAT, 70.0, 140.0, 0.25)
    assert 0 < dnt < wide < exp(-R * 0.25)
    assert 0 < pde.up_and_out(FLAT, "call", K, 120.0, T) < black_scholes("call")


SURFACES = ROOT / "wide" / "surfaces.json"


@pytest.mark.skipif(not SURFACES.exists(), reason="surfaces not built")
def test_local_vol_pde_reprices_the_ssvi_surface():
    snap = json.loads(SURFACES.read_text())["surfaces"]["2017-06-01"]
    model = SSVIModel.from_snapshot(snap)
    market = pde.Market.from_model(model)
    for t in (0.25, 0.5):
        for m in (0.85, 1.0, 1.1):
            strike = m * model.forward(t)
            side = "put" if m < 1 else "call"
            price = pde.vanilla(market, side, strike, t, nodes=300, steps=150)
            call = float(model.call(strike, t))
            target = (
                call if side == "call" else call - model.discount(t) * (model.forward(t) - strike)
            )
            assert price == pytest.approx(target, abs=1e-4 * model.spot)
