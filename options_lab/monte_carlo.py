"""Conditional Monte Carlo for European options under Heston."""

from collections.abc import Sequence

from .heston import Heston


def simulate(
    model: Heston,
    forward: float,
    strikes: Sequence[float],
    t: float,
    discount: float = 1.0,
    *,
    side: str = "call",
    paths: int = 32768,
    steps: int = 64,
    seed: int = 1729,
):
    """Estimate prices and Monte Carlo standard errors for one expiry.

    The native extension releases the GIL. Each path is shared across strikes.
    Sampling errors exclude time discretization and parameter uncertainty.
    """
    from . import _qe

    if side not in ("call", "put"):
        raise ValueError("Expected call or put")
    return _qe.simulate(
        model.v0,
        model.kappa,
        model.theta,
        model.xi,
        model.rho,
        forward,
        strikes,
        t,
        discount,
        side == "put",
        paths,
        steps,
        seed,
    )
