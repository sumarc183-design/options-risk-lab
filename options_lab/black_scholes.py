"""European Black–Scholes–Merton options with continuous rates and yield."""

from dataclasses import dataclass
from math import erfc, exp, isfinite, log, pi, sqrt
from typing import Literal

Side = Literal["call", "put"]


@dataclass(frozen=True)
class Valuation:
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def _cdf(x: float) -> float:
    return erfc(-x / sqrt(2)) / 2


@dataclass(frozen=True)
class European:
    """T in years. Rates, dividend yield and volatility are annual decimals."""

    side: Side
    spot: float
    strike: float
    maturity: float
    rate: float
    dividend: float = 0.0

    def __post_init__(self):
        if self.side not in ("call", "put"):
            raise ValueError("Expected call or put")
        values = (self.spot, self.strike, self.maturity, self.rate, self.dividend)
        if not all(map(isfinite, values)) or min(values[:3]) <= 0:
            raise ValueError("Inputs must be finite with positive spot, strike and maturity")

    @property
    def _sign(self):
        return 1 if self.side == "call" else -1

    def bounds(self) -> tuple[float, float]:
        a = self.spot * exp(-self.dividend * self.maturity)
        b = self.strike * exp(-self.rate * self.maturity)
        return max(0.0, self._sign * (a - b)), a if self.side == "call" else b

    def _terms(self, volatility: float):
        if not isfinite(volatility) or volatility <= 0:
            raise ValueError("Positive finite volatility required for Greeks")
        t = self.maturity
        width = volatility * sqrt(t)
        a = self.spot * exp(-self.dividend * t)
        b = self.strike * exp(-self.rate * t)
        d1 = (log(self.spot / self.strike) + (self.rate - self.dividend) * t) / width + width / 2
        d2 = d1 - width
        # Price the OTM side first to preserve the small time value.
        extra = a * _cdf(d1) - b * _cdf(d2) if a <= b else b * _cdf(-d2) - a * _cdf(-d1)
        price = max(0.0, self._sign * (a - b)) + max(0.0, extra)
        return price, a, b, d1, d2

    def price(self, volatility: float) -> float:
        if volatility == 0:
            return self.bounds()[0]
        return self._terms(volatility)[0]

    def value(self, volatility: float) -> Valuation:
        """Theta is per year. Vega and rho are per unit change, not per percent."""
        price, a, b, d1, d2 = self._terms(volatility)
        t = self.maturity
        density = exp(-0.5 * d1 * d1) / sqrt(2 * pi)
        s = self._sign
        asset = s * a * _cdf(s * d1)
        cash = s * b * _cdf(s * d2)
        return Valuation(
            price=price,
            delta=asset / self.spot,
            gamma=a * density / (self.spot**2 * volatility * sqrt(t)),
            vega=a * density * sqrt(t),
            theta=-a * density * volatility / (2 * sqrt(t))
            + self.dividend * asset
            - self.rate * cash,
            rho=t * cash,
        )

    def implied_volatility(self, premium: float) -> float:
        """Invert the model on [0, 16] by bisection. Reject invalid premiums."""
        floor, ceiling = self.bounds()
        if not isfinite(premium) or not floor <= premium < ceiling:
            raise ValueError("Premium outside no-arbitrage bounds")
        if premium == floor:
            return 0.0
        low, high = 0.0, 0.5
        while high < 16 and self.price(high) < premium:
            high *= 2
        if self.price(high) < premium:
            raise ValueError("Implied volatility exceeds search range")
        while high - low > 1e-12:
            mid = (low + high) / 2
            if self.price(mid) < premium:
                low = mid
            else:
                high = mid
        return (low + high) / 2
