"""
Hedging the currency risk of a cross-border acquisition.

A Canadian company agrees today to buy a US target for USD 2 billion,
paid in 6 months when the deal closes. If the Canadian dollar weakens
before closing, the deal costs more in CAD. The deal may also fail to
close (regulators, financing, shareholder vote), and then any hedge is
left on its own.

Exchange rate S is quoted as CAD per 1 USD (USD/CAD), so a higher S
means a weaker Canadian dollar and a more expensive deal.

Strategies compared:
  - Unhedged
  - Forward: lock today's forward rate on the full amount
  - Option: buy a USD call / CAD put struck at the forward
  - Half and half: forward on 50%, option on 50%
"""

from dataclasses import dataclass
from math import erf, exp, log, sqrt

import numpy as np
import pandas as pd


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------
def forward_rate(spot: float, r_dom: float, r_for: float, t: float) -> float:
    """Covered interest parity: F = S0 * exp((r_dom - r_for) * T)."""
    return spot * exp((r_dom - r_for) * t)


def garman_kohlhagen(spot: float, strike: float, r_dom: float, r_for: float,
                     vol: float, t: float, kind: str = "call") -> float:
    """
    Black-Scholes for FX. Price in domestic currency (CAD) per 1 unit of
    foreign currency (USD). The foreign rate plays the role of a dividend.
    """
    d1 = (log(spot / strike) + (r_dom - r_for + 0.5 * vol**2) * t) / (vol * sqrt(t))
    d2 = d1 - vol * sqrt(t)
    if kind == "call":
        return spot * exp(-r_for * t) * norm_cdf(d1) - strike * exp(-r_dom * t) * norm_cdf(d2)
    if kind == "put":
        return strike * exp(-r_dom * t) * norm_cdf(-d2) - spot * exp(-r_for * t) * norm_cdf(-d1)
    raise ValueError("kind must be 'call' or 'put'")


# ---------------------------------------------------------------------------
# Deal and market inputs
# ---------------------------------------------------------------------------
@dataclass
class Deal:
    notional_usd: float = 2_000_000_000   # price of the target in USD
    t: float = 0.5                        # years until closing
    p_close: float = 0.80                 # probability the deal closes


@dataclass
class Market:
    spot: float = 1.38      # CAD per USD today (illustrative)
    r_cad: float = 0.0275   # CAD rate, continuously compounded (illustrative)
    r_usd: float = 0.0400   # USD rate (illustrative)
    vol: float = 0.07       # annual USD/CAD volatility (illustrative)


def simulate_spot(mkt: Market, t: float, n: int, seed: int = 42) -> np.ndarray:
    """
    USD/CAD at closing under geometric Brownian motion with the
    risk-neutral drift (r_cad - r_usd), so E[S_T] equals the forward.
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    drift = (mkt.r_cad - mkt.r_usd - 0.5 * mkt.vol**2) * t
    return mkt.spot * np.exp(drift + mkt.vol * sqrt(t) * z)


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------
def outcomes(deal: Deal, mkt: Market, s_t: np.ndarray,
             fwd_share: float, opt_share: float) -> dict:
    """
    CAD amounts at closing for one strategy.

    fwd_share: fraction of the notional hedged with the forward
    opt_share: fraction hedged with the call (strike = forward)

    Returns:
      cost_if_close  total CAD paid if the deal closes (purchase + hedge)
      pnl_if_break   hedge profit/loss in CAD if the deal is cancelled
      premium_cad    option premium, carried to the closing date
    """
    n_usd = deal.notional_usd
    fwd = forward_rate(mkt.spot, mkt.r_cad, mkt.r_usd, deal.t)
    call = garman_kohlhagen(mkt.spot, fwd, mkt.r_cad, mkt.r_usd, mkt.vol, deal.t)
    premium = opt_share * n_usd * call * exp(mkt.r_cad * deal.t)

    fwd_pnl = fwd_share * n_usd * (s_t - fwd)               # gains if S_T > F
    opt_payoff = opt_share * n_usd * np.maximum(s_t - fwd, 0.0)
    hedge_pnl = fwd_pnl + opt_payoff - premium

    cost_if_close = n_usd * s_t - hedge_pnl                  # pay spot, offset by hedge
    pnl_if_break = hedge_pnl                                 # no purchase, hedge stays
    return {"cost_if_close": cost_if_close, "pnl_if_break": pnl_if_break,
            "premium_cad": premium}


STRATEGIES = {
    "Unhedged": (0.0, 0.0),
    "Forward": (1.0, 0.0),
    "Option": (0.0, 1.0),
    "Half forward, half option": (0.5, 0.5),
}


def summary_table(deal: Deal, mkt: Market, s_t: np.ndarray,
                  seed: int = 7) -> pd.DataFrame:
    """
    Key risk numbers for every strategy, in CAD millions.

    'all: 95th pct loss' mixes both worlds: each simulation closes with
    probability p_close. The loss is the overrun above budget if the deal
    closes, or minus the hedge P&L if it breaks.
    """
    budget = deal.notional_usd * forward_rate(mkt.spot, mkt.r_cad, mkt.r_usd, deal.t)
    closes = np.random.default_rng(seed).random(len(s_t)) < deal.p_close
    rows = []
    for name, (f, o) in STRATEGIES.items():
        out = outcomes(deal, mkt, s_t, f, o)
        over = out["cost_if_close"] - budget
        brk = out["pnl_if_break"]
        rows.append({
            "strategy": name,
            "premium": out["premium_cad"] / 1e6,
            "close: avg overrun": over.mean() / 1e6,
            "close: 95th pct overrun": np.percentile(over, 95) / 1e6,
            "break: avg P&L": brk.mean() / 1e6,
            "break: 5th pct P&L": np.percentile(brk, 5) / 1e6,
            "all: 95th pct loss": np.percentile(np.where(closes, over, -brk), 95) / 1e6,
        })
    return pd.DataFrame(rows).set_index("strategy")


def loss_vs_close_probability(deal: Deal, mkt: Market, s_t: np.ndarray,
                              probs: np.ndarray, seed: int = 7) -> pd.DataFrame:
    """95th percentile loss for each strategy as the closing probability varies."""
    budget = deal.notional_usd * forward_rate(mkt.spot, mkt.r_cad, mkt.r_usd, deal.t)
    u = np.random.default_rng(seed).random(len(s_t))
    res = {}
    for name, (f, o) in STRATEGIES.items():
        out = outcomes(deal, mkt, s_t, f, o)
        over, brk = out["cost_if_close"] - budget, out["pnl_if_break"]
        res[name] = [np.percentile(np.where(u < p, over, -brk), 95) / 1e6 for p in probs]
    return pd.DataFrame(res, index=pd.Index(probs, name="p_close"))
