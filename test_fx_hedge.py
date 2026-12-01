"""Sanity checks. Run with:  python -m pytest"""

from math import exp

import numpy as np
import pytest

from fx_hedge import (
    Deal, Market, forward_rate, garman_kohlhagen, outcomes, simulate_spot,
)

MKT, DEAL = Market(), Deal()
F = forward_rate(MKT.spot, MKT.r_cad, MKT.r_usd, DEAL.t)


@pytest.fixture(scope="module")
def s_t():
    return simulate_spot(MKT, DEAL.t, 200_000)


def test_forward_below_spot_when_usd_rate_higher():
    # USD pays more interest, so USD trades at a forward discount
    assert F < MKT.spot


def test_put_call_parity():
    c = garman_kohlhagen(MKT.spot, F, MKT.r_cad, MKT.r_usd, MKT.vol, DEAL.t, "call")
    p = garman_kohlhagen(MKT.spot, F, MKT.r_cad, MKT.r_usd, MKT.vol, DEAL.t, "put")
    rhs = MKT.spot * exp(-MKT.r_usd * DEAL.t) - F * exp(-MKT.r_cad * DEAL.t)
    assert c - p == pytest.approx(rhs, abs=1e-12)


def test_simulated_spot_is_centred_on_forward(s_t):
    assert s_t.mean() == pytest.approx(F, rel=1e-3)


def test_monte_carlo_call_matches_formula(s_t):
    mc = np.exp(-MKT.r_cad * DEAL.t) * np.maximum(s_t - F, 0).mean()
    gk = garman_kohlhagen(MKT.spot, F, MKT.r_cad, MKT.r_usd, MKT.vol, DEAL.t)
    assert mc == pytest.approx(gk, rel=0.02)


def test_forward_locks_the_cost_if_deal_closes(s_t):
    out = outcomes(DEAL, MKT, s_t, fwd_share=1.0, opt_share=0.0)
    assert np.allclose(out["cost_if_close"], DEAL.notional_usd * F)


def test_option_loss_capped_at_premium(s_t):
    out = outcomes(DEAL, MKT, s_t, fwd_share=0.0, opt_share=1.0)
    budget = DEAL.notional_usd * F
    assert (out["cost_if_close"] - budget).max() == pytest.approx(out["premium_cad"])
    assert out["pnl_if_break"].min() == pytest.approx(-out["premium_cad"])
