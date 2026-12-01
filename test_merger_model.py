"""Sanity checks. Run with:  python -m pytest"""

from dataclasses import replace

import numpy as np
import pytest

from merger_model import (
    BUYER, TARGET, Company, DealTerms, accretion, accretion_distribution,
    breakeven_synergies, pro_forma_eps,
)

T = DealTerms()


def test_all_cash_hand_calculation():
    # Debt 3,900 at 6% after 25% tax = 175.5; income 1,200 + 150 + 75 - 175.5 = 1,249.5
    t = replace(T, stock_share=0.0)
    assert pro_forma_eps(BUYER, TARGET, t) == pytest.approx(1_249.5 / 500)


def test_all_stock_hand_calculation():
    # New shares 3,900 / 48 = 81.25; income 1,200 + 150 + 75 = 1,425
    t = replace(T, stock_share=1.0)
    assert pro_forma_eps(BUYER, TARGET, t) == pytest.approx(1_425 / 581.25)


def test_breakeven_synergies_give_zero_accretion():
    for s in (0.0, 0.5, 1.0):
        t = replace(T, stock_share=s)
        t0 = replace(t, synergies=breakeven_synergies(BUYER, TARGET, t))
        assert accretion(BUYER, TARGET, t0) == pytest.approx(0.0, abs=1e-12)


def test_all_stock_same_pe_no_premium_no_synergies_is_neutral():
    # Equal P/E, no premium, no synergies, all stock: EPS unchanged
    target = Company("T", net_income=150.0, shares=100.0, price=30.0)
    t = DealTerms(premium=0.0, stock_share=1.0, synergies=0.0)
    assert accretion(BUYER, target, t) == pytest.approx(0.0, abs=1e-12)


def test_higher_premium_is_never_better():
    a = [accretion(BUYER, TARGET, replace(T, premium=p)) for p in (0.1, 0.3, 0.5)]
    assert a[0] > a[1] > a[2]


def test_vectorised_distribution_matches_direct_formula():
    draws = np.array([0.0, 47.0, 100.0, 180.0])
    fast = accretion_distribution(BUYER, TARGET, T, draws)
    slow = [100 * accretion(BUYER, TARGET, replace(T, synergies=s)) for s in draws]
    assert np.allclose(fast, slow)
