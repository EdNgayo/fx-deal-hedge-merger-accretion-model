"""
Merger model: is an acquisition accretive or dilutive to the buyer's EPS?

The buyer pays a premium over the target's share price, financed with a
mix of new shares and new debt. Pro forma EPS:

    EPS_new = (NI_A + NI_T + synergies x (1 - tax) - debt x rate x (1 - tax))
              / (shares_A + new shares issued)

The deal is accretive if EPS_new > EPS_A (the buyer's EPS on its own).

All company figures are hypothetical.
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Company:
    name: str
    net_income: float   # $M
    shares: float       # millions
    price: float        # $ per share

    @property
    def eps(self) -> float:
        return self.net_income / self.shares

    @property
    def market_cap(self) -> float:
        return self.shares * self.price

    @property
    def pe(self) -> float:
        return self.price / self.eps


@dataclass(frozen=True)
class DealTerms:
    premium: float = 0.30          # paid above the target's share price
    stock_share: float = 0.50      # fraction of the price paid in new shares
    synergies: float = 100.0       # pre-tax annual synergies, $M
    debt_rate: float = 0.06        # pre-tax interest rate on new debt
    tax_rate: float = 0.25


BUYER = Company("Buyer", net_income=1_200.0, shares=500.0, price=48.0)    # P/E 20
TARGET = Company("Target", net_income=150.0, shares=100.0, price=30.0)    # P/E 20


def purchase_price(target: Company, terms: DealTerms) -> float:
    """Equity price paid for the target, $M."""
    return target.market_cap * (1.0 + terms.premium)


def pro_forma_eps(buyer: Company, target: Company, terms: DealTerms) -> float:
    price = purchase_price(target, terms)
    new_shares = terms.stock_share * price / buyer.price
    new_debt = (1.0 - terms.stock_share) * price
    after_tax = 1.0 - terms.tax_rate
    income = (buyer.net_income + target.net_income
              + terms.synergies * after_tax
              - new_debt * terms.debt_rate * after_tax)
    return income / (buyer.shares + new_shares)


def accretion(buyer: Company, target: Company, terms: DealTerms) -> float:
    """Percentage change in the buyer's EPS. Positive = accretive."""
    return pro_forma_eps(buyer, target, terms) / buyer.eps - 1.0


def breakeven_synergies(buyer: Company, target: Company, terms: DealTerms) -> float:
    """
    Pre-tax synergies that make the deal exactly EPS-neutral:
        S* = [EPS_A x (shares_A + new) - NI_A - NI_T + debt x r x (1 - t)] / (1 - t)
    Negative means the deal is accretive even with no synergies.
    """
    price = purchase_price(target, terms)
    new_shares = terms.stock_share * price / buyer.price
    new_debt = (1.0 - terms.stock_share) * price
    after_tax = 1.0 - terms.tax_rate
    needed = (buyer.eps * (buyer.shares + new_shares)
              - buyer.net_income - target.net_income
              + new_debt * terms.debt_rate * after_tax)
    return needed / after_tax


def accretion_grid(buyer: Company, target: Company, terms: DealTerms,
                   premiums: np.ndarray, stock_shares: np.ndarray) -> pd.DataFrame:
    """Accretion (%) for every premium / stock-share combination."""
    grid = {
        s: [100 * accretion(buyer, target, replace(terms, premium=p, stock_share=s))
            for p in premiums]
        for s in stock_shares
    }
    return pd.DataFrame(grid, index=pd.Index(premiums, name="premium")).rename_axis(
        columns="stock_share")


def simulate_synergies(mean: float, sd: float, n: int, seed: int = 42) -> np.ndarray:
    """Synergies are uncertain. Normal draws, floored at zero (no negative synergies)."""
    rng = np.random.default_rng(seed)
    return np.maximum(rng.normal(mean, sd, n), 0.0)


def accretion_distribution(buyer: Company, target: Company, terms: DealTerms,
                           synergy_draws: np.ndarray) -> np.ndarray:
    """Accretion (%) for each simulated synergy outcome. Linear in synergies, so vectorised."""
    base = accretion(buyer, target, replace(terms, synergies=0.0))
    price = purchase_price(target, terms)
    new_shares = terms.stock_share * price / buyer.price
    per_dollar = (1.0 - terms.tax_rate) / (buyer.shares + new_shares) / buyer.eps
    return 100 * (base + synergy_draws * per_dollar)
