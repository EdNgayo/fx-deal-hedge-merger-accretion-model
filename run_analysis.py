"""
Runs the merger analysis and saves results.

    python run_analysis.py
"""

from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from merger_model import (
    BUYER, TARGET, DealTerms, accretion, accretion_distribution,
    accretion_grid, breakeven_synergies, purchase_price, simulate_synergies,
)

SYN_MEAN, SYN_SD, N_SIMS = 100.0, 50.0, 10_000
PREMIUMS = np.round(np.arange(0.0, 0.61, 0.10), 2)
STOCK_SHARES = np.round(np.arange(0.0, 1.01, 0.25), 2)


def main():
    terms = DealTerms()
    lines = ["=" * 66,
             f"Buyer:  EPS ${BUYER.eps:.2f}, P/E {BUYER.pe:.0f}, market cap ${BUYER.market_cap:,.0f}M",
             f"Target: EPS ${TARGET.eps:.2f}, P/E {TARGET.pe:.0f}, market cap ${TARGET.market_cap:,.0f}M",
             f"Base deal: {terms.premium:.0%} premium (price ${purchase_price(TARGET, terms):,.0f}M), "
             f"{terms.stock_share:.0%} stock, ${terms.synergies:.0f}M synergies",
             f"  Accretion: {100 * accretion(BUYER, TARGET, terms):+.2f}%",
             "",
             "By financing mix (30% premium):",
             f"  {'stock %':>8} {'accretion':>10} {'no synergies':>13} {'breakeven synergies':>20}"]
    for s in STOCK_SHARES:
        t = replace(terms, stock_share=s)
        lines.append(f"  {s:>8.0%} {100 * accretion(BUYER, TARGET, t):>+9.2f}% "
                     f"{100 * accretion(BUYER, TARGET, replace(t, synergies=0)):>+12.2f}% "
                     f"{breakeven_synergies(BUYER, TARGET, t):>17.1f} $M")

    # Grid: accretion by premium x stock share
    grid = accretion_grid(BUYER, TARGET, terms, PREMIUMS, STOCK_SHARES)
    grid.round(2).to_csv("accretion_grid.csv")

    # Monte Carlo on synergies
    draws = simulate_synergies(SYN_MEAN, SYN_SD, N_SIMS)
    dist = accretion_distribution(BUYER, TARGET, terms, draws)
    prob = {s: (accretion_distribution(BUYER, TARGET, replace(terms, stock_share=s), draws) > 0).mean()
            for s in STOCK_SHARES}
    lines += ["",
              f"Synergies uncertain: normal(mean ${SYN_MEAN:.0f}M, sd ${SYN_SD:.0f}M), floored at 0, "
              f"{N_SIMS:,} draws",
              f"  Base deal accretive in {(dist > 0).mean():.1%} of scenarios; "
              f"5th pct {np.percentile(dist, 5):+.2f}%, median {np.median(dist):+.2f}%",
              "  Probability accretive by stock share: "
              + ", ".join(f"{s:.0%} stock {p:.1%}" for s, p in prob.items()),
              "=" * 66]
    text = "\n".join(lines)
    print(text)
    with open("summary.txt", "w") as f:
        f.write(text + "\n")

    # ---- Chart 1: heatmap -----------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 5))
    vals = grid.to_numpy()
    lim = np.abs(vals).max()
    im = ax.imshow(vals, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto", origin="lower")
    ax.set_xticks(range(len(STOCK_SHARES)), [f"{s:.0%}" for s in STOCK_SHARES])
    ax.set_yticks(range(len(PREMIUMS)), [f"{p:.0%}" for p in PREMIUMS])
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:+.1f}%", ha="center", va="center", fontsize=9)
    ax.set_xlabel("Share of the price paid in stock")
    ax.set_ylabel("Premium paid over target share price")
    ax.set_title(f"EPS accretion / dilution (synergies ${terms.synergies:.0f}M)")
    fig.colorbar(im, ax=ax, label="Change in buyer EPS (%)")
    fig.tight_layout()
    fig.savefig("accretion_heatmap.png", dpi=150)

    # ---- Chart 2: Monte Carlo distribution ---------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(dist, bins=60, color="C0", alpha=0.8)
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("Change in buyer EPS (%)")
    ax.set_ylabel("Simulations")
    ax.set_title(f"Base deal with uncertain synergies: accretive in {(dist > 0).mean():.0%} of scenarios")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("synergy_monte_carlo.png", dpi=150)
    print("Saved summary.txt, accretion_grid.csv, accretion_heatmap.png and synergy_monte_carlo.png")


if __name__ == "__main__":
    main()
