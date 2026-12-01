# Merger Model: Is the Deal Accretive or Dilutive?

When a company buys another, one of the first questions is what happens to the buyer's **earnings per share (EPS)**. If EPS goes up, the deal is *accretive*; if it goes down, it is *dilutive*. This project builds that calculation in Python, shows how it depends on the premium paid and the financing mix, and then treats synergies as uncertain to get a **probability** that the deal is accretive.

![EPS accretion by premium and financing mix](accretion_heatmap.png)

## Set-up

Hypothetical companies, both trading at a P/E of 20.

| | Buyer | Target |
|---|---:|---:|
| Net income | $1,200M | $150M |
| Shares | 500M | 100M |
| Share price | $48 | $30 |
| EPS | $2.40 | $1.50 |
| Market cap | $24,000M | $3,000M |

Base deal: **30% premium** ($3,900M price), **50% paid in new shares, 50% in new debt** at 6%, **$100M** of pre-tax synergies a year, 25% tax rate.

## Method

**Pro forma EPS.** New shares are issued at the buyer's price; the rest is borrowed:

$$
\text{EPS}_{new} = \frac{NI_A + NI_T + S (1 - t) - D \cdot r (1 - t)}{N_A + \frac{s \cdot P}{p_A}}
$$

where $S$ is synergies, $D = (1 - s) P$ is new debt, $s$ is the share paid in stock, $P$ is the purchase price and $p_A$ is the buyer's share price.

**Breakeven synergies.** Setting $\text{EPS}_{new} = \text{EPS}_A$ and solving for $S$:

$$
S^* = \frac{\text{EPS}_A \left(N_A + \frac{s P}{p_A}\right) - NI_A - NI_T + D \cdot r (1 - t)}{1 - t}
$$

**Uncertain synergies.** Announced synergies are a forecast. I draw 10,000 values from a normal distribution (mean $100M, standard deviation $50M), floored at zero, and compute EPS accretion for each.

## Results

**Base deal: +3.06% accretive.** By financing mix, at a 30% premium:

| Stock share | Accretion | With no synergies | Breakeven synergies |
|---:|---:|---:|---:|
| 0% | +4.13% | -2.12% | $34.0M |
| 25% | +3.57% | -2.43% | $40.5M |
| 50% | +3.06% | -2.72% | $47.0M |
| 75% | +2.59% | -2.98% | $53.5M |
| 100% | +2.15% | -3.23% | $60.0M |

**With uncertain synergies,** the base deal is accretive in **85.1%** of scenarios (median +3.03%, 5th percentile -1.77%). The probability falls from 90.1% with all cash to 78.6% with all stock.

![Distribution of EPS accretion with uncertain synergies](synergy_monte_carlo.png)

The spike at the left edge is the 2.3% of draws where synergies were floored at zero.

Full output: [`summary.txt`](summary.txt) and [`accretion_grid.csv`](accretion_grid.csv).

## What I took from it

- **It comes down to yields.** The deal is accretive when the earnings you buy, per dollar paid, beat what the financing costs per dollar. At a 30% premium the buyer gets (150 + 75) / 3,900 = 5.8% in after-tax earnings (target income plus after-tax synergies, over the price). Debt costs 6% x (1 - 0.25) = 4.5% after tax. Stock costs the buyer's earnings yield, 1 / 20 = 5%. Both are below 5.8%, so the deal is accretive either way, and more so with debt.
- **That is why the 60% premium row splits.** At a 60% premium the earnings yield drops to 4.7%. That still beats debt (4.5%) but not stock (5%), so the all-cash deal stays accretive while the all-stock deal turns dilutive.
- **Without synergies, this deal is dilutive in every financing mix.** The price only works if at least $34M to $60M of synergies actually show up.
- **Accretion isn't the same as value.** Debt makes the deal look better on EPS, but it adds leverage and risk that EPS ignores. A deal can be accretive and still overpaid.

## Simplifications

- Synergies are fully realised in year one; in practice they phase in over several years.
- No transaction fees, financing fees, or purchase price accounting (goodwill, asset write-ups).
- The buyer's share price doesn't react to the announcement.
- Synergy draws are normal and independent of everything else.

## Run it

```bash
pip install -r requirements.txt
python run_analysis.py      # writes summary, grid and both charts
python -m pytest            # 6 checks, including two hand-calculated cases
```

## Files

```
merger_model.py           companies, deal terms, pro forma EPS, breakeven, Monte Carlo
run_analysis.py           runs everything and saves outputs
test_merger_model.py      tests
accretion_heatmap.png     accretion by premium and stock share
synergy_monte_carlo.png   distribution of accretion with uncertain synergies
accretion_grid.csv        heatmap values
summary.txt               console output
```

## Next steps

- Phase synergies in over three years and show year-by-year accretion.
- Add transaction fees and the interest lost on any cash used.
- Use real companies from a public deal and compare with the accretion banks reported.
