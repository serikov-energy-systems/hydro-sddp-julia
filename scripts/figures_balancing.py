"""Figures of the balancing study: cost of each market design against co-optimisation, and the water values."""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
ORDER = [("stochastic (benchmark)", 0.0, "stochastic clearing (benchmark)"),
         ("co-optimised", 0.997, "co-optimised, 99.7% requirement"), ("co-optimised", 0.99, "co-optimised, 99%"),
         ("reserve first, bids with start-up and minimum output", 0.99, "reserve first, unit-commitment bids"),
         ("reserve first, bids from marginal cost only", 0.99, "reserve first, marginal-cost bids"),
         ("energy first", 0.99, "energy first"), ("co-optimised", 0.95, "co-optimised, 95%")]

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (tag, title) in zip(axes, (("", "3,000 MW wind"), ("_wind6000", "6,000 MW wind"))):
    s = pd.read_csv(RES / f"balancing_summary{tag}.csv").set_index(["design", "quantile"])["expected_cost_mean"]
    bound = s[("perfect forecast (bound)", 0.0)]
    values = [100 * (s[(d, q)] / bound - 1) for d, q, _ in ORDER]
    ax.barh([label for *_, label in ORDER], values, color="#1f77b4")
    for i, v in enumerate(values):
        ax.text(v, i, f" {v:.1f}", va="center", fontsize=8)
    ax.set(title=title, xlabel="expected cost above perfect forecast (%)")
    ax.margins(x=0.15)
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig(FIG / "fig_balancing_designs.png", dpi=150)

fig, ax = plt.subplots(figsize=(8, 3))
for tag, label in (("", "3,000 MW wind"), ("_wind6000", "6,000 MW wind")):
    w = pd.read_csv(RES / f"balancing_water_values{tag}.csv")
    ax.plot(w.week, w.water_value, label=label)
ax.set(xlabel="week", ylabel="water value (EUR/MWh)", title="Water values of the aggregated reservoir at median filling")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig_balancing_water_values.png", dpi=150)
