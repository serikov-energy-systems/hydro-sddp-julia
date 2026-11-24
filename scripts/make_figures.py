"""Figures for the README from results/*.csv (convergence, water values, strategy comparison, annual revenue distribution)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
F = Path(__file__).resolve().parents[1] / "figures"
F.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

c = pd.read_csv(R / "convergence.csv")
cmp_ = pd.read_csv(R / "compare_strategies.csv").set_index("strategy")
sddp = float(cmp_.loc["SDDP", "mean_meur_per_year"])
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.plot(c.iteration, c.bound / 10.0, label="upper bound from the cuts, divided by 10 (annual equivalent)")
ax.axhline(sddp, color="#e08a1e", label="simulated policy, mean of 300 ten-year paths")
ax.set_xlabel("iteration"); ax.set_ylabel("million EUR per year"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(F / "fig1_convergence.png", dpi=160); plt.close(fig)

w = pd.read_csv(R / "water_values.csv")
fig, axs = plt.subplots(1, 3, figsize=(8, 3), sharey=True)
for r, ax in zip((1, 2, 3), axs):
    for k, col in zip((1, 14, 27, 40), ("#1b6ca8", "#e08a1e", "#3a9d5d", "#9a4fa5")):
        d = w[(w.regime == r) & (w.week == k)]
        ax.plot(d.level_gwh, d.water_value, color=col, label=f"week {k}")
    ax.set_title(["low price regime", "middle regime", "high price regime"][r - 1]); ax.set_xlabel("stored energy, GWh")
axs[0].set_ylabel("water value, EUR/MWh"); axs[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(F / "fig2_water_values.png", dpi=160); plt.close(fig)

s = pd.read_csv(R / "compare_strategies.csv")
fig, ax = plt.subplots(figsize=(6, 3))
ax.barh(s.strategy[::-1], s.mean_meur_per_year[::-1], xerr=1.96 * s.se[::-1], color="#1b6ca8")
ax.set_xlabel("million EUR per year (10-year simulations, common paths)")
fig.tight_layout(); fig.savefig(F / "fig3_strategies.png", dpi=160); plt.close(fig)

a = pd.read_csv(R / "annual_revenue_paths.csv")
fig, ax = plt.subplots(figsize=(6, 3))
for col in a.columns:
    ax.hist(a[col], bins=40, histtype="step", label=col, density=True)
ax.set_xlabel("annual revenue, million EUR"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(F / "fig4_annual_revenue.png", dpi=160); plt.close(fig)
print("figures written")
