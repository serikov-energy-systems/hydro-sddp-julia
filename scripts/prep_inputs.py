"""Prepare J1 inputs from at-power-adequacy (ENTSO-E 2019-2026, GloFAS rivers 1991-2025) and AT day-ahead prices.

Writes data/inflow_weekly.csv (observed + river-model weekly inflow, MWh) and data/prices_weekly.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

AT = Path.home() / "at-power-adequacy"
sys.path.insert(0, str(AT / "src"))
from atadeq import data, hydro, weather  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data"
RAW = AT / "data" / "raw"

gen = data.generation()
rivers = pd.concat([weather.load_river(n, *xy, RAW / "rivers") for n, xy in weather.RIVERS.items()], axis=1).dropna()
bal = hydro.weekly_balance(gen, data.reservoir())
m_in, norm_in, pred = hydro.inflow_model(bal, rivers, "2024-12-31")
wkq = rivers.resample("W-MON", label="left", closed="left").mean()
X = wkq / norm_in
model = pd.Series(m_in.predict(X.dropna()), index=X.dropna().index, name="inflow_model")
obs = bal["inflow"].rename("inflow_obs")
out = pd.concat([model, obs, bal["level"].rename("level_obs"), bal["net"].rename("net_obs")], axis=1).dropna(subset=["inflow_model"])
out.index.name = "week_start"
out.to_csv(OUT / "inflow_weekly.csv")
print(out.describe().round(0).to_string())
print("held-out check (2025+):", pred.corr().iloc[0, 1].round(3), "n", len(pred))

# ---- noise sets for the SDDP model: modelled weekly inflow (GWh) by week of year k, all weather years 1996-2025 ----
D = OUT / "derived"
D.mkdir(exist_ok=True)
nz = out["inflow_model"].dropna().to_frame("inflow_mwh")
nz["k"] = np.minimum((nz.index.dayofyear - 1) // 7, 51)
nz["year"] = nz.index.year
nz["inflow_gwh"] = nz["inflow_mwh"] / 1000.0
nz = nz[(nz.index >= "1997-01-01") & (nz.index < "2026-01-01")]
nz[["k", "year", "inflow_gwh"]].to_csv(D / "inflow_noise.csv")
print("noise sets:", nz.groupby("k").size().describe()[["min", "max"]].to_dict(), "mean annual inflow TWh:", round(nz["inflow_gwh"].sum() / nz["year"].nunique() / 1000, 2))
lv = out["level_obs"].dropna().to_frame("level_mwh")
lv["k"] = np.minimum((lv.index.dayofyear - 1) // 7, 51)
(lv.groupby("k")["level_mwh"].median() / 1000.0).rename("level_gwh").to_csv(D / "level_seasonal.csv")
net = out["net_obs"].dropna().to_frame("net_mwh")
net["k"] = np.minimum((net.index.dayofyear - 1) // 7, 51)
(net.groupby("k")["net_mwh"].median() / 1000.0).rename("net_gwh").to_csv(D / "net_seasonal.csv")
