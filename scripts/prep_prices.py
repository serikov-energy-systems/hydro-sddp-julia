"""Build the price model of J1 from Austrian day-ahead prices: seasonal base, three regimes, block shapes, Markov chain.

Weekly stage with three load blocks (hours per week): peak = Mon-Fri 08-20 local (60 h), shoulder = Mon-Fri 06-08 and 20-22
plus Sat-Sun 08-20 (44 h), off-peak = the rest (64 h). Week of year k = min((day of year - 1) // 7, 51), as in at-power-adequacy.

    python scripts/prep_prices.py [first_year]      # default 2019; 2023 gives the 'current market' sensitivity
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived"
DER.mkdir(parents=True, exist_ok=True)
FIRST = int(sys.argv[1]) if len(sys.argv) > 1 else 2019
TAG = "" if FIRST == 2019 else f"_{FIRST}"
HOURS = [60.0, 44.0, 64.0]
B = 3

p = pd.read_parquet(next((ROOT / "data" / "raw").glob("price_AT_*.parquet")))
p["ts_utc"] = pd.to_datetime(p["ts_utc"], utc=True)
s = p.groupby("ts_utc")["value"].mean().sort_index()
s = s.resample("h").mean().dropna()
loc = s.tz_convert("Europe/Vienna")
wd, hr = loc.index.dayofweek, loc.index.hour
blk = np.where((wd < 5) & (hr >= 8) & (hr < 20), 0, np.where(((wd < 5) & (((hr >= 6) & (hr < 8)) | ((hr >= 20) & (hr < 22)))) | ((wd >= 5) & (hr >= 8) & (hr < 20)), 1, 2))
df = pd.DataFrame({"price": loc.to_numpy(), "block": blk}, index=loc.index.tz_localize(None))
df["week"] = df.index.to_period("W-SUN").start_time          # Monday of the week
g = df.groupby(["week", "block"])["price"].mean().unstack()
cnt = df.groupby("week")["price"].count()
g = g[cnt >= 160]                                              # complete weeks only
g.columns = ["peak", "shoulder", "off"]
g["base"] = (g[["peak", "shoulder", "off"]] * HOURS).sum(axis=1) / 168.0
g = g[g.index.year >= FIRST]
g["k"] = np.minimum((g.index.dayofyear - 1) // 7, 51)
g["year"] = g.index.year

lp = np.log(g["base"].clip(lower=5.0))
seas_raw = lp.groupby(g["k"]).mean()
ext = pd.concat([seas_raw.iloc[-2:], seas_raw, seas_raw.iloc[:2]])
seas = ext.rolling(5, center=True).mean().iloc[2:-2]            # circular 5-week smoothing
seas.index = range(52)
g["seas"] = g["k"].map(np.exp(seas))
g["ratio"] = g["base"].clip(lower=5.0) / g["seas"]
q = g["ratio"].quantile([1 / 3, 2 / 3]).to_numpy()
g["regime"] = np.where(g["ratio"] <= q[0], 0, np.where(g["ratio"] <= q[1], 1, 2))
rho = g.groupby("regime")["ratio"].mean().to_numpy()
# block shapes by week of year (smoothed circularly), median ratio of block price to base price, weeks with base > 10 only
ok = g[g["base"] > 10.0]
shape = np.zeros((52, B))
for j, c in enumerate(["peak", "shoulder", "off"]):
    r = (ok[c] / ok["base"]).groupby(ok["k"]).median().reindex(range(52)).interpolate(limit_direction="both")
    e = pd.concat([r.iloc[-2:], r, r.iloc[:2]]).rolling(5, center=True).mean().iloc[2:-2]
    shape[:, j] = e.to_numpy()
shape = shape / ((shape * np.array(HOURS)).sum(axis=1, keepdims=True) / 168.0)      # hour-weighted mean = 1
# Markov chain on consecutive weeks (Laplace smoothing)
reg = g["regime"].to_numpy()
cons = (np.diff(g.index.to_numpy()) == np.timedelta64(7, "D"))
Pm = np.ones((3, 3))
for a, b_, ok_ in zip(reg[:-1], reg[1:], cons):
    if ok_:
        Pm[a, b_] += 1
Pm = Pm / Pm.sum(axis=1, keepdims=True)
w, v = np.linalg.eig(Pm.T)
stat = np.real(v[:, np.argmax(np.real(w))]); stat = stat / stat.sum()
init = np.bincount(reg, minlength=3) / len(reg)

out = {"first_year": FIRST, "n_weeks": int(len(g)), "hours": HOURS, "base_seasonal": np.exp(seas).tolist(), "rho": rho.tolist(),
       "shape": shape.tolist(), "P": Pm.tolist(), "stationary": stat.tolist(), "init": init.tolist(),
       "ratio_quantiles": q.tolist(), "mean_base_hist": float(g["base"].mean()),
       "mean_base_model": float((np.exp(seas).mean()) * float(stat @ rho))}
(DER / f"prices{TAG}.json").write_text(json.dumps(out, indent=1))
g.to_csv(DER / f"prices_weekly{TAG}.csv")
print(json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) and k != "shape" and k != "base_seasonal" else v) for k, v in out.items() if k not in ("shape", "base_seasonal")}, indent=1))
print("regime counts", np.bincount(reg), "years", g.index.year.min(), g.index.year.max())
# link to inflow: correlation of weekly price anomaly with observed inflow anomaly
inf = pd.read_csv(DER.parent / "inflow_weekly.csv", index_col=0, parse_dates=True)
j = g.join(inf[["inflow_obs", "inflow_model"]], how="inner").dropna(subset=["inflow_obs"])
kk = j["k"]
j["inf_anom"] = j["inflow_obs"] / j["inflow_obs"].groupby(kk).transform("mean")
print("corr(log price ratio, inflow anomaly) obs:", round(float(np.corrcoef(np.log(j["ratio"]), j["inf_anom"])[0, 1]), 3), "n", len(j))
