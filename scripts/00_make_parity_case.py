"""Create fixed LP cases (52 and 520 weeks) from the fitted price model and solve them with scipy HiGHS: the reference for the Julia check."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python_ref"))
from det_lp import solve  # noqa: E402

pj = json.loads((ROOT / "data/derived/prices.json").read_text())
nz = pd.read_csv(ROOT / "data/derived/inflow_noise.csv")
lv = pd.read_csv(ROOT / "data/derived/level_seasonal.csv")
base, rho, shape, P, hours = np.array(pj["base_seasonal"]), np.array(pj["rho"]), np.array(pj["shape"]), np.array(pj["P"]), pj["hours"]
par = dict(emin=270.0, emax=2000.0, pturb=4.63, ppump=2.22, eta=0.75, pump_week=90.0)
rng = np.random.default_rng(11)
out = {}
for name, T in (("w52", 52), ("w520", 520)):
    reg = np.zeros(T, int); reg[0] = rng.integers(3)
    for t in range(1, T):
        reg[t] = rng.choice(3, p=P[reg[t - 1]])
    k = np.arange(T) % 52
    prices = np.array([[base[k[t]] * rho[reg[t]] * shape[k[t], b] for b in range(3)] for t in range(T)])
    inflow = np.array([rng.choice(nz.loc[nz.k == k[t], "inflow_gwh"].to_numpy()) for t in range(T)])
    L0 = float(lv.level_gwh[0])
    for tv in (0.0, 60.0):
        r = solve(prices, inflow, L0, hours, terminal_value=tv, **par)
        out[f"{name}_tv{int(tv)}"] = {"prices": prices.tolist(), "inflow": inflow.tolist(), "L0": L0, "hours": hours, "terminal_value": tv,
                                      **par, "objective": r["objective"], "revenue": r["revenue"], "L_end": float(r["L"][-1])}
        print(name, tv, round(r["objective"], 6), round(r["revenue"], 6), round(r["L"][-1], 3))
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "parity_cases.json").write_text(json.dumps(out))
