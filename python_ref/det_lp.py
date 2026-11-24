"""Python reference of the deterministic weekly storage-hydro LP (scipy HiGHS), used to check the Julia/JuMP version.

Units: energy GWh, power GW, prices EUR/MWh, revenue million EUR.
Variables per week t and block b: turbine g[t,b], pumping p[t,b] (electricity), spill s[t]; level L[t] at the END of week t.
max  sum_t sum_b price[t,b] * (g - p) / 1000 + terminal_value * L[T] / 1000
s.t. L[t] = L[t-1] + inflow[t] - sum_b g[t,b] + eta * sum_b p[t,b] - s[t],  emin <= L <= emax,
     0 <= g <= pturb * hours[b],  0 <= p <= ppump * hours[b],  sum_b p[t,b] <= pump_week,  s >= 0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


def solve(prices, inflow, L0, hours, emin, emax, pturb, ppump, eta, terminal_value=0.0, end_min=None, pump_week=np.inf):
    prices = np.asarray(prices, float)
    inflow = np.asarray(inflow, float)
    T, B = prices.shape
    nv = T * (2 * B + 2)          # g(B), p(B), s, L per week

    def ig(t, b): return t * (2 * B + 2) + b
    def ip(t, b): return t * (2 * B + 2) + B + b
    def isp(t): return t * (2 * B + 2) + 2 * B
    def iL(t): return t * (2 * B + 2) + 2 * B + 1

    c = np.zeros(nv)
    lb = np.zeros(nv)
    ub = np.full(nv, np.inf)
    for t in range(T):
        for b in range(B):
            c[ig(t, b)] = -prices[t, b] / 1000.0
            c[ip(t, b)] = prices[t, b] / 1000.0
            ub[ig(t, b)] = pturb * hours[b]
            ub[ip(t, b)] = ppump * hours[b]
        lb[iL(t)], ub[iL(t)] = emin, emax
    c[iL(T - 1)] -= terminal_value / 1000.0
    if end_min is not None:
        lb[iL(T - 1)] = max(lb[iL(T - 1)], end_min)
    A = lil_matrix((T, nv))
    rhs = np.zeros(T)
    Aub = lil_matrix((T, nv)); bub = np.full(T, pump_week if np.isfinite(pump_week) else 1e12)
    for t in range(T):
        for b in range(B):
            Aub[t, ip(t, b)] = 1.0
    for t in range(T):
        A[t, iL(t)] = 1.0
        for b in range(B):
            A[t, ig(t, b)] = 1.0
            A[t, ip(t, b)] = -eta
        A[t, isp(t)] = 1.0
        if t > 0:
            A[t, iL(t - 1)] = -1.0
        rhs[t] = inflow[t] + (L0 if t == 0 else 0.0)
    res = linprog(c, A_eq=A.tocsr(), b_eq=rhs, A_ub=Aub.tocsr(), b_ub=bub, bounds=np.column_stack([lb, ub]), method="highs")
    assert res.status == 0, res.message
    x = res.x
    g = np.array([[x[ig(t, b)] for b in range(B)] for t in range(T)])
    p = np.array([[x[ip(t, b)] for b in range(B)] for t in range(T)])
    L = np.array([x[iL(t)] for t in range(T)])
    revenue = float(((g - p) * prices).sum() / 1000.0)
    return {"objective": -float(res.fun), "revenue": revenue, "g": g, "p": p, "L": L}


if __name__ == "__main__":
    case = json.loads(Path(sys.argv[1]).read_text())
    out = solve(case["prices"], case["inflow"], case["L0"], case["hours"], case["emin"], case["emax"],
                case["pturb"], case["ppump"], case["eta"], case.get("terminal_value", 0.0), case.get("end_min"), case.get("pump_week", float("inf")))
    print(json.dumps({"objective": out["objective"], "revenue": out["revenue"]}))
