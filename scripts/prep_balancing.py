"""Norwegian day-ahead forecast errors for the balancing study (ENTSO-E, bidding zones NO1 to NO5, 2023-2025).

    python scripts/prep_balancing.py

Writes data/derived/no_netload.csv: hourly load and onshore wind, day-ahead forecast and actual, summed over the
five zones (MW). The token is read from ENTSOE_TOKEN or ~/.entsoe_token and never written to disk.
"""

from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "no_balancing"
URL = "https://web-api.tp.entsoe.eu/api"
ZONES = {"NO1": "10YNO-1--------2", "NO2": "10YNO-2--------T", "NO3": "10YNO-3--------J",
         "NO4": "10YNO-4--------9", "NO5": "10Y1001A1001A48H"}
YEARS = (2023, 2024, 2025)
SERIES = {  # name: (documentType, processType, zone parameter, production type)
    "load_forecast": ("A65", "A01", "outBiddingZone_Domain", None),
    "load_actual": ("A65", "A16", "outBiddingZone_Domain", None),
    "wind_forecast": ("A69", "A01", "in_Domain", "B19"),
    "wind_actual": ("A75", "A16", "in_Domain", "B19"),
}


def token() -> str:
    return os.environ.get("ENTSOE_TOKEN") or (Path.home() / ".entsoe_token").read_text().strip()


def parse(xml: bytes) -> pd.Series:
    root = ET.fromstring(xml)
    ns = {"n": root.tag.split("}")[0].strip("{")}
    parts = []
    for ts in root.findall("n:TimeSeries", ns):
        if ts.find("n:outBiddingZone_Domain.mRID", ns) is not None and ts.find(".//n:psrType", ns) is not None:
            continue                                             # consumption of a generation unit
        curve = ts.find("n:curveType", ns)
        for p in ts.findall("n:Period", ns):
            start = pd.Timestamp(p.find("n:timeInterval/n:start", ns).text)
            end = pd.Timestamp(p.find("n:timeInterval/n:end", ns).text)
            step = {"PT15M": 15, "PT30M": 30, "PT60M": 60}[p.find("n:resolution", ns).text]
            index = pd.date_range(start, end, freq=f"{step}min", inclusive="left")
            values = pd.Series(index=range(1, len(index) + 1), dtype=float)
            for pt in p.findall("n:Point", ns):
                values[int(pt.find("n:position", ns).text)] = float(pt.find("n:quantity", ns).text)
            if curve is not None and curve.text == "A03":
                values = values.ffill()
            parts.append(pd.Series(values.iloc[: len(index)].to_numpy(), index=index))
    if not parts:
        return pd.Series(dtype=float)
    s = pd.concat(parts)
    return s[~s.index.duplicated()].sort_index()


def fetch(name: str, zone: str, year: int) -> pd.Series:
    path = RAW / f"{name}_{zone}_{year}.csv"
    if not path.exists():
        doc, process, domain, psr = SERIES[name]
        params = {"documentType": doc, "processType": process, domain: ZONES[zone],
                  "periodStart": f"{year}01010000", "periodEnd": f"{year + 1}01010000", "securityToken": token()}
        if psr:
            params["psrType"] = psr
        for attempt in range(7):
            try:
                r = requests.get(URL, params=params, timeout=180)
                if r.status_code == 200:
                    s = parse(r.content)
                    break
                if r.status_code == 400 and b"No matching data" in r.content:
                    s = pd.Series(dtype=float)
                    break
            except requests.RequestException:                    # not printed: the message would contain the token
                pass
            time.sleep(min(60, 3 * 2 ** attempt))
        else:
            raise RuntimeError(f"ENTSO-E request failed: {name} {zone} {year}")
        path.parent.mkdir(parents=True, exist_ok=True)
        s.rename("mw").to_csv(path, index_label="ts_utc")
        print(name, zone, year, len(s), flush=True)
    s = pd.read_csv(path, index_col=0)["mw"]
    s.index = pd.to_datetime(s.index, utc=True)
    return s


def main() -> None:
    columns, coverage = {}, []
    for name in SERIES:
        zones = []
        for zone in ZONES:
            s = pd.concat([fetch(name, zone, y) for y in YEARS])
            h = s.resample("h").mean() if len(s) else s
            coverage.append({"series": name, "zone": zone, "hours": int(h.notna().sum()) if len(h) else 0})
            if len(h):
                zones.append(h.rename(zone))
        z = pd.concat(zones, axis=1)
        share = z.notna().mean()
        used = share[share > 0.9].index                          # zones with a nearly complete series
        columns[name] = (z[used].sum(axis=1, min_count=len(used)), list(used))
    # forecast and actual must cover the same zones
    for kind in ("load", "wind"):
        common = sorted(set(columns[f"{kind}_forecast"][1]) & set(columns[f"{kind}_actual"][1]))
        print(kind, "zones used:", common)
        for side in ("forecast", "actual"):
            zones = []
            for zone in common:
                s = pd.concat([fetch(f"{kind}_{side}", zone, y) for y in YEARS])
                zones.append(s.resample("h").mean().rename(zone))
            columns[f"{kind}_{side}"] = (pd.concat(zones, axis=1).sum(axis=1, min_count=len(common)), common)
    out = pd.DataFrame({name: v[0] for name, v in columns.items()}).dropna()
    path = ROOT / "data" / "derived" / "no_netload.csv"
    out.round(1).to_csv(path, index_label="ts_utc")
    pd.DataFrame(coverage).to_csv(ROOT / "data" / "derived" / "no_coverage.csv", index=False)
    print(len(out), "hours", out.index.min(), out.index.max())
    print(out.describe().round(0).to_string())


if __name__ == "__main__":
    main()
