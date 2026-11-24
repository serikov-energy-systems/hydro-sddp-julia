"""Download Austrian day-ahead prices (ENTSO-E A44, zone AT) 2019-2026 into data/raw (token from ~/.entsoe_token)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "at-power-adequacy" / "src"))
from atadeq import entsoe as e

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
AT = "10YAT-APG------L"
df = e.fetch("price_AT", {"documentType": "A44", "in_Domain": AT, "out_Domain": AT}, "2019-01-01", "2026-11-01", RAW)
print(df.shape, df.ts_utc.min(), df.ts_utc.max())
