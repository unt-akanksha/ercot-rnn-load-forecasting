"""Pull ERCOT (ERCO) hourly demand (D) and day-ahead forecast (DF) from EIA API v2.

Saves the rows exactly as returned to data/raw/ and a pull manifest (no key) to reports/.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
PAGE = 5000  # EIA API v2 max rows per request
PARAMS = {
    "frequency": "hourly",
    "data[0]": "value",
    "facets[respondent][]": "ERCO",
    "facets[type][]": ["D", "DF"],
    "sort[0][column]": "period",
    "sort[0][direction]": "asc",
    "sort[1][column]": "type",
    "sort[1][direction]": "asc",
    "length": PAGE,
}


def fetch_page(key: str, offset: int, retries: int = 3) -> dict:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(URL, params={**PARAMS, "offset": offset, "api_key": key}, timeout=120)
            if r.status_code == 200:
                return r.json()["response"]
            msg = f"HTTP {r.status_code}: {r.text.replace(key, '[REDACTED]')[:300]}"
        except requests.RequestException as e:
            msg = f"{type(e).__name__}: {str(e).replace(key, '[REDACTED]')}"
        print(f"  offset {offset} attempt {attempt} failed: {msg}")
        time.sleep(5 * attempt)
    raise SystemExit(f"Stopping: page at offset {offset} failed after {retries} attempts.")


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.environ["EIA_API_KEY"].strip()
    pulled_at = datetime.now(timezone.utc)

    first = fetch_page(key, 0)
    total = int(first["total"])
    rows = list(first["data"])
    print(f"API reports total={total:,} rows; pages={-(-total // PAGE)}")
    for offset in range(PAGE, total, PAGE):
        rows.extend(fetch_page(key, offset)["data"])
        if (offset // PAGE) % 10 == 0:
            print(f"  fetched {len(rows):,}/{total:,}")

    df = pd.DataFrame(rows)
    if len(df) != total:
        raise SystemExit(f"Row mismatch: got {len(df):,}, API total {total:,}. Not saving.")

    stamp = pulled_at.strftime("%Y%m%d")
    out = ROOT / "data" / "raw" / f"eia930_erco_D_DF_hourly_{stamp}.csv"
    df.to_csv(out, index=False)

    manifest = {
        "pulled_at_utc": pulled_at.isoformat(timespec="seconds"),
        "url": URL,
        "params": PARAMS,
        "api_total": total,
        "rows_saved": len(df),
        "columns": list(df.columns),
        "file": str(out.relative_to(ROOT)),
    }
    (ROOT / "reports" / "pull_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved {len(df):,} rows -> {out.relative_to(ROOT)}")
    print("Columns:", list(df.columns))


if __name__ == "__main__":
    main()
