"""Confirm EIA API route, facets, and data types for ERCOT before pulling data.

Read-only metadata calls. Saves redacted responses to reports/eia_metadata.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://api.eia.gov/v2"
ROUTE = "electricity/rto/region-data"


def redact(obj: Any, key: str) -> Any:
    """Remove the API key from any nested structure (EIA echoes request params)."""
    if isinstance(obj, dict):
        return {k: ("[REDACTED]" if k == "api_key" else redact(v, key)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v, key) for v in obj]
    if isinstance(obj, str):
        return obj.replace(key, "[REDACTED]")
    return obj


def get(path: str, key: str) -> dict:
    try:
        r = requests.get(f"{BASE}/{path}", params={"api_key": key}, timeout=60)
    except requests.RequestException as e:
        raise SystemExit(f"Request failed: {type(e).__name__}: {str(e).replace(key, '[REDACTED]')}")
    if r.status_code != 200:
        raise SystemExit(f"HTTP {r.status_code} on {path}: {r.text.replace(key, '[REDACTED]')[:500]}")
    return redact(r.json(), key)


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.environ["EIA_API_KEY"].strip()

    route = get(f"{ROUTE}/", key)["response"]
    respondents = get(f"{ROUTE}/facet/respondent/", key)["response"]
    types = get(f"{ROUTE}/facet/type/", key)["response"]

    print("Route id:", route.get("id"), "|", route.get("name"))
    print("Frequencies:", [(f["id"], f.get("format"), f.get("description")) for f in route.get("frequency", [])])
    print("Facets:", [f["id"] for f in route.get("facets", [])])
    print("Data columns:", {k: v.get("units") for k, v in route.get("data", {}).items()})
    print("Period range:", route.get("startPeriod"), "->", route.get("endPeriod"))
    print("Type facet values:", [(t["id"], t.get("name")) for t in types.get("facets", [])])
    erco = [r for r in respondents.get("facets", []) if r["id"].startswith("ERC") or "ERCOT" in str(r.get("name"))]
    print("ERCOT respondent matches:", [(r["id"], r.get("name")) for r in erco])

    out = ROOT / "reports" / "eia_metadata.json"
    out.write_text(json.dumps({"route": route, "type_facet": types, "ercot_respondents": erco}, indent=2))
    print("Saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
