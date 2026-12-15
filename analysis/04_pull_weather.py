"""Pull hourly ERA5 reanalysis weather from the Open-Meteo historical archive for four large Texas cities.

Open-Meteo: free for non-commercial / academic use, data under CC BY 4.0. Source model: ERA5 (0.25°).
Saves each city's response exactly as returned to data/raw/weather/ (UTC timestamps).
"""
from __future__ import annotations

import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive-api.open-meteo.com/v1/archive"
CITIES = {  # lat, lon (city centers)
    "houston": (29.7604, -95.3698),
    "dallas": (32.7767, -96.7970),
    "san_antonio": (29.4241, -98.4936),
    "austin": (30.2672, -97.7431),
}
START, END = "2019-01-01", "2026-10-31"
VARS = "temperature_2m,dew_point_2m,relative_humidity_2m"


def main() -> None:
    out_dir = ROOT / "data" / "raw" / "weather"
    out_dir.mkdir(parents=True, exist_ok=True)
    for city, (lat, lon) in CITIES.items():
        params = {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
                  "hourly": VARS, "models": "era5", "timezone": "GMT"}
        try:
            r = requests.get(URL, params=params, timeout=180)
        except requests.RequestException as e:
            raise SystemExit(f"{city}: request failed: {type(e).__name__}: {e}")
        if r.status_code != 200:
            raise SystemExit(f"{city}: HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        path = out_dir / f"openmeteo_era5_{city}_{START}_{END}.json"
        path.write_text(json.dumps(data))
        h = data["hourly"]
        temps = [t for t in h["temperature_2m"] if t is not None]
        print(f"{city}: grid ({data['latitude']}, {data['longitude']}), elev {data.get('elevation')} m, "
              f"{len(h['time'])} hours {h['time'][0]} -> {h['time'][-1]}, "
              f"null temps {len(h['time']) - len(temps)}, units {data['hourly_units']}")


if __name__ == "__main__":
    main()
