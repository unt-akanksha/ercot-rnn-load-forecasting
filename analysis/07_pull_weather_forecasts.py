"""Pull archived day-ahead weather FORECASTS (not actuals) from the Open-Meteo Previous Runs API.

Model: NCEP GFS (models=gfs_seamless). Variables with fixed lead offsets:
  *_previous_day1 = value predicted ~24 h before valid time, *_previous_day2 = ~48 h before.
Coverage checked 2026-10-31: temperature from 2021-04-01; dew point / humidity from 2024-01-19.
Same four cities as the ERA5 pull. Saves each response as returned to data/raw/weather_forecast/.
Open-Meteo: free for non-commercial / academic use, CC BY 4.0.
"""
from __future__ import annotations

import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
CITIES = {
    "houston": (29.7604, -95.3698),
    "dallas": (32.7767, -96.7970),
    "san_antonio": (29.4241, -98.4936),
    "austin": (30.2672, -97.7431),
}
START, END = "2021-04-01", "2026-10-31"
VARS = ",".join(f"{v}_previous_day{d}" for v in ("temperature_2m", "dew_point_2m", "relative_humidity_2m") for d in (1, 2))


def main() -> None:
    out_dir = ROOT / "data" / "raw" / "weather_forecast"
    out_dir.mkdir(parents=True, exist_ok=True)
    for city, (lat, lon) in CITIES.items():
        params = {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
                  "hourly": VARS, "models": "gfs_seamless", "timezone": "GMT"}
        try:
            r = requests.get(URL, params=params, timeout=300)
        except requests.RequestException as e:
            raise SystemExit(f"{city}: request failed: {type(e).__name__}: {e}")
        if r.status_code != 200:
            raise SystemExit(f"{city}: HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        (out_dir / f"openmeteo_gfs_prevruns_{city}_{START}_{END}.json").write_text(json.dumps(data))
        h = data["hourly"]
        nulls = {k: sum(x is None for x in v) for k, v in h.items() if k != "time"}
        print(f"{city}: grid ({data['latitude']}, {data['longitude']}), {len(h['time'])} h "
              f"{h['time'][0]} -> {h['time'][-1]}, nulls {nulls}")


if __name__ == "__main__":
    main()
