"""Build the submission data set: one row per hour, ERCOT demand + ERCOT forecast + weather + calendar.

No scaling, no imputation: missing values stay empty. Reads raw files (read-only), writes
data/processed/ercot_hourly_dataset.csv and prints per-column coverage for the data dictionary.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/Chicago"
CITIES = ["houston", "dallas", "san_antonio", "austin"]


def read_openmeteo(path: Path) -> pd.DataFrame:
    h = json.loads(path.read_text())["hourly"]
    w = pd.DataFrame(h)
    w["ts"] = pd.to_datetime(w["time"], utc=True)
    return w.set_index("ts").drop(columns="time")


def main() -> None:
    raw = pd.read_csv(sorted((ROOT / "data" / "raw").glob("eia930_erco_D_DF_hourly_*.csv"))[-1])
    raw["ts"] = pd.to_datetime(raw["period"], format="%Y-%m-%dT%H", utc=True)
    eia = raw.pivot(index="ts", columns="type", values="value").astype(float)
    idx = pd.date_range(eia.index.min(), eia["D"].last_valid_index(), freq="h", tz="UTC", name="ts")
    out = pd.DataFrame(index=idx)
    local = idx.tz_convert(TZ)
    out["timestamp_utc"] = idx.strftime("%Y-%m-%dT%H:00Z")
    out["timestamp_local"] = [t.isoformat() for t in local]
    out["demand_mwh"] = eia["D"].reindex(idx)
    out["ercot_dayahead_forecast_mwh"] = eia["DF"].reindex(idx)

    era = {}
    for c in CITIES:
        w = read_openmeteo(next((ROOT / "data" / "raw" / "weather").glob(f"openmeteo_era5_{c}_*.json"))).reindex(idx)
        era[c] = w
        out[f"temp_c_{c}"] = w["temperature_2m"]
        out[f"dewpoint_c_{c}"] = w["dew_point_2m"]
        out[f"rh_pct_{c}"] = w["relative_humidity_2m"]
    out["temp_c_mean"] = pd.concat([era[c]["temperature_2m"] for c in CITIES], axis=1).mean(axis=1, skipna=False)
    out["dewpoint_c_mean"] = pd.concat([era[c]["dew_point_2m"] for c in CITIES], axis=1).mean(axis=1, skipna=False)
    out["rh_pct_mean"] = pd.concat([era[c]["relative_humidity_2m"] for c in CITIES], axis=1).mean(axis=1, skipna=False)

    fc = [read_openmeteo(p).reindex(idx) for p in sorted((ROOT / "data" / "raw" / "weather_forecast").glob("openmeteo_gfs_prevruns_*.json"))]
    assert len(fc) == 4
    for short, var in [("temp_c", "temperature_2m"), ("dewpoint_c", "dew_point_2m"), ("rh_pct", "relative_humidity_2m")]:
        for d in (1, 2):
            out[f"{short}_gfs_fc_day{d}_mean"] = pd.concat([f[f"{var}_previous_day{d}"] for f in fc], axis=1).mean(axis=1, skipna=False)

    hol = USFederalHolidayCalendar().holidays(start="2018-12-01", end="2027-01-31")
    out["local_hour"] = local.hour
    out["day_of_week"] = local.day_of_week  # 0 = Monday
    out["month"] = local.month
    out["is_weekend"] = (local.day_of_week >= 5).astype(int)
    out["is_us_federal_holiday"] = local.normalize().tz_localize(None).isin(hol).astype(int)

    dest = ROOT / "data" / "processed" / "ercot_hourly_dataset.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for c in ("demand_mwh", "ercot_dayahead_forecast_mwh"):
        out[c] = out[c].round().astype("Int64")  # EIA reports whole MWh
    wx = [c for c in out.columns if c.startswith(("temp_c", "dewpoint_c", "rh_pct"))]
    out[wx] = out[wx].round(2)  # source values have 1 decimal; 4-city means keep 2
    out.to_csv(dest, index=False)
    print(f"Saved {dest.relative_to(ROOT)}: {len(out):,} rows x {out.shape[1]} columns, {dest.stat().st_size / 1e6:.1f} MB")
    cov = pd.DataFrame({"non_null": out.notna().sum(), "missing": out.isna().sum()})
    first = {c: out.loc[out[c].notna(), "timestamp_utc"].iloc[0] for c in out.columns}
    last = {c: out.loc[out[c].notna(), "timestamp_utc"].iloc[-1] for c in out.columns}
    cov["first"], cov["last"] = pd.Series(first), pd.Series(last)
    print(cov.to_string())
    (ROOT / "reports" / "dataset_coverage.json").write_text(cov.to_json(orient="index", indent=2))


if __name__ == "__main__":
    main()
