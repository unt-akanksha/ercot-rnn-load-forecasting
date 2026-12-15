"""Shared evaluation harness for the final model comparison.

Every model is scored on identical target hours:
- Forecast origin: 15:00 UTC (10:00 CDT / 09:00 CST) on day D-1; information up to the hour before the origin.
- Day-ahead scored hours: steps 14..37 after the origin = 05:00 UTC D .. 04:00 UTC D+1 (lead 15-38 h).
- Split: train < VAL_START, validation = 365 days (tuning / early stopping), test = last 365 days of demand.
- Weather at forecast time: GFS archived forecasts, day-1 lead for steps <= 23 and day-2 lead beyond
  (no look-ahead), bias-corrected with the validation-year mean (forecast - ERA5) error.
  Training uses actual ERA5 weather (perfect-forecast proxy), as no long forecast archive exists for all variables.

Predictions are saved in one long format: reports/final/preds/<model>.parquet with columns
origin_utc, ts_utc, lead_h, actual, pred.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/Chicago"
L_IN, H_OUT, ORIGIN_HOUR_UTC = 168, 38, 15
SCORE = slice(14, 38)  # day-ahead scored steps
DAY1_MAX_STEP = 23
WX = ["temp", "dew", "rh"]
PRED_DIR = ROOT / "reports" / "final" / "preds"


def _read_openmeteo(pattern: str) -> pd.DataFrame:
    frames = []
    for p in sorted((ROOT / "data" / "raw").glob(pattern)):
        w = pd.DataFrame(json.loads(p.read_text())["hourly"])
        w["ts"] = pd.to_datetime(w["time"], utc=True)
        frames.append(w.set_index("ts").drop(columns="time"))
    return pd.concat(frames).groupby(level=0).mean()  # equal-weight 4-city mean


def load_frame() -> pd.DataFrame:
    """Hourly UTC frame: D, D_filled, DF, ERA5 weather, GFS day-1/day-2 forecasts, calendar (local time)."""
    raw = pd.read_csv(sorted((ROOT / "data" / "raw").glob("eia930_erco_D_DF_hourly_*.csv"))[-1])
    raw["ts"] = pd.to_datetime(raw["period"], format="%Y-%m-%dT%H", utc=True)
    eia = raw.pivot(index="ts", columns="type", values="value").astype(float)
    idx = pd.date_range(eia.index.min(), eia["D"].last_valid_index(), freq="h", tz="UTC", name="ts")
    df = eia.reindex(idx)
    df["D_filled"] = df["D"].interpolate(limit=2)  # the single DST hour; used for inputs only

    era = _read_openmeteo("weather/openmeteo_era5_*.json").reindex(idx)
    fc = _read_openmeteo("weather_forecast/openmeteo_gfs_prevruns_*.json").reindex(idx)
    for short, var in zip(WX, ("temperature_2m", "dew_point_2m", "relative_humidity_2m")):
        df[short] = era[var]
        for d in (1, 2):
            df[f"{short}_fc{d}"] = fc[f"{var}_previous_day{d}"]

    local = idx.tz_convert(TZ)
    hol = USFederalHolidayCalendar().holidays(start="2018-12-01", end="2027-01-31")
    df["hour"] = local.hour
    df["dow"] = local.day_of_week
    df["month"] = local.month
    df["doy"] = local.day_of_year
    df["holiday"] = local.normalize().tz_localize(None).isin(hol).astype(float)
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * df["hour"] / 24), np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * df["dow"] / 7), np.cos(2 * np.pi * df["dow"] / 7)
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * df["doy"] / 365.25), np.cos(2 * np.pi * df["doy"] / 365.25)
    return df


def split_bounds(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    last = df["D"].last_valid_index()
    test_start = last - pd.Timedelta(days=365) + pd.Timedelta(hours=1)
    val_start = test_start - pd.Timedelta(days=365)
    return val_start, test_start, last


def forecast_bias(df: pd.DataFrame) -> dict[str, float]:
    """Validation-year mean (GFS forecast - ERA5) per variable and lead, in raw units."""
    val_start, test_start, _ = split_bounds(df)
    m = (df.index >= val_start) & (df.index < test_start)
    return {f"{c}_fc{d}": float((df.loc[m, f"{c}_fc{d}"] - df.loc[m, c]).mean()) for c in WX for d in (1, 2)}


def origins(df: pd.DataFrame, lo, hi, daily: bool, need_cols: list[str], h_out: int = H_OUT,
            score_start: int = SCORE.start) -> np.ndarray:
    """Origin indices (first forecast hour) whose scored hours fall in [lo, hi) with complete inputs."""
    idx = np.arange(L_IN, len(df) - h_out + 1)
    ts = df.index[idx]
    keep = (ts + pd.Timedelta(hours=score_start) >= lo) & (ts + pd.Timedelta(hours=h_out - 1) < hi)
    if daily:
        keep &= ts.hour == ORIGIN_HOUR_UTC
    need = ~df[need_cols].isna().any(axis=1).to_numpy()
    ok_y = df["D"].notna().to_numpy()
    return np.array([i for i in idx[keep] if need[i - L_IN:i + h_out].all() and ok_y[i:i + h_out].all()], dtype=int)


def test_origins(df: pd.DataFrame) -> np.ndarray:
    """The 358 daily test origins used by every day-ahead model (identical to analysis/08)."""
    _, test_start, last = split_bounds(df)
    cols = WX + [f"{c}_fc{d}" for c in WX for d in (1, 2)]
    return origins(df, test_start, last + pd.Timedelta(hours=1), daily=True, need_cols=cols)


def future_weather(df: pd.DataFrame, mode: str, bias: dict | None = None) -> pd.DataFrame:
    """Weather columns as seen at forecast time for each step, returned per absolute hour for day-1 and day-2.

    mode = "actual" -> ERA5; "forecast" -> GFS; "forecast_bc" -> GFS minus validation-year bias.
    Returns a frame with columns <var>_d1, <var>_d2 (identical when mode == "actual").
    """
    out = pd.DataFrame(index=df.index)
    for c in WX:
        for d in (1, 2):
            if mode == "actual":
                out[f"{c}_d{d}"] = df[c]
            else:
                b = bias.get(f"{c}_fc{d}", 0.0) if (mode == "forecast_bc" and bias) else 0.0
                out[f"{c}_d{d}"] = df[f"{c}_fc{d}"] - b
    return out


def score_index(orig: np.ndarray, steps: slice = SCORE) -> np.ndarray:
    """Matrix (n_origins, n_steps) of absolute hour indices for the scored steps."""
    return orig[:, None] + np.arange(steps.start, steps.stop)[None, :]


def save_preds(name: str, df: pd.DataFrame, orig: np.ndarray, pred: np.ndarray, steps: slice = SCORE) -> Path:
    """Save predictions (n_origins x n_steps) in the shared long format."""
    fut = score_index(orig, steps)
    lead = np.arange(steps.start, steps.stop) + 1
    out = pd.DataFrame({
        "origin_utc": np.repeat(df.index[orig], fut.shape[1]),
        "ts_utc": df.index[fut.ravel()],
        "lead_h": np.tile(lead, len(orig)),
        "actual": df["D"].to_numpy()[fut].ravel(),
        "pred": np.asarray(pred, dtype=float).ravel(),
    })
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"{name}.parquet"
    out.to_parquet(path)
    return path


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    e = actual - pred
    return {"n": int(e.size), "MAE": round(float(np.abs(e).mean()), 1), "RMSE": round(float(np.sqrt((e ** 2).mean())), 1),
            "MAPE_pct": round(float((np.abs(e) / actual).mean() * 100), 2), "bias": round(float(e.mean()), 1)}
