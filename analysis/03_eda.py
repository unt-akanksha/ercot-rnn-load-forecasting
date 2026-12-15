"""Rough EDA for the proposal: trend, daily/weekly/seasonal profiles, autocorrelation,
data-quality checks (DST hour, Winter Storm Uri), and simple benchmark errors on the last 365 days.

Reads the newest raw CSV (read-only). Writes figures to reports/figures/ and numbers to reports/eda.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
TZ = "America/Chicago"
# Reference palette, light mode (validated slots 1-3)
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
    "legend.frameon": False, "font.size": 10,
})


def load() -> pd.DataFrame:
    """Hourly frame indexed by UTC timestamp on a complete hourly grid, columns D and DF."""
    path = sorted((ROOT / "data" / "raw").glob("eia930_erco_D_DF_hourly_*.csv"))[-1]
    raw = pd.read_csv(path)
    raw["ts"] = pd.to_datetime(raw["period"], format="%Y-%m-%dT%H", utc=True)
    df = raw.pivot(index="ts", columns="type", values="value").astype(float)
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC", name="ts")
    return df.reindex(full)


def metrics(y: pd.Series, yhat: pd.Series) -> dict:
    m = y.notna() & yhat.notna()
    e = y[m] - yhat[m]
    return {"n_hours": int(m.sum()), "MAE": round(float(e.abs().mean()), 1),
            "RMSE": round(float(np.sqrt((e ** 2).mean())), 1),
            "MAPE_pct": round(float((e.abs() / y[m]).mean() * 100), 2)}


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print("  figure:", f"reports/figures/{name}")


def plot_trend(d: pd.Series) -> None:
    daily = d.tz_convert(TZ).resample("D").mean()
    roll = daily.rolling(30, center=True, min_periods=20).mean()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily / 1000, color=C1, alpha=0.35, linewidth=0.7, label="Daily average")
    ax.plot(roll.index, roll / 1000, color=C1, linewidth=1.6, label="30-day rolling average")
    ax.set_title("ERCOT daily average demand, 2019 to 2026")
    ax.set_ylabel("Demand (GWh per hour)")
    ax.legend(loc="upper left")
    save(fig, "01_daily_demand.png")


def plot_hourly_profile(local: pd.DataFrame) -> dict:
    weekend = local.index.day_of_week >= 5
    prof = local.groupby([np.where(weekend, "Weekend", "Weekday"), local.index.hour])["D"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(8, 4))
    for col, c in [("Weekday", C1), ("Weekend", C2)]:
        ax.plot(prof.index, prof[col] / 1000, color=c, marker="o", markersize=3, label=col)
        ax.annotate(col, (23, prof[col].iloc[-1] / 1000), xytext=(6, 0), textcoords="offset points",
                    color=INK2, va="center")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(0, 25.5)
    ax.set_title("Average demand by hour of day (Texas local time)")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Demand (GWh per hour)")
    ax.legend(loc="upper left")
    save(fig, "02_hourly_profile.png")
    return {"peak_hour_weekday": int(prof["Weekday"].idxmax()), "peak_hour_weekend": int(prof["Weekend"].idxmax()),
            "trough_hour_weekday": int(prof["Weekday"].idxmin()),
            "weekday_mean": round(float(local.loc[~weekend, "D"].mean()), 1),
            "weekend_mean": round(float(local.loc[weekend, "D"].mean()), 1)}


def plot_monthly(local: pd.DataFrame) -> dict:
    data = [local.loc[local.index.month == m, "D"].dropna() / 1000 for m in range(1, 13)]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot(data, tick_labels=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
               widths=0.55, showfliers=False, patch_artist=True,
               boxprops={"facecolor": C1, "alpha": 0.35, "edgecolor": C1},
               medianprops={"color": INK}, whiskerprops={"color": INK2}, capprops={"color": INK2})
    ax.set_title("Hourly demand by month, 2019 to 2026 (whiskers 1.5×IQR)")
    ax.set_ylabel("Demand (GWh per hour)")
    save(fig, "03_monthly_seasonality.png")
    mm = local.groupby(local.index.month)["D"].mean()
    return {"monthly_mean": {int(k): round(float(v), 1) for k, v in mm.items()}}


def plot_acf(d: pd.Series) -> dict:
    vals = acf(d.interpolate(limit=2).dropna(), nlags=336, fft=True)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(range(len(vals)), vals, color=C1)
    for lag in (24, 168):
        ax.axvline(lag, color=INK2, linewidth=0.6, linestyle="--")
        ax.annotate(f"{lag} h: {vals[lag]:.3f}", (lag, vals[lag]), xytext=(5, 8), textcoords="offset points", color=INK)
    ax.set_xticks(range(0, 337, 24))
    ax.set_title("Autocorrelation of hourly demand, lags up to 2 weeks")
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("Autocorrelation")
    save(fig, "04_autocorrelation.png")
    return {"acf_24h": round(float(vals[24]), 4), "acf_168h": round(float(vals[168]), 4)}


def yearly(d: pd.Series) -> dict:
    g = d.tz_convert(TZ).groupby(d.tz_convert(TZ).index.year)
    return {int(y): {"hours": int(s.notna().sum()), "mean": round(float(s.mean()), 1), "max": float(s.max())}
            for y, s in g if s.notna().sum() > 24 * 30}  # skip the 6 hours that fall in 2018 local time


def dst_check(df: pd.DataFrame) -> dict:
    """Hours of D present on each fall-back day (local day should have 25 hours)."""
    local = df["D"].dropna().tz_convert(TZ)
    counts = local.groupby(local.index.date).size()
    fallback = {str(d): int(n) for d, n in counts.items() if n != 24}
    d = df["D"].loc[df["D"].first_valid_index(): df["D"].last_valid_index()]
    missing = d.index[d.isna()]
    return {"local_days_not_24h": fallback,
            "missing_D_local": [t.tz_convert(TZ).isoformat() for t in missing]}


def uri_check(df: pd.DataFrame) -> dict:
    local = df.tz_convert(TZ)
    win = local.loc["2021-02-08":"2021-02-22"].resample("D").mean()
    return {str(i.date()): {"D_mean": round(float(r["D"]), 1), "DF_mean": round(float(r["DF"]), 1)}
            for i, r in win.iterrows()}


def benchmarks(df: pd.DataFrame) -> dict:
    d = df["D"]
    last = d.last_valid_index()
    test = df.loc[last - pd.Timedelta(days=365) + pd.Timedelta(hours=1): last]
    preds = {"naive_24h": d.shift(24).loc[test.index], "naive_168h": d.shift(168).loc[test.index],
             "ercot_DF": test["DF"]}
    y = test["D"]
    common = y.notna() & pd.concat(preds, axis=1).notna().all(axis=1)
    peak = common & (y >= y[common].quantile(0.95))
    out = {"window_utc": [test.index[0].isoformat(), last.isoformat()], "hours_in_window": len(test),
           "hours_all_available": int(common.sum())}
    for name, p in preds.items():
        out[name] = {"own_hours": metrics(y, p), "common_hours": metrics(y[common], p[common]),
                     "top5pct_demand_hours": metrics(y[peak], p[peak])}
    return out


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    local = df.tz_convert(TZ)
    out = {"hourly_profile": plot_hourly_profile(local), "monthly": plot_monthly(local),
           "acf": plot_acf(df["D"]), "yearly": yearly(df["D"]), "dst": dst_check(df),
           "uri_feb2021_daily": uri_check(df), "benchmarks_last365": benchmarks(df)}
    plot_trend(df["D"])
    (ROOT / "reports" / "eda.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
