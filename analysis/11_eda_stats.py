"""EDA for the final report: descriptive statistics of the target, temperature-demand relationship,
correlations with weather, and stationarity tests (ADF, KPSS).

Writes reports/final/eda_stats.json and figures 05_demand_distribution.png, 06_temp_demand_curve.png.
"""
from __future__ import annotations

import importlib
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

style = importlib.import_module("03_eda")  # shared chart style and palette
FIG = H.ROOT / "reports" / "figures"
SEASON = {12: "Winter (DJF)", 1: "Winter (DJF)", 2: "Winter (DJF)", 3: "Spring (MAM)", 4: "Spring (MAM)", 5: "Spring (MAM)",
          6: "Summer (JJA)", 7: "Summer (JJA)", 8: "Summer (JJA)", 9: "Fall (SON)", 10: "Fall (SON)", 11: "Fall (SON)"}


def describe(s: pd.Series) -> dict:
    s = s.dropna()
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    return {"n": int(s.size), "mean": round(s.mean(), 1), "median": round(med, 1), "std": round(s.std(), 1),
            "q1": round(q1, 1), "q3": round(q3, 1), "iqr": round(q3 - q1, 1), "min": round(s.min(), 1), "max": round(s.max(), 1),
            "cv_pct": round(100 * s.std() / s.mean(), 2), "skewness": round(float(stats.skew(s)), 3),
            "excess_kurtosis": round(float(stats.kurtosis(s)), 3)}


def stationarity(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = adfuller(s, maxlag=48, autolag="AIC")
        kp = kpss(s, regression="c", nlags="auto")
    return {"series": label, "n": int(s.size),
            "ADF_stat": round(float(adf[0]), 3), "ADF_p": round(float(adf[1]), 4), "ADF_lags": int(adf[2]),
            "KPSS_stat": round(float(kp[0]), 3), "KPSS_p_bounded": round(float(kp[1]), 3)}


def main() -> None:
    df = H.load_frame()
    local = df.tz_convert(H.TZ)
    d = local["D"]
    out = {"overall": describe(d)}
    out["by_year"] = {int(y): describe(g) for y, g in d.groupby(d.index.year) if g.notna().sum() > 24 * 30}
    out["by_season"] = {k: describe(g) for k, g in d.groupby(d.index.month.map(SEASON))}
    out["weekday_vs_weekend"] = {("Weekend" if k else "Weekday"): describe(g) for k, g in d.groupby(d.index.day_of_week >= 5)}
    out["by_hour_mean"] = {int(h): round(v, 1) for h, v in d.groupby(d.index.hour).mean().items()}

    # Weather relationships (hourly, ERA5 4-city mean)
    w = local[["D", "temp", "dew", "rh"]].dropna()
    w["cdh"], w["hdh"] = np.maximum(w["temp"] - 18, 0), np.maximum(18 - w["temp"], 0)
    out["correlation_with_demand"] = {
        c: {"pearson": round(float(w["D"].corr(w[c])), 3), "spearman": round(float(w["D"].corr(w[c], method="spearman")), 3)}
        for c in ["temp", "dew", "rh", "cdh", "hdh"]}
    bins = np.arange(-12, 43, 2)
    w["tbin"] = pd.cut(w["temp"], bins)
    curve = w.groupby([w.index.year, "tbin"], observed=True)["D"].agg(["mean", "count"])
    min_temp = {}
    for y in (2019, 2022, 2025):
        c = curve.loc[y]
        c = c[c["count"] >= 30]
        min_temp[y] = float(c["mean"].idxmin().mid)
    out["temp_of_min_demand_C"] = min_temp

    # Stationarity
    daily = d.resample("D").mean()
    out["stationarity"] = [stationarity(d, "hourly demand"), stationarity(np.log(d).diff(), "hourly log demand, 1st difference"),
                           stationarity(daily, "daily mean demand"), stationarity(np.log(daily).diff(), "daily log demand, 1st difference")]

    # Figure 5: distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(d.dropna() / 1000, bins=80, color=style.C1, alpha=0.75, edgecolor=style.SURF, linewidth=0.3)
    for val, lab, ls, dx, ha in [(out["overall"]["mean"], "Mean", "-", 4, "left"),
                                 (out["overall"]["median"], "Median", "--", -4, "right")]:
        ax.axvline(val / 1000, color=style.INK, linewidth=1, linestyle=ls)
        ax.annotate(f"{lab} {val / 1000:.1f}", (val / 1000, ax.get_ylim()[1] * 0.92), xytext=(dx, 0),
                    textcoords="offset points", color=style.INK, fontsize=9, ha=ha)
    ax.set_title("Distribution of hourly ERCOT demand, 2019 to 2026")
    ax.set_xlabel("Demand (GWh per hour)")
    ax.set_ylabel("Number of hours")
    style.save(fig, "05_demand_distribution.png")

    # Figure 6: temperature-demand curve by year
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for y, col in zip((2019, 2022, 2025), (style.C1, style.C2, style.C3)):
        c = curve.loc[y]
        c = c[c["count"] >= 30]
        x = [iv.mid for iv in c.index]
        ax.plot(x, c["mean"] / 1000, color=col, marker="o", markersize=3, label=str(y))
        ax.annotate(str(y), (x[-1], c["mean"].iloc[-1] / 1000), xytext=(5, 0), textcoords="offset points", color=style.INK2, va="center")
    ax.set_title("Average hourly demand by temperature (four-city mean), selected years")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Demand (GWh per hour)")
    ax.legend(loc="upper center")
    style.save(fig, "06_temp_demand_curve.png")

    (H.ROOT / "reports" / "final").mkdir(parents=True, exist_ok=True)
    (H.ROOT / "reports" / "final" / "eda_stats.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "by_hour_mean"}, indent=1, default=str))


if __name__ == "__main__":
    main()
