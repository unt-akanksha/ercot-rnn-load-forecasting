# %% [markdown]
# # Forecasting ERCOT Hourly Electricity Demand with Recurrent Neural Networks
#
# **Author:** Akanksha Tiwari
# **Course:** ADTA 5560 Section 410 - Recurrent Neural Networks for Sequence Data (Fall 2026 8W2)
#
# This notebook is the end-to-end analysis behind the final report: data acquisition, data preparation,
# exploratory data analysis, the forecasting setup, every model (naive baselines, ERCOT's own forecast,
# LightGBM, SARIMAX, LSTM, GRU, and an LSTM with attention), and the evaluation.
#
# **Analytics questions**
# 1. Using only public data, how accurately can recurrent neural networks forecast ERCOT's hourly demand for
#    the next day, when the forecast is made at 10:00 the day before with real weather forecasts?
# 2. Do RNNs beat strong non-neural alternatives (gradient boosting, SARIMAX) given the same information and
#    the same tuning budget, and how close do they come to ERCOT's own operational day-ahead forecast?
# 3. Where do the models fail (extreme heat and cold, lead time, months), and how much accuracy is lost at a
#    week-ahead horizon without weather forecasts?

# %% [markdown]
# ## 0. How to run this notebook
#
# * Run from the project root or from `notebooks/`. Raw data is read from `data/raw/` and never modified.
# * `PULL_DATA = False` uses the data frozen on 2026-10-31. Setting it to `True` downloads fresh data
#   (requires `EIA_API_KEY` in `.env`; the key is never printed).
# * `RETRAIN = False` loads the saved tuning logs and test predictions produced by the same code
#   (`reports/final/`). All tables, statistical tests, and figures below are recomputed from those predictions.
#   Setting it to `True` reruns every hyperparameter search and model fit (about 3 hours on an Apple M-series GPU);
#   a full run of that path from empty output folders reproduced every saved output (checked 2026-12-05).
# * On macOS, PyTorch and LightGBM ship separate OpenMP runtimes, and the kernel crashes if both start worker
#   threads in one process. So with `RETRAIN = True` on macOS, LightGBM runs single-threaded (`LGBM_JOBS = 1`) and
#   PyTorch's CPU work runs on one thread (section 10); the neural networks still train on the GPU. Retrained
#   LightGBM numbers can differ in the last digit from the saved multi-threaded run.

# %%
# ---- Run switches (the only settings a reader needs to change) ----
PULL_DATA = False  # True = download fresh raw data from EIA and Open-Meteo (needs EIA_API_KEY in .env)
RETRAIN = False    # True = rerun all tuning and training (~3 h); False = load the saved logs and predictions
LGBM_JOBS = 1      # LightGBM threads; keep 1 on macOS so LightGBM and PyTorch can share this process

# %% [markdown]
# ## 1. Setup

# %%
# Standard library
import json                      # read/write the saved logs and results (.json)
import os                        # read the EIA API key from the environment
import time                      # time the model fits
import warnings                  # silence statsmodels convergence chatter during SARIMAX fits
from pathlib import Path         # portable file paths

# Third-party libraries (versions pinned in requirements.txt)
import matplotlib.pyplot as plt                                  # figures
import numpy as np                                               # arrays and math
import pandas as pd                                              # tables and time series
from pandas.tseries.holiday import USFederalHolidayCalendar       # U.S. federal holiday dates
from scipy import stats                                          # skewness, kurtosis, t distribution
from statsmodels.stats.diagnostic import acorr_ljungbox          # Ljung-Box residual autocorrelation test
from statsmodels.tsa.stattools import acf, adfuller, kpss        # autocorrelation and stationarity tests

# Project folders. The notebook works when started from the project root or from notebooks/.
ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
RAW = ROOT / "data" / "raw"          # raw downloads, read-only
FIG = ROOT / "reports" / "figures"   # saved figures
OUT = ROOT / "reports" / "final"     # tuning logs and results.json
PRED_DIR = OUT / "preds"             # hourly test-set predictions of every model (.parquet)
for p in (FIG, OUT, PRED_DIR):
    p.mkdir(parents=True, exist_ok=True)  # create output folders if missing
TZ = "America/Chicago"  # Texas local time, used for calendar features and plots
pd.set_option("display.width", 160)       # wider printed tables
pd.set_option("display.max_columns", 30)

# Chart style: one categorical palette, light grid, no top/right spines
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
    "legend.frameon": False, "font.size": 10,
})


def save(fig, name: str) -> None:
    """Save a figure to reports/figures/ and show it inline."""
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.show()


print("project root:", ROOT)

# %% [markdown]
# ## 2. Data acquisition
#
# | Source | What | Access |
# |---|---|---|
# | U.S. EIA Hourly Electric Grid Monitor (EIA-930), API v2 route `electricity/rto/region-data` | ERCOT (`ERCO`) hourly demand `D` (target) and ERCOT's day-ahead demand forecast `DF` (benchmark), UTC | free API key |
# | Open-Meteo historical archive, ERA5 reanalysis | hourly temperature, dew point, relative humidity for Houston, Dallas, San Antonio, Austin | free, CC BY 4.0 |
# | Open-Meteo Previous Runs API, NCEP GFS | archived weather **forecasts** made about 1 and 2 days ahead, same cities and variables | free, CC BY 4.0 |
#
# The cell below re-downloads everything only when `PULL_DATA = True`. Files are saved exactly as returned.

# %%
# The four largest load centers inside the ERCOT region (latitude, longitude); weather is averaged over them.
CITIES = {"houston": (29.7604, -95.3698), "dallas": (32.7767, -96.7970),
          "san_antonio": (29.4241, -98.4936), "austin": (30.2672, -97.7431)}


def pull_eia() -> Path:
    """Download ERCOT hourly demand (D) and ERCOT's day-ahead forecast (DF) from the EIA API v2."""
    import requests                      # imported here so the notebook runs without it when PULL_DATA = False
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")           # the API key lives only in .env and is never printed
    key = os.environ["EIA_API_KEY"].strip()
    url = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
    # Query: hourly values for respondent ERCO, types D and DF, sorted by time; the API returns 5,000 rows per page
    params = {"frequency": "hourly", "data[0]": "value", "facets[respondent][]": "ERCO", "facets[type][]": ["D", "DF"],
              "sort[0][column]": "period", "sort[0][direction]": "asc", "sort[1][column]": "type",
              "sort[1][direction]": "asc", "length": 5000}
    rows, offset, total = [], 0, None
    while total is None or offset < total:  # page through the result set
        r = requests.get(url, params={**params, "offset": offset, "api_key": key}, timeout=120)
        if r.status_code != 200:
            # Never echo the key: redact it from any error text
            raise RuntimeError(f"HTTP {r.status_code}: {r.text.replace(key, '[REDACTED]')[:300]}")
        resp = r.json()["response"]
        total = int(resp["total"])           # total number of rows available
        rows.extend(resp["data"])
        offset += 5000
    # Save exactly as returned (long format: one row per hour and type), stamped with the download date
    out = RAW / f"eia930_erco_D_DF_hourly_{pd.Timestamp.now(tz='UTC'):%Y%m%d}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def pull_openmeteo(kind: str) -> None:
    """Download hourly weather for the four cities: 'era5' = actual (reanalysis), otherwise archived GFS forecasts."""
    import requests
    if kind == "era5":
        # Actual weather (ERA5 reanalysis) from the historical archive
        url, sub, start, model = "https://archive-api.open-meteo.com/v1/archive", "weather", "2019-01-01", "era5"
        variables = "temperature_2m,dew_point_2m,relative_humidity_2m"
        name = "openmeteo_era5_{city}_{start}_{end}.json"
    else:
        # Weather forecasts as issued 1 and 2 days before each hour (what a forecaster really knew)
        url, sub, start, model = "https://previous-runs-api.open-meteo.com/v1/forecast", "weather_forecast", "2021-04-01", "gfs_seamless"
        variables = ",".join(f"{v}_previous_day{d}" for v in ("temperature_2m", "dew_point_2m", "relative_humidity_2m") for d in (1, 2))
        name = "openmeteo_gfs_prevruns_{city}_{start}_{end}.json"
    end = "2026-10-31"  # data frozen on this date
    (RAW / sub).mkdir(parents=True, exist_ok=True)
    for city, (lat, lon) in CITIES.items():
        r = requests.get(url, params={"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
                                      "hourly": variables, "models": model, "timezone": "GMT"}, timeout=300)
        r.raise_for_status()  # stop on any HTTP error
        (RAW / sub / name.format(city=city, start=start, end=end)).write_text(r.text)  # save the raw JSON unchanged


if PULL_DATA:
    print("EIA ->", pull_eia())
    pull_openmeteo("era5")
    pull_openmeteo("gfs")
# List the raw files the rest of the notebook reads
print("raw files:", sorted(str(p.relative_to(RAW)) for p in RAW.rglob("*.*")))

# %% [markdown]
# ## 3. Data preparation
#
# One hourly UTC frame with:
# * `D` (demand, MWh) and `DF` (ERCOT day-ahead forecast) pivoted from the EIA long format onto a complete hourly grid.
#   `D_filled` interpolates at most 2 consecutive missing hours and is used **only as a model input**, never as a target.
# * ERA5 weather (`temp`, `dew`, `rh`) and GFS forecasts made 1 and 2 days ahead (`*_fc1`, `*_fc2`), each the
#   equal-weight mean of the four cities.
# * Calendar features in Texas local time (hour, day of week, month, day of year, U.S. federal holidays, and
#   their sine/cosine encodings).

# %%
WX = ["temp", "dew", "rh"]  # short names used in this notebook: temperature (°C), dew point (°C), relative humidity (%)
WX_API = ("temperature_2m", "dew_point_2m", "relative_humidity_2m")  # matching Open-Meteo variable names


def read_openmeteo(pattern: str) -> pd.DataFrame:
    """Read every city file matching `pattern` and return the hourly equal-weight average of the four cities."""
    frames = []
    for p in sorted(RAW.glob(pattern)):
        w = pd.DataFrame(json.loads(p.read_text())["hourly"])  # the JSON holds one list per variable
        w["ts"] = pd.to_datetime(w["time"], utc=True)          # timestamps are GMT/UTC
        frames.append(w.set_index("ts").drop(columns="time"))
    return pd.concat(frames).groupby(level=0).mean()  # equal-weight 4-city mean


def load_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the single hourly UTC modeling frame from the raw files (demand, ERCOT forecast, weather, calendar)."""
    # 1) EIA demand: newest download, long format -> one column per type (D = demand, DF = ERCOT forecast)
    raw = pd.read_csv(sorted(RAW.glob("eia930_erco_D_DF_hourly_*.csv"))[-1])
    raw["ts"] = pd.to_datetime(raw["period"], format="%Y-%m-%dT%H", utc=True)
    eia = raw.pivot(index="ts", columns="type", values="value").astype(float)
    # 2) Complete hourly grid from the first hour to the last observed demand hour, so gaps become visible NaNs
    idx = pd.date_range(eia.index.min(), eia["D"].last_valid_index(), freq="h", tz="UTC", name="ts")
    df = eia.reindex(idx)
    # Model inputs may not contain gaps: fill at most 2 missing hours by interpolation (never used as a target)
    df["D_filled"] = df["D"].interpolate(limit=2)
    # 3) Weather: actual (ERA5) and forecasts issued 1 and 2 days ahead (GFS), aligned to the same grid
    era = read_openmeteo("weather/openmeteo_era5_*.json").reindex(idx)
    fc = read_openmeteo("weather_forecast/openmeteo_gfs_prevruns_*.json").reindex(idx)
    for short, var in zip(WX, WX_API):
        df[short] = era[var]                                    # e.g. temp = actual temperature
        for d in (1, 2):
            df[f"{short}_fc{d}"] = fc[f"{var}_previous_day{d}"]  # e.g. temp_fc1 = forecast made ~1 day earlier
    # 4) Calendar features in Texas local time (demand follows local clocks, not UTC)
    local = idx.tz_convert(TZ)
    hol = USFederalHolidayCalendar().holidays(start="2018-12-01", end="2027-01-31")
    df["hour"], df["dow"], df["month"], df["doy"] = local.hour, local.day_of_week, local.month, local.day_of_year
    df["holiday"] = local.normalize().tz_localize(None).isin(hol).astype(float)  # 1.0 on federal holidays
    # Sine/cosine encodings make cyclic features continuous (hour 23 is next to hour 0)
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * df["hour"] / 24), np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * df["dow"] / 7), np.cos(2 * np.pi * df["dow"] / 7)
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * df["doy"] / 365.25), np.cos(2 * np.pi * df["doy"] / 365.25)
    return df, raw


df, raw = load_frame()
print(f"raw EIA rows: {len(raw):,} ({raw['type'].value_counts().to_dict()})")
print(f"hourly frame: {len(df):,} hours, {df.index[0]} -> {df.index[-1]} (UTC)")
# Quick summary of the main columns (count, mean, std, quartiles)
df[["D", "DF", "temp", "dew", "rh", "temp_fc1", "temp_fc2", "dew_fc1", "rh_fc1"]].describe().round(1).T

# %% [markdown]
# ### 3.1 Data quality checks

# %%
d_span = df["D"].loc[df["D"].first_valid_index():]  # demand from its first observed hour onward
missing_D = d_span.index[d_span.isna()]             # hours with no demand value
# Hours per local calendar day: 23 or 25 on daylight-saving change days, 24 otherwise
local_counts = df["D"].dropna().tz_convert(TZ).groupby(df["D"].dropna().tz_convert(TZ).index.date).size()
# One table of the key data-quality facts
quality = pd.Series({
    "hours on the grid": len(df),
    "missing demand hours": len(missing_D),
    "missing demand hour (local time)": ", ".join(t.tz_convert(TZ).isoformat() for t in missing_D),
    "zero or negative demand values": int((df["D"] <= 0).sum()),
    "missing ERCOT forecast (DF) hours": int(df["DF"].isna().sum()),
    "local days with 23 h / 25 h (DST changes)": f"{int((local_counts == 23).sum())} / {int((local_counts == 25).sum())}",
    "ERA5 temperature missing hours": int(df["temp"].isna().sum()),
    "GFS day-1 temperature available from": str(df["temp_fc1"].first_valid_index()),
    "GFS day-1 dew point available from": str(df["dew_fc1"].first_valid_index()),
})
display(quality.to_frame("value"))

# Winter Storm Uri (Feb 2021): recorded demand falls far below ERCOT's own forecast because load was shed
uri = df.tz_convert(TZ).loc["2021-02-12":"2021-02-19", ["D", "DF"]].resample("D").mean().round(0)
uri["D minus DF"] = uri["D"] - uri["DF"]
uri

# %% [markdown]
# **Data quality summary.** Demand is complete except one hour (a daylight-saving fall-back hour in
# November 2021), which is interpolated for model inputs and excluded from scoring. There are no zero or
# negative values. ERCOT's forecast `DF` has gaps, so every comparison with ERCOT uses only hours where both
# demand and `DF` exist. ERA5 is published with a delay of about five days, so the last 140 hours
# (from 2026-10-26 UTC) have no actual weather; test scoring therefore ends on 2026-10-25. During Winter Storm
# Uri (15 to 19 February 2021) recorded daily-average demand sat as much as 22,050 MWh below ERCOT's forecast
# (16 February) because load was shed; recorded demand there is not true demand. Those days fall in the
# training period only and are kept, since they are a real part of the grid's history.

# %% [markdown]
# ## 4. Exploratory data analysis
#
# ### 4.1 Central tendency and dispersion of the target (hourly demand, MWh)

# %%
# Meteorological seasons: month number -> season label
SEASON = {12: "Winter (DJF)", 1: "Winter (DJF)", 2: "Winter (DJF)", 3: "Spring (MAM)", 4: "Spring (MAM)", 5: "Spring (MAM)",
          6: "Summer (JJA)", 7: "Summer (JJA)", 8: "Summer (JJA)", 9: "Fall (SON)", 10: "Fall (SON)", 11: "Fall (SON)"}


def describe(s: pd.Series) -> dict:
    """Central tendency (mean, median) and dispersion (SD, IQR, range, CV, skewness, excess kurtosis) of a series."""
    s = s.dropna()
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])  # quartiles
    return {"n": int(s.size), "mean": s.mean(), "median": med, "std": s.std(), "IQR": q3 - q1,
            "min": s.min(), "max": s.max(), "CV %": 100 * s.std() / s.mean(),           # CV = SD relative to the mean
            "skewness": float(stats.skew(s)), "excess kurtosis": float(stats.kurtosis(s))}  # 0 = normal-like tails


local = df.tz_convert(TZ)  # the same frame indexed in Texas local time
dl = local["D"]            # hourly demand (the target), local time
# Groups to describe: all hours, each year (with at least 30 days of data), each season, weekday vs weekend
groups = {"All hours": dl}
groups.update({str(y): g for y, g in dl.groupby(dl.index.year) if g.notna().sum() > 24 * 30})
groups.update({k: g for k, g in dl.groupby(dl.index.month.map(SEASON))})
groups.update({("Weekend" if k else "Weekday"): g for k, g in dl.groupby(dl.index.day_of_week >= 5)})
desc = pd.DataFrame({k: describe(v) for k, v in groups.items()}).T  # one row per group
# Display with thousands separators and sensible decimals
desc.style.format({c: "{:,.1f}" for c in ["mean", "median", "std", "IQR", "min", "max"]} |
                  {"n": "{:,.0f}", "CV %": "{:.2f}", "skewness": "{:.3f}", "excess kurtosis": "{:.3f}"})

# %% [markdown]
# **Interpretation.**
# * **Center.** The average hour uses about 49,838 MWh; the median (47,428 MWh) is lower than the mean, so a
#   minority of very high hours pulls the mean up. The distribution is right-skewed (skewness 0.79): demand is
#   bounded below by base load but has a long upper tail driven by heat.
# * **Spread.** The standard deviation is 11,752 MWh and the middle half of hours spans 15,635 MWh (IQR);
#   relative variability (CV) is about 24%. Errors of 1,000 to 2,000 MWh are therefore small relative to the
#   natural swing of demand, which is why the comparison uses naive baselines and ERCOT's own forecast as anchors.
# * **Growth.** The annual mean rose from 43,798 MWh (2019) to 55,713 MWh (2025), about 27%, and 2026 to date
#   averages 59,727 MWh. A model trained on raw MWh will under-forecast the test year; this drives the level
#   normalization used by every model below.
# * **Seasons.** Summer has the highest center (mean 59,864 MWh) and the widest spread (IQR 17,682 MWh) but an
#   almost symmetric shape. Winter has a low center and the tightest IQR (9,073 MWh) but the heaviest tail
#   (skewness 0.97, excess kurtosis 1.57): most winter hours are calm, and rare cold snaps create extreme peaks.
#   This is exactly where forecasts struggle later.
# * **Week.** Weekdays average 1,818 MWh more than weekends, a smaller effect than season or hour of day.

# %%
# Figure 01: daily average demand with a 30-day rolling mean (shows growth and seasonality)
daily = dl.resample("D").mean()                                    # local-day averages
roll = daily.rolling(30, center=True, min_periods=20).mean()      # smoothed trend
fig, ax = plt.subplots(figsize=(11, 4))
# Divide by 1,000 to plot in GWh per hour (= average GW)
ax.plot(daily.index, daily / 1000, color=C1, alpha=0.35, linewidth=0.7, label="Daily average")
ax.plot(roll.index, roll / 1000, color=C1, linewidth=1.6, label="30-day rolling average")
ax.set_title("ERCOT daily average demand, 2019 to 2026")
ax.set_ylabel("Demand (GWh per hour)")
ax.legend(loc="upper left")
save(fig, "01_daily_demand.png")

# %%
# Figure 05: histogram of hourly demand with the mean and median marked (right skew: mean > median)
overall = desc.loc["All hours"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(dl.dropna() / 1000, bins=80, color=C1, alpha=0.75, edgecolor=SURF, linewidth=0.3)
# Draw and label a vertical line for the mean (solid) and the median (dashed)
for val, lab, ls, dx, ha in [(overall["mean"], "Mean", "-", 4, "left"), (overall["median"], "Median", "--", -4, "right")]:
    ax.axvline(val / 1000, color=INK, linewidth=1, linestyle=ls)
    ax.annotate(f"{lab} {val / 1000:.1f}", (val / 1000, ax.get_ylim()[1] * 0.92), xytext=(dx, 0),
                textcoords="offset points", color=INK, fontsize=9, ha=ha)
ax.set_title("Distribution of hourly ERCOT demand, 2019 to 2026")
ax.set_xlabel("Demand (GWh per hour)")
ax.set_ylabel("Number of hours")
save(fig, "05_demand_distribution.png")

# %% [markdown]
# ### 4.2 Daily, weekly, and seasonal cycles

# %%
# Figure 02: average demand by local hour of day, weekdays vs weekends (the daily cycle)
weekend = local.index.day_of_week >= 5   # Saturday = 5, Sunday = 6
prof = local.groupby([np.where(weekend, "Weekend", "Weekday"), local.index.hour])["D"].mean().unstack(0)
fig, ax = plt.subplots(figsize=(8, 4))
for col, c in [("Weekday", C1), ("Weekend", C2)]:
    # Plot each profile and label it at its right end
    ax.plot(prof.index, prof[col] / 1000, color=c, marker="o", markersize=3, label=col)
    ax.annotate(col, (23, prof[col].iloc[-1] / 1000), xytext=(6, 0), textcoords="offset points", color=INK2, va="center")
ax.set_xticks(range(0, 24, 3))
ax.set_xlim(0, 25.5)
ax.set_title("Average demand by hour of day (Texas local time)")
ax.set_xlabel("Hour of day")
ax.set_ylabel("Demand (GWh per hour)")
ax.legend(loc="upper left")
save(fig, "02_hourly_profile.png")
# Hours of the daily maximum and minimum
print("peak hour (weekday, weekend):", int(prof["Weekday"].idxmax()), int(prof["Weekend"].idxmax()),
      "| trough hour (weekday):", int(prof["Weekday"].idxmin()))

# %%
# Figure 03: box plot of hourly demand by month (the seasonal cycle; outliers hidden for readability)
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
fig, ax = plt.subplots(figsize=(9, 4))
ax.boxplot([local.loc[local.index.month == m, "D"].dropna() / 1000 for m in range(1, 13)], tick_labels=months,
           widths=0.55, showfliers=False, patch_artist=True,
           boxprops={"facecolor": C1, "alpha": 0.35, "edgecolor": C1}, medianprops={"color": INK},
           whiskerprops={"color": INK2}, capprops={"color": INK2})
ax.set_title("Hourly demand by month, 2019 to 2026 (whiskers 1.5×IQR)")
ax.set_ylabel("Demand (GWh per hour)")
save(fig, "03_monthly_seasonality.png")

# %%
# Figure 04: autocorrelation of hourly demand up to 2 weeks (336 h); peaks at 24 h and 168 h show the
# daily and weekly cycles. Small gaps are interpolated first because acf() needs a complete series.
acf_vals = acf(df["D"].interpolate(limit=2).dropna(), nlags=336, fft=True)
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(range(len(acf_vals)), acf_vals, color=C1)
for lag in (24, 168):  # mark and label the daily and weekly lags
    ax.axvline(lag, color=INK2, linewidth=0.6, linestyle="--")
    ax.annotate(f"{lag} h: {acf_vals[lag]:.3f}", (lag, acf_vals[lag]), xytext=(5, 8), textcoords="offset points", color=INK)
ax.set_xticks(range(0, 337, 24))
ax.set_title("Autocorrelation of hourly demand, lags up to 2 weeks")
ax.set_xlabel("Lag (hours)")
ax.set_ylabel("Autocorrelation")
save(fig, "04_autocorrelation.png")

# %% [markdown]
# Demand peaks at 18:00 and bottoms out at 04:00 local time on both weekdays and weekends. The autocorrelation
# is 0.957 at 24 hours and 0.864 at 168 hours: yesterday's and last week's same hour carry most of the signal,
# which is why the naive baselines use them and why the RNN encoder sees the full previous week (168 hours).
# Summer months have both the highest level and the widest spread.

# %% [markdown]
# ### 4.3 Weather and demand

# %%
w = local[["D", "temp", "dew", "rh"]].dropna().copy()  # hours with both demand and actual weather
# Degree-hours: distance above (cooling) or below (heating) an 18 °C comfort point
w["cdh"], w["hdh"] = np.maximum(w["temp"] - 18, 0), np.maximum(18 - w["temp"], 0)
# Linear (Pearson) and rank (Spearman) correlation of demand with each weather variable
corr = pd.DataFrame({c: {"Pearson": w["D"].corr(w[c]), "Spearman": w["D"].corr(w[c], method="spearman")}
                     for c in ["temp", "dew", "rh", "cdh", "hdh"]}).T.round(3)
corr.index = ["Temperature", "Dew point", "Relative humidity", "Cooling degree-hours (base 18 °C)", "Heating degree-hours (base 18 °C)"]
display(corr)

# Figure 06: average demand in 2 °C temperature bands for three years (the U-shaped weather response)
w["tbin"] = pd.cut(w["temp"], np.arange(-12, 43, 2))
curve = w.groupby([w.index.year, "tbin"], observed=True)["D"].agg(["mean", "count"])
fig, ax = plt.subplots(figsize=(8, 4.2))
for y, col in zip((2019, 2022, 2025), (C1, C2, C3)):
    c = curve.loc[y]
    c = c[c["count"] >= 30]  # keep bands with at least 30 hours so averages are stable
    x = [iv.mid for iv in c.index]
    ax.plot(x, c["mean"] / 1000, color=col, marker="o", markersize=3, label=str(y))
    ax.annotate(str(y), (x[-1], c["mean"].iloc[-1] / 1000), xytext=(5, 0), textcoords="offset points", color=INK2, va="center")
    print(f"{y}: demand lowest near {c['mean'].idxmin().mid:.0f} °C")
ax.set_title("Average hourly demand by temperature (four-city mean), selected years")
ax.set_xlabel("Temperature (°C)")
ax.set_ylabel("Demand (GWh per hour)")
ax.legend(loc="upper center")
save(fig, "06_temp_demand_curve.png")

# %% [markdown]
# The temperature-demand relationship is U-shaped with its minimum near 17 °C in every year shown: demand rises
# with air conditioning above it and with electric heating below it. Raw temperature therefore understates the
# link (Pearson 0.58); cooling degree-hours, which measure distance above the comfort point, reach 0.78. The
# curve also shifts upward every year (demand growth), so the same temperature produces more demand in 2025 than
# in 2019. Weather enters every model, and models must handle a moving level.

# %% [markdown]
# ### 4.4 Stationarity
#
# The Augmented Dickey-Fuller (ADF) test has a unit root as its null; KPSS has stationarity as its null. Using
# both avoids relying on one test's power.

# %%
def stationarity(s: pd.Series, label: str) -> dict:
    """Run ADF (null: unit root) and KPSS (null: stationary around a constant) on one series."""
    s = s.dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # KPSS warns when its p-value hits the table bounds
        a = adfuller(s, maxlag=48, autolag="AIC", result_object=False)  # lag order chosen by AIC, up to 48
        k = kpss(s, regression="c", nlags="auto")
    return {"series": label, "n": s.size, "ADF stat": round(a[0], 3), "ADF p": round(a[1], 4),
            "KPSS stat": round(k[0], 3), "KPSS p (bounded 0.01-0.10)": round(k[1], 3)}


# Test levels and log first differences, hourly and daily
stat_tbl = pd.DataFrame([stationarity(dl, "hourly demand"), stationarity(np.log(dl).diff(), "hourly log demand, 1st difference"),
                         stationarity(daily, "daily mean demand"), stationarity(np.log(daily).diff(), "daily log demand, 1st difference")])
stat_tbl

# %% [markdown]
# ADF rejects a unit root for demand levels, yet KPSS rejects stationarity: the series is neither a pure random
# walk nor stationary around a constant, consistent with strong seasonality plus a growth trend. Log first
# differences pass both tests. Consequences: SARIMAX is fitted on log demand with one regular difference
# (d = 1), and the neural and tree models remove the level by dividing by the mean of the previous 168 hours.

# %% [markdown]
# ## 5. Forecasting setup (identical for every model)
#
# * **Forecast origin:** 15:00 UTC (10:00 CDT) on day D-1, using data up to the hour before. EIA does not publish
#   when ERCOT issues its forecast, so this is a conservative, leak-free choice.
# * **Scored hours:** steps 14 to 37 after the origin (lead times 15 to 38 hours), the same 24 UTC hours every day
#   (05:00 to 04:00 UTC): local day D from midnight to midnight in summer, 23:00 on D-1 to 22:00 on D in winter.
# * **Split:** training before the validation year; validation = the 365 days before the test year (used for all
#   tuning and early stopping); test = the last 365 days (2025-11-01 to 2026-10-25 scored hours).
# * **Weather at forecast time:** archived GFS forecasts, the day-1 forecast for steps up to 23 and day-2 beyond,
#   bias-corrected with the mean (forecast minus ERA5) error of the validation year only. Models are trained on
#   ERA5 actual weather because no forecast archive covers all variables before 2024.
# * **Level normalization:** demand inputs and targets are divided by the mean demand of the 168 hours before the origin.

# %%
# L_IN = hours of history the models see (one week); H_OUT = hours forecast from the origin (to the end of day D);
# ORIGIN_HOUR_UTC = forecasts are issued at 15:00 UTC = 10:00 CDT on day D-1
L_IN, H_OUT, ORIGIN_HOUR_UTC = 168, 38, 15
SCORE = slice(14, 38)  # steps 14..37 after the origin (lead 15..38 h): day D in summer, 23:00 D-1 to 22:00 D in winter
DAY1_MAX_STEP = 23     # steps up to 23 use the 1-day-ahead weather forecast, later steps the 2-day-ahead one


def split_bounds(df):
    """Return (validation start, test start, last demand hour): test = last 365 days, validation = the 365 before."""
    last = df["D"].last_valid_index()
    test_start = last - pd.Timedelta(days=365) + pd.Timedelta(hours=1)
    return test_start - pd.Timedelta(days=365), test_start, last


def forecast_bias(df) -> dict:
    """Validation-year mean (GFS forecast - ERA5) per variable and lead."""
    val_start, test_start, _ = split_bounds(df)
    m = (df.index >= val_start) & (df.index < test_start)  # validation year only, so the test year is never used
    return {f"{c}_fc{d}": float((df.loc[m, f"{c}_fc{d}"] - df.loc[m, c]).mean()) for c in WX for d in (1, 2)}


def origins(df, lo, hi, daily, need_cols, h_out=H_OUT, score_start=SCORE.start) -> np.ndarray:
    """Origin indices whose scored hours fall in [lo, hi) with complete inputs and targets."""
    idx = np.arange(L_IN, len(df) - h_out + 1)  # every hour with a full week of history and room for H_OUT steps
    ts = df.index[idx]
    # Keep origins whose first scored hour is on/after `lo` and whose last forecast hour is before `hi`
    keep = (ts + pd.Timedelta(hours=score_start) >= lo) & (ts + pd.Timedelta(hours=h_out - 1) < hi)
    if daily:
        keep &= ts.hour == ORIGIN_HOUR_UTC  # one origin per day (10:00 CDT) for validation and test
    need = ~df[need_cols].isna().any(axis=1).to_numpy()  # hours where every required input exists
    ok_y = df["D"].notna().to_numpy()                     # hours where the true demand exists
    # Drop origins with any missing input in the window or any missing target in the forecast span
    return np.array([i for i in idx[keep] if need[i - L_IN:i + h_out].all() and ok_y[i:i + h_out].all()], dtype=int)


def test_origins(df) -> np.ndarray:
    """Daily test-year origins that have actual weather and both weather forecasts available."""
    _, test_start, last = split_bounds(df)
    return origins(df, test_start, last + pd.Timedelta(hours=1), daily=True, need_cols=WX + [f"{c}_fc{d}" for c in WX for d in (1, 2)])


def future_weather(df, mode, bias=None) -> pd.DataFrame:
    """Weather as seen at forecast time: 'actual' (ERA5), 'forecast' (GFS), 'forecast_bc' (GFS minus validation bias)."""
    out = pd.DataFrame(index=df.index)
    # Columns <var>_d1 and <var>_d2: the weather a model sees for steps covered by the 1-day / 2-day forecast
    for c in WX:
        for d in (1, 2):
            if mode == "actual":
                out[f"{c}_d{d}"] = df[c]  # perfect-forecast upper bound (used for training and comparison)
            else:
                # Real forecast, optionally minus its validation-year mean error (bias correction)
                b = bias.get(f"{c}_fc{d}", 0.0) if (mode == "forecast_bc" and bias) else 0.0
                out[f"{c}_d{d}"] = df[f"{c}_fc{d}"] - b
    return out


def score_index(orig, steps=SCORE) -> np.ndarray:
    """Row positions of the scored hours: one row per origin, one column per scored step."""
    return orig[:, None] + np.arange(steps.start, steps.stop)[None, :]


def save_preds(name, orig, pred, steps=SCORE) -> None:
    """Save a model's predictions in long format (one row per origin and hour) to reports/final/preds/<name>.parquet."""
    fut = score_index(orig, steps)
    pd.DataFrame({"origin_utc": np.repeat(df.index[orig], fut.shape[1]), "ts_utc": df.index[fut.ravel()],
                  "lead_h": np.tile(np.arange(steps.start, steps.stop) + 1, len(orig)),
                  "actual": df["D"].to_numpy()[fut].ravel(), "pred": np.asarray(pred, dtype=float).ravel()}
                 ).to_parquet(PRED_DIR / f"{name}.parquet")


def load_preds(name) -> pd.DataFrame:
    """Load saved predictions; they exist in the package and are regenerated when RETRAIN = True."""
    p = PRED_DIR / f"{name}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run with RETRAIN = True")
    return pd.read_parquet(p)


def metrics(actual, pred) -> dict:
    """MAE, RMSE, MAPE (%) and bias, with error = actual - forecast (positive bias = under-forecast)."""
    e = np.asarray(actual) - np.asarray(pred)
    return {"n": int(e.size), "MAE": round(float(np.abs(e).mean()), 1), "RMSE": round(float(np.sqrt((e ** 2).mean())), 1),
            "MAPE_pct": round(float((np.abs(e) / np.asarray(actual)).mean() * 100), 2), "bias": round(float(e.mean()), 1)}


# Apply the setup: split dates, weather-forecast bias from the validation year, and the daily test origins
val_start, test_start, last = split_bounds(df)
bias = forecast_bias(df)
orig_te = test_origins(df)
print(f"validation starts {val_start}, test starts {test_start}, last demand hour {last}")
print(f"test origins: {len(orig_te)} days, {len(orig_te) * (SCORE.stop - SCORE.start):,} scored hours")
print("validation-year GFS bias (forecast - ERA5):", {k: round(v, 2) for k, v in bias.items()})

# %% [markdown]
# ## 6. Baselines: naive forecasts and ERCOT's forecast
#
# * **Naive (latest same hour):** the most recent observed value of the same clock hour, known at the origin
#   (from D-1 for morning hours, D-2 for later hours).
# * **Naive (same hour last week).**
# * **ERCOT day-ahead forecast (DF):** the operator's own forecast, the reference ceiling.

# %%
fut = score_index(orig_te)                    # positions of every scored test hour
lead = np.arange(SCORE.start, SCORE.stop) + 1  # lead time in hours (15..38)
D_f = df["D_filled"].to_numpy()
# Naive 1: same clock hour, as many whole days back as needed to be already observed at the origin
save_preds("naive_recent", orig_te, D_f[fut - 24 * np.ceil(lead / 24).astype(int)])
# Naive 2: same hour one week earlier
save_preds("naive_168h", orig_te, D_f[fut - 168])
# ERCOT's own published day-ahead forecast for the same hours
save_preds("ercot_DF", orig_te, df["DF"].to_numpy()[fut])
for n in ("naive_recent", "naive_168h", "ercot_DF"):
    p = load_preds(n).dropna()  # ERCOT's forecast has gaps; drop them for this first look
    print(f"{n:14s} {metrics(p['actual'], p['pred'])}")

# %% [markdown]
# ## 7. LightGBM (gradient-boosted trees)
#
# One direct model for all lead times. Features per (origin, lead): lead time, last observed demand, the latest
# same-hour value known at the origin, the same hour 1 and 2 weeks earlier, the mean of the last 24 hours (all
# divided by the 168-hour level), calendar, and weather at the target hour. Objective: absolute error.
# Tuning: 8 random configurations chosen by validation MAE (the same budget every RNN gets), early stopping on
# validation.

# %%
def lgbm_rows(orig, steps, wx):
    """Feature table with one row per (origin, step); demand features and target are divided by the recent level."""
    D = df["D_filled"].to_numpy()
    o, k = np.repeat(orig, len(steps)), np.tile(steps, len(orig))  # origin and step for every row
    t, ld = o + k, k + 1                                           # target hour position and lead time
    cs = np.concatenate([[0.0], np.cumsum(D)])                     # cumulative sums give fast window means
    scale = (cs[o] - cs[o - 168]) / 168                            # level = mean demand of the 168 h before the origin
    use1 = k <= DAY1_MAX_STEP                                      # which weather forecast (day 1 or day 2) applies
    # Only values known at the origin are used: lags reach back far enough to be already observed
    X = pd.DataFrame({
        "lead": ld, "last_obs": D[o - 1] / scale,
        "same_hour_latest": D[t - 24 * np.ceil(ld / 24).astype(int)] / scale,
        "same_hour_lastweek": D[t - 168] / scale, "same_hour_2weeks": D[t - 336] / scale,
        "mean_last24": (cs[o] - cs[o - 24]) / 24 / scale,
        "hour": df["hour"].to_numpy()[t], "dow": df["dow"].to_numpy()[t], "month": df["month"].to_numpy()[t],
        "doy_sin": df["doy_sin"].to_numpy()[t], "doy_cos": df["doy_cos"].to_numpy()[t], "holiday": df["holiday"].to_numpy()[t]})
    for c in WX:  # weather at the target hour, from the appropriate forecast lead
        X[c] = np.where(use1, wx[f"{c}_d1"].to_numpy()[t], wx[f"{c}_d2"].to_numpy()[t])
    return X, df["D"].to_numpy()[t] / scale, scale  # features, normalized target, level (to undo the scaling)


if RETRAIN:
    import lightgbm as lgb
    wx_act, wx_bc = future_weather(df, "actual"), future_weather(df, "forecast_bc", bias)
    scored = np.arange(SCORE.start, SCORE.stop)
    # Training origins: every hour before the validation year (trained on actual weather, as are the RNNs)
    tr_all = origins(df, df.index[0], val_start, daily=False, need_cols=WX)
    tr = tr_all[df.index[tr_all].hour % 3 == 0]  # every 3rd hour keeps the row count manageable
    va = origins(df, val_start, test_start, daily=True, need_cols=WX)  # daily validation origins
    Xtr, ytr, _ = lgbm_rows(tr, np.arange(H_OUT), wx_act)
    Xva, yva, sva = lgbm_rows(va, scored, wx_act)
    # Random search: 8 configurations (the same budget each RNN gets), best = lowest validation MAE in MWh
    rng, trials, best_raw = np.random.default_rng(42), [], np.inf
    for i in range(8):
        params = {"objective": "regression_l1", "n_estimators": 5000, "random_state": 42, "verbose": -1, "deterministic": True,
                  "subsample_freq": 1, "n_jobs": LGBM_JOBS,
                  "learning_rate": float(rng.choice([0.02, 0.03, 0.05])), "num_leaves": int(rng.choice([31, 63, 127, 255])),
                  "min_child_samples": int(rng.choice([20, 50, 100, 200])), "subsample": float(rng.choice([0.7, 0.8, 1.0])),
                  "colsample_bytree": float(rng.choice([0.6, 0.8, 1.0]))}
        # Absolute-error objective; stop adding trees after 200 rounds without validation improvement
        m = lgb.LGBMRegressor(**params).fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), eval_metric="l1",
                                            callbacks=[lgb.early_stopping(200, verbose=False)])
        v = float(np.abs((m.predict(Xva) - yva) * sva).mean())  # validation MAE back in MWh
        trials.append({"trial": i, "val_MAE": round(v, 1), "best_iter": int(m.best_iteration_),
                       **{k: params[k] for k in ("learning_rate", "num_leaves", "min_child_samples", "subsample", "colsample_bytree")}})
        if v < best_raw:  # compare unrounded scores to keep the true best model
            best_raw, best_lgbm = v, m
    # Test predictions with bias-corrected weather forecasts (the real setting) and with actual weather (upper bound)
    for name, wx in (("lgbm", wx_bc), ("lgbm_actualwx", wx_act)):
        Xte, _, ste = lgbm_rows(orig_te, scored, wx)
        save_preds(name, orig_te, (best_lgbm.predict(Xte) * ste).reshape(len(orig_te), -1))  # undo the scaling
    # Save the search log and feature importances (read below when RETRAIN = False)
    (OUT / "lgbm_tuning.json").write_text(json.dumps({"trials": trials, "best": min(trials, key=lambda t: t["val_MAE"]),
        "feature_importance_splits": dict(zip(Xtr.columns, best_lgbm.feature_importances_.tolist()))}, indent=2))

# Show the search results (best first) and which features the best model split on most often
lgbm_log = json.loads((OUT / "lgbm_tuning.json").read_text())
display(pd.DataFrame(lgbm_log["trials"]).set_index("trial").sort_values("val_MAE"))
imp = pd.Series(lgbm_log["feature_importance_splits"]).sort_values(ascending=False)
print("feature importance (splits, top 8):", imp.head(8).to_dict())

# %% [markdown]
# ## 8. SARIMAX (statistical benchmark)
#
# Regression with ARIMA(2,1,2) errors on log demand (residual diagnostics for this fit are in Section 8.1).
# Exogenous terms: daily and weekly Fourier terms, cooling and heating degree-hours (base 18 °C, from the
# temperature U-shape in Section 4.3), and holidays. Three specifications were compared on validation MAE:
# *base*, *rich* (more Fourier terms, squared heating degree-hours, and degree-hour by time-of-day interactions so
# the temperature response can differ between afternoon and night), and *rich* plus a seasonal ARMA(1,1) at lag 24.
# The model is fitted on the two years before validation; at each origin it is re-filtered on the previous 30 days
# (no re-estimation) and forecasts 38 hours ahead.

# %%
# Specifications: (daily Fourier pairs, weekly Fourier pairs, degree-hour interactions on/off, seasonal ARMA order)
SARIMAX_SPECS = {"base": (3, 2, False, (0, 0, 0, 0)), "rich": (6, 4, True, (0, 0, 0, 0)), "rich_s24": (6, 4, True, (1, 0, 1, 24))}


def sarimax_exog(frame, temp, spec):
    """Regressors for SARIMAX: daily/weekly Fourier terms, degree-hours (and squares, interactions), holidays."""
    kd, kw, inter, _ = SARIMAX_SPECS[spec]
    h, wk = frame["hour"].to_numpy(), frame["dow"].to_numpy() * 24 + frame["hour"].to_numpy()  # hour of day / of week
    X = pd.DataFrame(index=frame.index)
    for k in range(1, kd + 1):  # daily cycle: sine/cosine pairs with periods 24/k hours
        X[f"d_sin{k}"], X[f"d_cos{k}"] = np.sin(2 * np.pi * k * h / 24), np.cos(2 * np.pi * k * h / 24)
    for k in range(1, kw + 1):  # weekly cycle: periods 168/k hours
        X[f"w_sin{k}"], X[f"w_cos{k}"] = np.sin(2 * np.pi * k * wk / 168), np.cos(2 * np.pi * k * wk / 168)
    # Cooling / heating degree-hours around 18 °C capture the U-shaped temperature response (Section 4.3)
    X["cdh"], X["hdh"] = np.maximum(temp.to_numpy() - 18.0, 0), np.maximum(18.0 - temp.to_numpy(), 0)
    X["cdh2"] = X["cdh"] ** 2
    if inter:
        X["hdh2"] = X["hdh"] ** 2
        # Let the temperature effect vary with the time of day (afternoon heat vs night heat)
        for k in (1, 2):
            X[f"cdh_dsin{k}"], X[f"cdh_dcos{k}"] = X["cdh"] * X[f"d_sin{k}"], X["cdh"] * X[f"d_cos{k}"]
        X["hdh_dsin1"], X["hdh_dcos1"] = X["hdh"] * X["d_sin1"], X["hdh"] * X["d_cos1"]
    X["holiday"] = frame["holiday"].to_numpy()
    return X


def sarimax_forecast(res, y, spec, orig, wx):
    """Forecast H_OUT hours from each origin with a fitted SARIMAX; returns the scored 24 hours per origin (MWh)."""
    X_hist, steps, out = sarimax_exog(df, df["temp"], spec), np.arange(H_OUT), []
    for o in orig:
        # Future temperatures as known at the origin: day-1 forecast for early steps, day-2 forecast after
        temp_f = np.where(steps <= DAY1_MAX_STEP, wx["temp_d1"].to_numpy()[o + steps], wx["temp_d2"].to_numpy()[o + steps])
        Xf = sarimax_exog(df.iloc[o:o + H_OUT], pd.Series(temp_f, index=df.index[o:o + H_OUT]), spec)
        # Re-run the Kalman filter on the last 30 days (720 h) with the fixed parameters (no re-estimation)
        r = res.apply(y.iloc[o - 720:o], exog=X_hist.iloc[o - 720:o])
        out.append(np.exp(r.forecast(H_OUT, exog=Xf).to_numpy())[SCORE])  # back from log to MWh; keep day D
    return np.array(out)


if RETRAIN:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    warnings.filterwarnings("ignore")              # silence optimizer convergence messages
    fit_lo = val_start - pd.Timedelta(days=730)     # fit on the two years before validation
    y_log = np.log(df["D_filled"])                  # log demand (variance-stabilizing; differenced by d = 1)
    m = (df.index >= fit_lo) & (df.index < val_start)
    va = origins(df, val_start, test_start, daily=True, need_cols=WX)
    y_va = df["D"].to_numpy()[score_index(va)]      # true validation demand for scoring
    trials, fits = [], {}
    # Fit each specification and score it on the validation year
    for spec, (_, _, _, sorder) in SARIMAX_SPECS.items():
        X = sarimax_exog(df, df["temp"], spec)
        res = SARIMAX(y_log[m], exog=X[m], order=(2, 1, 2), seasonal_order=sorder, trend="n").fit(disp=False, maxiter=200)
        v = float(np.abs(y_va - sarimax_forecast(res, y_log, spec, va, future_weather(df, "actual"))).mean())
        fits[spec] = res
        trials.append({"spec": spec, "n_exog": X.shape[1], "seasonal_order": list(sorder), "aic": round(res.aic, 1), "val_MAE": round(v, 1)})
    spec = min(trials, key=lambda t: t["val_MAE"])["spec"]  # the specification with the lowest validation MAE
    # Test predictions with bias-corrected weather forecasts and with actual weather (upper bound)
    for mode, name in (("forecast_bc", "sarimax"), ("actual", "sarimax_actualwx")):
        save_preds(name, orig_te, sarimax_forecast(fits[spec], y_log, spec, orig_te, future_weather(df, mode, bias)))
    # Save the comparison and the chosen model's coefficients
    (OUT / "sarimax_fit.json").write_text(json.dumps({"fit_window_utc": [str(fit_lo), str(val_start)], "order": [2, 1, 2],
        "trials": trials, "chosen_spec": spec, "params": {k: round(float(v), 5) for k, v in fits[spec].params.items()}}, indent=2))

# Show the specification comparison (from this run or from the saved log)
sarimax_log = json.loads((OUT / "sarimax_fit.json").read_text())
print("fit window:", sarimax_log["fit_window_utc"], "| order:", sarimax_log["order"], "| chosen spec:", sarimax_log["chosen_spec"])
pd.DataFrame(sarimax_log["trials"]).set_index("spec")

# %% [markdown]
# ### 8.1 Residual diagnostics of the fitted SARIMAX
#
# A regression with ARIMA errors assumes white-noise residuals; its coefficient standard errors and prediction
# intervals rely on that. The in-sample residuals of the chosen model are tested for autocorrelation (Ljung-Box at
# 24 and 168 lags), normality (Jarque-Bera), and constant variance (statsmodels' break-variance test). With
# `RETRAIN = False` the results come from `analysis/15_sarimax_diagnostics.py`, which refits the same model on the
# same window and confirms that the coefficients reproduce the saved fit.

# %%
if RETRAIN:
    sres = fits[spec]                       # the chosen SARIMAX fit from the cell above
    resid = sres.resid.iloc[1:]  # the first residual reflects differencing initialization
    lb = acorr_ljungbox(resid, lags=[24, 168])           # H0: no autocorrelation up to 1 day / 1 week
    jb = sres.test_normality("jarquebera")[0]            # H0: normally distributed residuals
    het = sres.test_heteroskedasticity("breakvar")[0]    # H0: same variance in the first and last thirds
    weather_terms = [c for c in sres.params.index if c.startswith(("cdh", "hdh"))]
    # Save the diagnostics so the RETRAIN = False path can display them
    (OUT / "sarimax_diagnostics.json").write_text(json.dumps({
        "fit_window_utc": [str(fit_lo), str(val_start)], "n_obs": int(m.sum()),
        "ljung_box": {str(k): {"Q": round(float(lb.loc[k, "lb_stat"]), 1), "p": float(f"{lb.loc[k, 'lb_pvalue']:.3g}")} for k in (24, 168)},
        "residual_autocorrelation": {str(k): round(float(resid.autocorr(k)), 3) for k in (1, 24, 168)},
        "jarque_bera": {"stat": round(float(jb[0]), 1), "p": float(f"{jb[1]:.3g}"), "skew": round(float(jb[2]), 3), "kurtosis": round(float(jb[3]), 2)},
        "heteroskedasticity_breakvar": {"stat": round(float(het[0]), 3), "p": float(f"{het[1]:.3g}")},
        "weather_terms_p_below_0.05": int((sres.pvalues[weather_terms] < 0.05).sum()), "weather_terms_total": len(weather_terms),
    }, indent=2))

# Display the diagnostics as a table of test statistics and p-values
sar_diag = json.loads((OUT / "sarimax_diagnostics.json").read_text())
print("residual autocorrelation at lags 1 / 24 / 168:", sar_diag["residual_autocorrelation"])
pd.DataFrame({
    "Ljung-Box, 24 lags": [sar_diag["ljung_box"]["24"]["Q"], sar_diag["ljung_box"]["24"]["p"]],
    "Ljung-Box, 168 lags": [sar_diag["ljung_box"]["168"]["Q"], sar_diag["ljung_box"]["168"]["p"]],
    "Jarque-Bera": [sar_diag["jarque_bera"]["stat"], sar_diag["jarque_bera"]["p"]],
    "Heteroskedasticity (break variance)": [sar_diag["heteroskedasticity_breakvar"]["stat"], sar_diag["heteroskedasticity_breakvar"]["p"]],
}, index=["statistic", "p-value"]).T.assign(note=["", "", f"kurtosis {sar_diag['jarque_bera']['kurtosis']}", ""])

# %% [markdown]
# **Interpretation.** Residual autocorrelation is small at lag 1 but large at 24 hours and one week, and Ljung-Box
# rejects white noise decisively. The residuals are heavier-tailed than normal, while their variance is stable over
# the window. The ARIMA(2,1,2) errors leave daily and weekly structure that the Fourier and weather terms do not
# capture (the seasonal ARMA variant improved AIC but worsened validation MAE). So the coefficient p-values are not
# interpreted; SARIMAX is judged only on its out-of-sample point forecasts, like every other model. The misfit is
# consistent with its weaker accuracy, since the RNNs learn these daily and weekly dynamics from the sequence itself.

# %% [markdown]
# ## 9. Week-ahead benchmarks (days D to D+6, no weather)
#
# A lighter second horizon: the same 10:00 origin, scored over the next seven local days (lead 15 to 182 hours).
# No weather forecasts beyond two days were collected, so every model uses demand history and calendar only, and
# each reuses its day-ahead tuned configuration. LightGBM runs here, before PyTorch is loaded.

# %%
# Week-ahead: forecast 182 steps from the 10:00 origin and score steps 14..181 (local days D..D+6)
WA_OUT, WA_STEPS = 182, slice(14, 182)
wa_kw = dict(need_cols=[], h_out=WA_OUT, score_start=WA_STEPS.start)  # no weather inputs required
wa_te = origins(df, test_start, last + pd.Timedelta(hours=1), daily=True, **wa_kw)
wa_va = origins(df, val_start, test_start, daily=True, **wa_kw)
wa_fut = score_index(wa_te, WA_STEPS)
wa_lead = np.arange(WA_STEPS.start, WA_STEPS.stop) + 1
# Naive week-ahead baselines: latest observed same hour, and latest observed same hour-of-week
save_preds("wa_naive_recent", wa_te, D_f[wa_fut - 24 * np.ceil(wa_lead / 24).astype(int)], WA_STEPS)
save_preds("wa_naive_weekly", wa_te, D_f[wa_fut - 168 * np.ceil(wa_lead / 168).astype(int)], WA_STEPS)


def wa_lgbm_rows(orig, steps):
    """Week-ahead LightGBM features: like lgbm_rows but with no weather and lags that are known 7 days ahead."""
    D = df["D_filled"].to_numpy()
    o, k = np.repeat(orig, len(steps)), np.tile(steps, len(orig))
    t, ld = o + k, k + 1
    cs = np.concatenate([[0.0], np.cumsum(D)])
    scale = (cs[o] - cs[o - 168]) / 168          # recent level, as in the day-ahead model
    wk = 168 * np.ceil(ld / 168).astype(int)     # whole weeks back to an already-observed same hour-of-week
    X = pd.DataFrame({"lead": ld, "last_obs": D[o - 1] / scale,
                      "same_hour_latest_day": D[t - 24 * np.ceil(ld / 24).astype(int)] / scale,
                      "same_hour_latest_week": D[t - wk] / scale, "same_hour_prev_week": D[t - wk - 168] / scale,
                      "mean_last24": (cs[o] - cs[o - 24]) / 24 / scale,
                      "hour": df["hour"].to_numpy()[t], "dow": df["dow"].to_numpy()[t], "month": df["month"].to_numpy()[t],
                      "doy_sin": df["doy_sin"].to_numpy()[t], "doy_cos": df["doy_cos"].to_numpy()[t], "holiday": df["holiday"].to_numpy()[t]})
    return X, df["D"].to_numpy()[t] / scale, scale


if RETRAIN:
    import lightgbm as lgb
    best = lgbm_log["best"]  # reuse the day-ahead tuned hyperparameters (no new search)
    params = {"objective": "regression_l1", "n_estimators": 5000, "random_state": 42, "verbose": -1, "deterministic": True,
              "subsample_freq": 1, "n_jobs": LGBM_JOBS,
              **{k: best[k] for k in ("learning_rate", "num_leaves", "min_child_samples", "subsample", "colsample_bytree")}}
    wa_tr_all = origins(df, df.index[0], val_start, daily=False, **wa_kw)
    wa_tr = wa_tr_all[df.index[wa_tr_all].hour % 12 == 3]  # two origins per day keeps 182-step rows manageable
    Xtr, ytr, _ = wa_lgbm_rows(wa_tr, np.arange(WA_OUT))
    Xva, yva, _ = wa_lgbm_rows(wa_va, np.arange(WA_STEPS.start, WA_STEPS.stop))
    m = lgb.LGBMRegressor(**params).fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), eval_metric="l1",
                                        callbacks=[lgb.early_stopping(200, verbose=False)])
    Xte, _, ste = wa_lgbm_rows(wa_te, np.arange(WA_STEPS.start, WA_STEPS.stop))
    # Predictions are multiplied back by the level to return to MWh
    save_preds("wa_lgbm", wa_te, (m.predict(Xte) * ste).reshape(len(wa_te), -1), WA_STEPS)
print(f"week-ahead test origins: {len(wa_te)}, scored hours: {wa_fut.size:,}")

# %% [markdown]
# ## 10. Recurrent neural networks
#
# **Architecture (sequence-to-sequence encoder-decoder).**
# * The **encoder** (LSTM or GRU) reads the 168 hours before the origin. Each step has 11 inputs: demand divided
#   by the 168-hour mean, standardized temperature, dew point, and humidity, and 7 calendar features
#   (hour, day-of-week, and day-of-year sine/cosine, holiday).
# * The **decoder** (same cell type) runs over the 38 future steps with the weather forecast and calendar for each
#   step, starting from the encoder's final hidden (and cell) state. A small feed-forward head maps each decoder
#   output to normalized demand, which is multiplied back by the level.
# * The **attention** variant adds Luong "general" attention: at each decoder step, scores
#   $s_{t,j} = h_t^{\top} W \bar h_j$ over all encoder outputs $\bar h_j$ give weights
#   $\alpha_{t,j} = \mathrm{softmax}_j(s_{t,j})$ and a context vector $c_t = \sum_j \alpha_{t,j} \bar h_j$
#   that is concatenated with $h_t$ before the head.
#
# **LSTM cell** (gates control what is kept in the cell state $c_t$):
# $f_t = \sigma(W_f[h_{t-1}, x_t] + b_f)$, $i_t = \sigma(W_i[h_{t-1}, x_t] + b_i)$,
# $\tilde c_t = \tanh(W_c[h_{t-1}, x_t] + b_c)$, $c_t = f_t \odot c_{t-1} + i_t \odot \tilde c_t$,
# $o_t = \sigma(W_o[h_{t-1}, x_t] + b_o)$, $h_t = o_t \odot \tanh(c_t)$.
# The **GRU** merges the forget and input gates into an update gate and has no separate cell state, so it has
# fewer parameters.
#
# **Training.** L1 (absolute error) loss on normalized demand, Adam, gradient clipping at 1.0, learning rate
# halved when validation MAE stalls for 2 epochs, early stopping after 5 epochs without improvement (max 25).
# All hourly origins before the validation year are training samples (50,897 windows).
# **Tuning.** 8 random configurations per architecture from hidden size {64, 128, 256}, layers {1, 2}, dropout
# {0, 0.1, 0.2}, learning rate {0.0005, 0.001, 0.002}, batch size {256, 512}, chosen by validation MAE. The best
# configuration is then trained with two more seeds (43, 44); the reported model is the 3-seed average forecast.

# %%
import sys          # detect macOS for the OpenMP workaround below
import torch        # PyTorch: tensors, neural network layers, optimizers
from torch import nn

# macOS only: LightGBM (trained above when RETRAIN = True) and PyTorch load separate OpenMP runtimes, and the kernel
# crashes (segmentation fault) if both start worker threads. LightGBM already runs single-threaded (LGBM_JOBS = 1);
# keeping PyTorch's CPU work (building batches) on one thread too avoids the crash. Training itself runs on the GPU.
if sys.platform == "darwin":
    torch.set_num_threads(1)

# Calendar inputs given to the RNNs at every time step (sine/cosine encodings plus the holiday flag)
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "holiday"]
# Use the Apple GPU (mps) or an NVIDIA GPU (cuda) when present, otherwise the CPU
device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))


def seed_all(seed: int) -> None:
    """Seed every random number generator so a training run can be repeated."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Seq2Seq(nn.Module):
    """Encoder-decoder RNN. cell = 'lstm', 'gru', or 'attn' (LSTM with Luong 'general' attention)."""

    def __init__(self, cell, n_enc, n_dec, hidden, layers, dropout):
        super().__init__()
        self.attn = cell == "attn"
        rnn = nn.GRU if cell == "gru" else nn.LSTM          # the attention model uses LSTM cells
        drop = dropout if layers > 1 else 0.0               # PyTorch applies dropout only between stacked layers
        self.enc = rnn(n_enc, hidden, layers, batch_first=True, dropout=drop)  # reads the past week
        self.dec = rnn(n_dec, hidden, layers, batch_first=True, dropout=drop)  # runs over the 38 future steps
        if self.attn:
            self.W = nn.Linear(hidden, hidden, bias=False)  # attention score matrix W_a
        # Feed-forward head: decoder output (plus attention context) -> one normalized demand value per step
        self.head = nn.Sequential(nn.Linear(hidden * (2 if self.attn else 1), hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x_enc, x_dec):
        enc_out, state = self.enc(x_enc)     # encoder outputs for all 168 steps and the final hidden (and cell) state
        dec_out, _ = self.dec(x_dec, state)  # decoder starts from the encoder's final state
        if self.attn:
            # Scores s_tj = h_t' W h_j between each decoder step t and each encoder step j
            scores = torch.bmm(self.W(dec_out), enc_out.transpose(1, 2))
            # Softmax weights -> context vector (weighted sum of encoder outputs), concatenated to the decoder output
            dec_out = torch.cat([dec_out, torch.bmm(torch.softmax(scores, dim=-1), enc_out)], dim=-1)
        return self.head(dec_out).squeeze(-1)  # shape: (batch, 38)


class Windows:
    """Windowed batches; weather standardized with training-period statistics."""

    def __init__(self):
        tr = df.index < val_start
        # Mean and SD of each weather variable over the training period only (no validation/test information)
        self.stats = {c: (float(df.loc[tr, c].mean()), float(df.loc[tr, c].std())) for c in WX}
        self.y = torch.tensor(df["D_filled"].to_numpy(), dtype=torch.float32)  # demand series
        cal = df[CAL].to_numpy()
        # Encoder features: actual past weather + calendar; decoder features: future weather (by mode) + calendar
        self.past = self._feat(future_weather(df, "actual"), cal, "d1")
        self.fut = {mode: (self._feat(future_weather(df, mode, bias), cal, "d1"), self._feat(future_weather(df, mode, bias), cal, "d2"))
                    for mode in ("actual", "forecast_bc")}

    def _feat(self, wx, cal, ld):
        """Standardized weather columns for one forecast lead (d1/d2) next to the calendar columns."""
        cols = [((wx[f"{c}_{ld}"] - self.stats[c][0]) / self.stats[c][1]).to_numpy() for c in WX]
        return torch.tensor(np.column_stack(cols + [cal]), dtype=torch.float32)

    def batch(self, o, mode="actual"):
        """Encoder input, decoder input, normalized target, and level for a batch of origin positions `o`."""
        past, fut = o[:, None] + torch.arange(-L_IN, 0), o[:, None] + torch.arange(0, H_OUT)  # index windows
        y_past = self.y[past]
        scale = y_past.mean(dim=1, keepdim=True)  # level = mean of the 168 h before each origin
        enc = torch.cat([(y_past / scale).unsqueeze(-1), self.past[past]], dim=-1)  # demand/level + weather + calendar
        f1, f2 = self.fut[mode]
        # Day-1 weather forecast for steps <= 23, day-2 forecast for later steps
        dec = torch.where((torch.arange(H_OUT) <= DAY1_MAX_STEP)[None, :, None], f1[fut], f2[fut])
        return enc, dec, self.y[fut] / scale, scale


def predict(model, data, o, mode="actual", bs=1024):
    """Forecast (MWh) for origins `o`; returns only the scored 24 hours per origin."""
    model.eval()                 # inference mode (no dropout)
    out = []
    with torch.no_grad():        # no gradients needed for prediction
        for b in range(0, len(o), bs):
            enc, dec, _, scale = data.batch(o[b:b + bs], mode)
            out.append((model(enc.to(device), dec.to(device)).cpu() * scale).numpy())  # undo normalization
    return np.concatenate(out)[:, SCORE]


def train(cfg, seed, data, tr, va, y_va, epochs=25, patience=5):
    """Train one model; keep the epoch with the best validation MAE (MWh). Returns (model, best MAE, MAE history)."""
    seed_all(seed)
    n_f = data.past.shape[1]  # weather + calendar features per step; the encoder also gets demand (+1)
    model = Seq2Seq(cfg["cell"], 1 + n_f, n_f, cfg["hidden"], cfg["layers"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    # Halve the learning rate when validation MAE has not improved for 2 epochs
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    best, best_state, bad, hist = np.inf, None, 0, []
    for _ in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr))]  # shuffle the training origins each epoch
        for b in range(0, len(perm), cfg["batch"]):
            enc, dec, tgt, _ = data.batch(perm[b:b + cfg["batch"]])
            opt.zero_grad()
            # L1 (absolute error) loss on normalized demand matches the MAE used for evaluation
            loss = nn.functional.l1_loss(model(enc.to(device), dec.to(device)), tgt.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping guards against exploding gradients
            opt.step()
        v = float(np.abs(y_va - predict(model, data, va)).mean())  # validation MAE in MWh (actual weather)
        sched.step(v)
        hist.append(round(v, 1))
        if v < best - 1:  # count as an improvement only if MAE drops by more than 1 MWh
            best, bad, best_state = v, 0, {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:  # early stopping after `patience` epochs without improvement
                break
    model.load_state_dict(best_state)  # restore the best epoch's weights
    return model, best, hist


print("device:", device)

# %%
def run_rnn(cell: str) -> None:
    """Random search (8 configs, seed 42), then seeds 43 and 44 with the best config; saves test predictions."""
    data = Windows()
    tr = torch.tensor(origins(df, df.index[0], val_start, daily=False, need_cols=WX))  # every hour before validation
    va = torch.tensor(origins(df, val_start, test_start, daily=True, need_cols=WX))    # daily validation origins
    te = torch.tensor(orig_te)                                                         # daily test origins
    y_va = df["D"].to_numpy()[score_index(va.numpy())]
    rng, trials, best_raw, best_model, t0 = np.random.default_rng(42), [], np.inf, None, time.time()
    for i in range(8):
        # Draw one random configuration from the search space (same 8-draw budget as LightGBM)
        cfg = {"cell": cell, "hidden": int(rng.choice([64, 128, 256])), "layers": int(rng.choice([1, 2])),
               "dropout": float(rng.choice([0.0, 0.1, 0.2])), "lr": float(rng.choice([5e-4, 1e-3, 2e-3])),
               "batch": int(rng.choice([256, 512]))}
        model, v, hist = train(cfg, 42, data, tr, va, y_va)
        trials.append({"trial": i, **cfg, "val_MAE": round(v, 1), "epochs": len(hist), "val_history": hist})
        if v < best_raw:  # keep the best seed-42 model (unrounded comparison)
            best_raw, best_model = v, model
        print(f"  [{cell}] trial {i}: val MAE {v:.1f} | {time.time() - t0:.0f}s", flush=True)
    # Best configuration by validation MAE
    cfg = {k: min(trials, key=lambda t: t["val_MAE"])[k] for k in ("cell", "hidden", "layers", "dropout", "lr", "batch")}
    preds, seed_val = {"forecast_bc": [], "actual": []}, {42: round(best_raw, 1)}
    # Retrain the best configuration with seeds 43 and 44 (seed 42 is the search winner itself)
    for seed in (42, 43, 44):
        model = best_model
        if seed != 42:
            model, v, _ = train(cfg, seed, data, tr, va, y_va)
            seed_val[seed] = round(v, 1)
        # Test forecasts with bias-corrected weather forecasts (real setting) and actual weather (upper bound)
        for mode in preds:
            p = predict(model, data, te, mode)
            preds[mode].append(p)
            save_preds(f"{cell}{'' if mode == 'forecast_bc' else '_actualwx'}_s{seed}", orig_te, p)
    # The reported model: the average forecast of the three seeds (an ensemble)
    for mode, ps in preds.items():
        save_preds(f"{cell}{'' if mode == 'forecast_bc' else '_actualwx'}", orig_te, np.mean(ps, axis=0))
    # Save the search log, chosen configuration, and per-seed validation MAE
    (OUT / f"rnn_tuning_{cell}.json").write_text(json.dumps({"trials": trials, "best_config": cfg, "seed_val_MAE": seed_val,
                                                              "total_seconds": round(time.time() - t0), "device": str(device)}, indent=2))


if RETRAIN:
    for cell in ("lstm", "gru", "attn"):  # about 3.5 hours in total on an Apple M-series GPU
        run_rnn(cell)

# Load the three search logs and show every trial, then the chosen configurations
rnn_logs = {c: json.loads((OUT / f"rnn_tuning_{c}.json").read_text()) for c in ("lstm", "gru", "attn")}
search = pd.concat({c: pd.DataFrame(l["trials"]).set_index("trial")[["hidden", "layers", "dropout", "lr", "batch", "epochs", "val_MAE"]]
                    for c, l in rnn_logs.items()})
display(search)
n_f = 1 + len(WX) + len(CAL)  # encoder inputs per step: demand + 3 weather + 7 calendar = 11
# Best configuration per model, its validation MAE for each seed, and its number of trainable parameters
best_cfgs = pd.DataFrame({c: {**l["best_config"], **{f"val MAE seed {s}": v for s, v in l["seed_val_MAE"].items()},
                              "mean val MAE (3 seeds)": round(np.mean(list(l["seed_val_MAE"].values())), 1),
                              "parameters": sum(p.numel() for p in Seq2Seq(l["best_config"]["cell"], n_f, n_f - 1, l["best_config"]["hidden"],
                                                                         l["best_config"]["layers"], l["best_config"]["dropout"]).parameters())}
                          for c, l in rnn_logs.items()}).T
best_cfgs

# %% [markdown]
# The GRU has the lowest validation MAE both for its best single run (1,094.4) and for the 3-seed mean
# (1,216.3), so it is the RNN carried into the comparison. **This choice uses only the validation year, never
# the test year.** Every RNN configuration's best validation score beats LightGBM's best (1,866.0). Seeds
# matter: the same GRU configuration ranges from 1,094.4 to 1,292.5 on validation, which is why the reported
# forecast is the average of three seeds.

# %% [markdown]
# ### 10.1 Week-ahead LSTM (no weather)
#
# The day-ahead LSTM configuration, retrained (seed 42) on 182-step windows with calendar inputs only.

# %%
def run_wa_lstm() -> None:
    """Train the week-ahead LSTM (day-ahead best config, seed 42, calendar inputs only) and save test predictions."""
    cfg = rnn_logs["lstm"]["best_config"]
    y = torch.tensor(D_f, dtype=torch.float32)                  # demand (gaps filled)
    F = torch.tensor(df[CAL].to_numpy(), dtype=torch.float32)   # calendar features only, no weather

    def batch(o):
        """Encoder input (past week), decoder input (182 future calendar steps), normalized target, and level."""
        past, fut = o[:, None] + torch.arange(-L_IN, 0), o[:, None] + torch.arange(0, WA_OUT)
        scale = y[past].mean(dim=1, keepdim=True)
        return torch.cat([(y[past] / scale).unsqueeze(-1), F[past]], dim=-1), F[fut], y[fut] / scale, scale

    def wa_predict(model, o):
        """Week-ahead forecasts in MWh for the scored steps (days D..D+6)."""
        model.eval()
        with torch.no_grad():
            out = [(model(e.to(device), d.to(device)).cpu() * s).numpy() for e, d, _, s in (batch(o[b:b + 512]) for b in range(0, len(o), 512))]
        return np.concatenate(out)[:, WA_STEPS]

    # Same training recipe as the day-ahead RNNs: Adam, L1 loss, LR halving, early stopping on validation MAE
    seed_all(42)
    model = Seq2Seq("lstm", 1 + F.shape[1], F.shape[1], cfg["hidden"], cfg["layers"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    tr = torch.tensor(origins(df, df.index[0], val_start, daily=False, **wa_kw))  # hourly training origins
    va = torch.tensor(wa_va)
    y_va = df["D"].to_numpy()[score_index(wa_va, WA_STEPS)]
    best_v, state, bad = np.inf, None, 0
    for ep in range(25):  # at most 25 epochs
        model.train()
        perm = tr[torch.randperm(len(tr))]
        for b in range(0, len(perm), cfg["batch"]):
            e, d, t, _ = batch(perm[b:b + cfg["batch"]])
            opt.zero_grad()
            loss = nn.functional.l1_loss(model(e.to(device), d.to(device)), t.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = float(np.abs(y_va - wa_predict(model, va)).mean())  # validation MAE (MWh)
        sched.step(v)
        if v < best_v - 1:  # remember the best epoch
            best_v, bad, state = v, 0, {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:    # early stopping
                break
    model.load_state_dict(state)
    save_preds("wa_lstm", wa_te, wa_predict(model, torch.tensor(wa_te)), WA_STEPS)


if RETRAIN:
    run_wa_lstm()
# Confirm all four week-ahead prediction files are present
print("week-ahead predictions:", sorted(p.stem for p in PRED_DIR.glob("wa_*.parquet")))

# %% [markdown]
# ## 11. Evaluation on the test year
#
# All day-ahead models are scored on the **same 8,448 hours**: the 358 daily test origins, restricted to hours
# where ERCOT's forecast also exists. Metrics: MAE (primary; in MWh, robust and easy to read), RMSE (penalizes
# large misses), MAPE, and bias (actual minus forecast; positive = under-forecast). "Hottest / coldest 5%" are the
# test hours with the highest and lowest four-city temperature.
#
# "Actual weather" rows replace the weather forecasts with what actually happened. They are an upper bound that
# shows how much accuracy is lost to weather-forecast error; they are not achievable in practice.

# %%
# Display names for the models (prediction file name -> label)
LABEL = {"ercot_DF": "ERCOT day-ahead forecast", "lstm": "LSTM", "gru": "GRU", "attn": "LSTM + attention",
         "lgbm": "LightGBM", "sarimax": "SARIMAX", "naive_recent": "Naive (latest same hour)",
         "naive_168h": "Naive (same hour last week)"}
DA_MODELS = ["ercot_DF", "lstm", "gru", "attn", "lgbm", "sarimax", "naive_recent", "naive_168h"]  # real setting
UPPER = ["lstm_actualwx", "gru_actualwx", "attn_actualwx", "lgbm_actualwx", "sarimax_actualwx"]  # actual-weather bound

preds = {n: load_preds(n) for n in DA_MODELS + UPPER}
base = preds["ercot_DF"]
# Score every model on the same hours: those where every model (including ERCOT, which has gaps) has a forecast
common = base["pred"].notna().to_numpy().copy()
for p in preds.values():
    assert (p["ts_utc"].to_numpy() == base["ts_utc"].to_numpy()).all()  # all files must list the same hours in order
    common &= p["pred"].notna().to_numpy()
actual = base["actual"].to_numpy()
# Hottest and coldest 5% of scored hours by actual four-city temperature
temp_te = df["temp"].reindex(pd.DatetimeIndex(base["ts_utc"])).to_numpy()
hot = common & (temp_te >= np.nanquantile(temp_te[common], 0.95))
cold = common & (temp_te <= np.nanquantile(temp_te[common], 0.05))
print(f"common hours: {common.sum():,} | scored window {base.ts_utc[common].min()} -> {base.ts_utc[common].max()}")
print(f"hottest 5%: >= {np.nanquantile(temp_te[common], 0.95):.2f} °C | coldest 5%: <= {np.nanquantile(temp_te[common], 0.05):.2f} °C")

# `res` collects every result; it is written to reports/final/results.json at the end of Section 11
res = {"n_hours_common": int(common.sum()), "day_ahead": {}}
rows = []
for name, p in preds.items():
    pr = p["pred"].to_numpy()
    # Metrics on all common hours and on the temperature extremes
    r = {k: metrics(actual[m], pr[m]) for k, m in (("all", common), ("hottest_5pct", hot), ("coldest_5pct", cold))}
    res["day_ahead"][name] = r
    rows.append({"model": LABEL.get(name, LABEL.get(name.replace("_actualwx", ""), name) + " (actual weather)"),
                 "MAE": r["all"]["MAE"], "RMSE": r["all"]["RMSE"], "MAPE %": r["all"]["MAPE_pct"], "bias": r["all"]["bias"],
                 "MAE hottest 5%": r["hottest_5pct"]["MAE"], "MAE coldest 5%": r["coldest_5pct"]["MAE"]})
main_tbl = pd.DataFrame(rows).set_index("model")
# Error reduction relative to the best naive forecast (negative = worse than naive)
main_tbl["MAE vs naive"] = (1 - main_tbl["MAE"] / main_tbl.loc[LABEL["naive_recent"], "MAE"]).map("{:.0%}".format)
main_tbl

# %% [markdown]
# ### 11.1 Seed stability and the choice of the best RNN

# %%
seed_rows, val_mean = {}, {}
for cell in ("lstm", "gru", "attn"):
    lg = rnn_logs[cell]
    val_mean[cell] = float(np.mean(list(lg["seed_val_MAE"].values())))  # mean validation MAE of the 3 seeds
    # Test MAE of each single seed, to show how much results vary with the random seed
    maes = [metrics(actual[common], load_preds(f"{cell}_s{s}")["pred"].to_numpy()[common])["MAE"] for s in (42, 43, 44)]
    seed_rows[LABEL[cell]] = {"validation MAE, 3-seed mean": round(val_mean[cell], 1), "test MAE seed 42": maes[0],
                              "test MAE seed 43": maes[1], "test MAE seed 44": maes[2], "single-seed mean": round(np.mean(maes), 1),
                              "single-seed SD": round(np.std(maes, ddof=1), 1), "3-seed ensemble": res["day_ahead"][cell]["all"]["MAE"]}
# The best RNN is chosen on validation MAE only, never on the test year
best_rnn = min(val_mean, key=val_mean.get)
res["best_rnn_by_validation"] = best_rnn
res["rnn_seeds"] = seed_rows
print("best RNN by validation:", LABEL[best_rnn])
pd.DataFrame(seed_rows).T

# %% [markdown]
# ### 11.2 Statistical significance: Diebold-Mariano tests
#
# Is the difference in accuracy between two models larger than chance? The Diebold-Mariano (DM) test compares
# the mean loss differential $d_t = |e_{1,t}| - |e_{2,t}|$. Hourly errors within a day are strongly dependent,
# so the loss is aggregated to one value per forecast day (357 to 358 days). The long-run variance uses a
# Newey-West (Bartlett) estimator with 7 lags to allow for autocorrelation across days, and the statistic gets
# the Harvey-Leybourne-Newbold small-sample correction, compared against a t distribution with n - 1 degrees of
# freedom. A negative statistic means the best RNN has the smaller loss.
#
# **Conditions checked:** (1) the loss differential must be covariance stationary; this is checked with an ADF
# test on each daily $d_t$ series (reported below); (2) serial dependence is handled by the Newey-West variance;
# (3) the sample (about 357 days) is large enough for the asymptotic normal / t approximation.

# %%
def dm_test(e1: pd.Series, e2: pd.Series, lag: int = 7) -> dict:
    """Diebold-Mariano test of equal mean absolute error on daily loss differentials (errors indexed by origin)."""
    # Daily loss differential: mean |error| of model 1 minus model 2, one value per forecast day
    d = (e1.abs().groupby(level=0).mean() - e2.abs().groupby(level=0).mean()).dropna().to_numpy()
    n, dbar = len(d), d.mean()
    # Newey-West long-run variance: autocovariances up to `lag` days with Bartlett weights
    gamma = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(lag + 1)]
    lrv = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    dm = dbar / np.sqrt(lrv / n)
    h = 1  # forecast horizon in days for the small-sample correction
    dm_hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)  # Harvey-Leybourne-Newbold correction
    p = 2 * stats.t.sf(abs(dm_hln), df=n - 1)                     # two-sided p-value from t with n-1 df
    adf_p = adfuller(d, autolag="AIC", result_object=False)[1]    # condition check: is d stationary?
    return {"n_days": n, "mean_daily_loss_diff_MWh": round(float(dbar), 1), "DM_stat": round(float(dm_hln), 3),
            "p_value": float(f"{p:.3g}"), "ADF_p_loss_diff": float(f"{adf_p:.3g}")}


# Errors of every model on the common hours, indexed by forecast origin (one origin = one forecast day)
origin_idx = pd.DatetimeIndex(base["origin_utc"])[common]
err = {m: pd.Series(actual[common] - preds[m]["pred"].to_numpy()[common], index=origin_idx) for m in DA_MODELS}
# Test the best RNN against every other model (negative statistic = the best RNN has the smaller loss)
res["diebold_mariano_vs_best_rnn"] = {m: dm_test(err[best_rnn], err[m]) for m in DA_MODELS if m != best_rnn}
dm_tbl = pd.DataFrame(res["diebold_mariano_vs_best_rnn"]).T
dm_tbl.index = [f"{LABEL[best_rnn]} vs {LABEL[m]}" for m in dm_tbl.index]
# Multiple comparisons: seven tests at once raise the chance of at least one false positive. Holm's step-down
# correction keeps that family-wise error rate at 5%; Bonferroni (p < 0.05 / 7) is shown as the strictest check.
from statsmodels.stats.multitest import multipletests
holm_reject, holm_p, _, _ = multipletests(dm_tbl["p_value"].astype(float), alpha=0.05, method="holm")
dm_tbl["Holm adjusted p"] = [float(f"{p:.3g}") for p in holm_p]
dm_tbl["significant (Holm)"] = holm_reject
dm_tbl["significant (Bonferroni)"] = dm_tbl["p_value"].astype(float) < 0.05 / len(dm_tbl)
dm_tbl

# %% [markdown]
# All seven differences stay significant after Holm's correction. Only the strictest check, Bonferroni, would not
# confirm the GRU's lead over the other two RNNs (p = 0.011 and 0.016 against a threshold of 0.05 / 7 ≈ 0.007), so
# that lead is the least certain result; the leads over LightGBM, SARIMAX, and the naive forecasts, and ERCOT's
# lead over the GRU, pass every check.

# %% [markdown]
# ### 11.3 Residual diagnostics: Ljung-Box test
#
# If a model captured all predictable structure, its daily mean errors would be white noise. The Ljung-Box test
# (null: no autocorrelation up to lag k) is applied at 7 and 14 days.

# %%
res["ljung_box_daily_mean_error"] = {}
lb_rows = {}
for m in (best_rnn, "ercot_DF", "lgbm", "sarimax"):
    # Ljung-Box on each model's daily mean error (H0: no autocorrelation up to 7 / 14 days)
    lb = acorr_ljungbox(err[m].groupby(level=0).mean(), lags=[7, 14])
    res["ljung_box_daily_mean_error"][m] = {f"lag{int(k)}": {"Q": round(float(r.lb_stat), 2), "p": float(f"{r.lb_pvalue:.3g}")} for k, r in lb.iterrows()}
    lb_rows[LABEL[m]] = {"Q (7 days)": round(lb.loc[7, "lb_stat"], 2), "p (7 days)": float(f"{lb.loc[7, 'lb_pvalue']:.3g}"),
                         "Q (14 days)": round(lb.loc[14, "lb_stat"], 2), "p (14 days)": float(f"{lb.loc[14, 'lb_pvalue']:.3g}"),
                         "lag-1 autocorrelation": round(err[m].groupby(level=0).mean().autocorr(1), 3)}
pd.DataFrame(lb_rows).T

# %% [markdown]
# Every model, including ERCOT's, leaves autocorrelated daily errors: a day that is badly forecast tends to be
# followed by another. This is what multi-day weather regimes (heat waves, cold fronts) look like in the errors,
# and it is why the DM test uses a Newey-West variance instead of assuming independent days.

# %% [markdown]
# ### 11.4 Where the errors happen: month and lead time

# %%
ts_local = pd.DatetimeIndex(base["ts_utc"]).tz_convert(TZ)
month = ts_local.tz_localize(None).to_period("M").astype(str)  # local calendar month of each scored hour, e.g. "2026-01"
show = ["ercot_DF", best_rnn, "lgbm", "sarimax"]               # models shown in the breakdowns
abs_err = {m: np.abs(actual - preds[m]["pred"].to_numpy()) for m in show}
# MAE per month (drift and seasonality of errors) and per lead time (how error grows with forecast distance)
res["monthly_MAE"] = {m: pd.Series(abs_err[m][common], index=month[common]).groupby(level=0).mean().round(1).to_dict() for m in show}
res["MAE_by_lead"] = {m: pd.Series(abs_err[m][common], index=base["lead_h"].to_numpy()[common]).groupby(level=0).mean().round(1).to_dict() for m in show}
display(pd.DataFrame(res["monthly_MAE"]).rename(columns=LABEL))

# Figure 08: monthly MAE per model
fig, ax = plt.subplots(figsize=(9, 4))
for m, c in zip(show, (C1, C2, C3, C4)):
    s = pd.Series(res["monthly_MAE"][m])
    ax.plot(range(len(s)), s.values, color=c, marker="o", markersize=3, label=LABEL[m])
ax.set_xticks(range(len(s)))
ax.set_xticklabels([pd.Period(x, "M").strftime("%b\n%y") for x in s.index], fontsize=8)
ax.set_title("Day-ahead MAE by month of the test year")
ax.set_ylabel("MAE (MWh)")
ax.legend(loc="upper left", fontsize=8)
save(fig, "08_monthly_mae.png")

# Figure 10: MAE by lead time (lead 15 = midnight starting day D; leads 31-33 = the late-afternoon peak)
fig, ax = plt.subplots(figsize=(8, 4))
for m, c in zip(show, (C1, C2, C3, C4)):
    s = pd.Series(res["MAE_by_lead"][m])
    ax.plot(s.index, s.values, color=c, label=LABEL[m])
ax.set_title("Day-ahead MAE by lead time (hours after the 10:00 forecast)")
ax.set_xlabel("Lead time (hours)")
ax.set_ylabel("MAE (MWh)")
ax.legend(loc="upper left", fontsize=8)
save(fig, "10_mae_by_lead.png")

# %%
# Figure 07: overall MAE per model as a horizontal bar chart, best at the top
mae = {m: res["day_ahead"][m]["all"]["MAE"] for m in DA_MODELS}
order = sorted(DA_MODELS, key=mae.get)
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh([LABEL[m] for m in order][::-1], [mae[m] for m in order][::-1], color=C1, height=0.6)
for i, m in enumerate(order[::-1]):
    ax.annotate(f"{mae[m]:,.0f}", (mae[m], i), xytext=(4, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
ax.set_title("Day-ahead MAE on the test year, identical hours")
ax.set_xlabel("Mean absolute error (MWh)")
ax.grid(axis="y", visible=False)
save(fig, "07_model_mae.png")

# Figure 09: actual demand vs ERCOT and the best RNN for +/- 3 days around the highest test-year hour
peak_ts = base["ts_utc"][common].iloc[np.argmax(actual[common])]  # position-based lookup of the peak hour
win = ((base["ts_utc"] >= peak_ts - pd.Timedelta(days=3)) & (base["ts_utc"] <= peak_ts + pd.Timedelta(days=3))).to_numpy()
t_local = pd.DatetimeIndex(base["ts_utc"][win]).tz_convert(TZ)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(t_local, actual[win] / 1000, color=INK, linewidth=1.6, label="Actual")
ax.plot(t_local, preds["ercot_DF"]["pred"].to_numpy()[win] / 1000, color=C1, label=LABEL["ercot_DF"])
ax.plot(t_local, preds[best_rnn]["pred"].to_numpy()[win] / 1000, color=C2, label=LABEL[best_rnn])
ax.set_title("Week around the test-year demand peak (Texas time)")
ax.set_ylabel("Demand (GWh per hour)")
ax.legend(loc="upper left", fontsize=8)
fig.autofmt_xdate()
save(fig, "09_peak_week.png")
print("test-year peak hour:", pd.Timestamp(peak_ts).tz_convert(TZ), f"actual {actual[common].max():,.0f} MWh")

# %% [markdown]
# **Supporting numbers quoted in the report.** The cell below computes, from the saved predictions and data, the
# figures the report cites outside the main tables: forecasts at the peak hour, the peak-week error, the daily
# GRU-vs-ERCOT comparison, the worst day, the size of the training and validation sets, and the upward shift of
# the temperature-demand curve (Figure 06). It only prints; nothing is added to results.json.

# %%
# (a) Forecasts at the test-year peak hour, and MAE over the six full local days around it (20 to 25 July 2026)
i_peak = int(np.flatnonzero(common)[np.argmax(actual[common])])  # row of the highest actual demand
print(f"peak hour {pd.Timestamp(base['ts_utc'].iloc[i_peak]).tz_convert(TZ)}: actual {actual[i_peak]:,.0f} MWh")
for m in (best_rnn, "ercot_DF", "lgbm"):
    f = preds[m]["pred"].iloc[i_peak]
    print(f"  {LABEL[m]:26s} {f:,.0f} MWh (forecast minus actual {f - actual[i_peak]:+,.0f})")
pk_wk = common & (ts_local >= pd.Timestamp("2026-07-20", tz=TZ)) & (ts_local < pd.Timestamp("2026-07-26", tz=TZ))
print(f"peak week 20-25 July ({pk_wk.sum()} hours) MAE:",
      {LABEL[m]: round(float(abs_err[m][pk_wk].mean()), 1) for m in (best_rnn, "ercot_DF")})

# (b) Daily comparison: mean absolute error per forecast (one forecast per day), best RNN vs ERCOT
daily_err = pd.DataFrame({m: pd.Series(abs_err[m][common], index=pd.DatetimeIndex(base["origin_utc"])[common]).groupby(level=0).mean()
                          for m in (best_rnn, "ercot_DF")})
wins = int((daily_err[best_rnn] < daily_err["ercot_DF"]).sum())
print(f"{LABEL[best_rnn]} beat ERCOT on {wins} of {len(daily_err)} forecast days ({wins / len(daily_err):.0%})")

# (c) Worst day for the best RNN: the forecast with the highest daily MAE; the target day is the local day after
# the 10:00 origin. Averages are over that local calendar day (24 hours).
worst_day = (pd.Timestamp(daily_err[best_rnn].idxmax()).tz_convert(TZ) + pd.Timedelta(days=1)).date()
on_day = common & (ts_local.date == worst_day)
print(f"worst {LABEL[best_rnn]} day: {worst_day} | hourly averages: actual {actual[on_day].mean():,.0f}, "
      f"{LABEL[best_rnn]} {preds[best_rnn]['pred'].to_numpy()[on_day].mean():,.0f}, "
      f"ERCOT {preds['ercot_DF']['pred'].to_numpy()[on_day].mean():,.0f} MWh")

# (d) Size of the RNN training set (every hourly origin before validation) and of the validation year
n_tr = len(origins(df, df.index[0], val_start, daily=False, need_cols=WX))
n_va = len(origins(df, val_start, test_start, daily=True, need_cols=WX))
print(f"RNN training windows: {n_tr:,} | validation origins: {n_va}")

# (e) Upward shift of the temperature-demand curve (Figure 06): 2025 minus 2019 in each 2 °C band with
# at least 30 hours in both years
c19, c25 = (curve.loc[y].query("count >= 30")["mean"] for y in (2019, 2025))
shift = (c25 - c19).dropna()
print(f"2025 vs 2019 at the same temperature: +{shift.mean():,.0f} MWh on average "
      f"(+{shift.min():,.0f} to +{shift.max():,.0f} across {len(shift)} bands)")

# %% [markdown]
# ### 11.5 Week-ahead horizon (days D to D+6, no weather inputs)

# %%
wa_rows, res["week_ahead"] = {}, {}
for name, lab in (("wa_lstm", "LSTM"), ("wa_lgbm", "LightGBM"), ("wa_naive_recent", "Naive (latest same hour)"),
                  ("wa_naive_weekly", "Naive (same hour last week)")):
    wdf = load_preds(name)
    day = (wdf["lead_h"].to_numpy() - 15) // 24 + 1  # forecast day 1..7 (lead 15-38 h = day 1, and so on)
    # Overall week-ahead metrics and MAE for each of the 7 days
    by_day = pd.Series(np.abs(wdf["actual"] - wdf["pred"]).to_numpy(), index=day).groupby(level=0).mean().round(1)
    res["week_ahead"][name] = {"all": metrics(wdf["actual"], wdf["pred"]), "MAE_by_day": by_day.to_dict()}
    wa_rows[lab] = {"MAE (7 days)": res["week_ahead"][name]["all"]["MAE"], "MAPE %": res["week_ahead"][name]["all"]["MAPE_pct"],
                    **{f"day {k}": v for k, v in by_day.items()}}
pd.DataFrame(wa_rows).T

# %% [markdown]
# ### 11.6 Economic value (error volume and its market value)
#
# Forecast error has a cost because every MWh of error must be covered later, in the real-time market or by
# reserves. Value is expressed as **annual absolute error volume** (MAE × 8,760 hours) and priced at the 2025
# all-in cost of electricity in ERCOT's real-time market, **$38 per MWh**, as reported by ERCOT's Independent Market
# Monitor (Potomac Economics, *2025 State of the Market Report for the ERCOT Electricity Markets*, May 2026).
# Pricing every MWh of error at the full price is an **upper bound**: a miss usually costs the day-ahead to
# real-time price difference plus reserve costs, a fraction of the full price.

# %%
PRICE_2025 = 38.0  # $/MWh, 2025 all-in real-time cost of electricity in ERCOT (IMM 2025 State of the Market Report)
annual_energy_twh = df.loc[test_start:, "D"].sum() / 1e6  # total test-year demand, MWh -> TWh
# Annual absolute error = MAE x 8,760 hours; also shown as a share of test-year energy and priced at $38/MWh
econ = pd.DataFrame({LABEL[m]: {"MAE (MWh)": mae[m], "annual absolute error (GWh)": round(mae[m] * 8760 / 1000, 1),
                                "as % of test-year energy": round(100 * mae[m] * 8760 / 1e6 / annual_energy_twh, 2),
                                "value at $38/MWh, upper bound ($ million)": round(mae[m] * 8760 * PRICE_2025 / 1e6, 1)}
                     for m in DA_MODELS}).T
res["annual_abs_error_GWh"] = {m: round(mae[m] * 8760 / 1000, 1) for m in DA_MODELS}
res["test_year_energy_TWh"] = round(float(annual_energy_twh), 1)
print(f"test-year energy: {annual_energy_twh:,.1f} TWh")
print(f"GRU vs naive: {(mae['naive_recent'] - mae['gru']) * 8.76:,.0f} GWh/year less absolute error; "
      f"GRU vs LightGBM: {(mae['lgbm'] - mae['gru']) * 8.76:,.0f} GWh/year; ERCOT vs GRU: {(mae['gru'] - mae['ercot_DF']) * 8.76:,.0f} GWh/year")
print(f"at ${PRICE_2025:.0f}/MWh (upper bound): GRU vs naive ${(mae['naive_recent'] - mae['gru']) * 8760 * PRICE_2025 / 1e6:,.1f}M/year; "
      f"GRU vs LightGBM ${(mae['lgbm'] - mae['gru']) * 8760 * PRICE_2025 / 1e6:,.1f}M/year; ERCOT vs GRU ${(mae['gru'] - mae['ercot_DF']) * 8760 * PRICE_2025 / 1e6:,.1f}M/year")
# Save every result computed in Section 11 (the report's tables are taken from this file)
(OUT / "results.json").write_text(json.dumps(res, indent=2, default=str))
econ

# %% [markdown]
# ## 12. Conclusions
#
# **Answer to the analytics questions.**
# 1. With only public data, a forecast made at 10:00 the day before, and real (bias-corrected) GFS weather
#    forecasts, the best RNN (a GRU encoder-decoder, chosen on validation) forecasts next-day hourly ERCOT demand
#    with an MAE of 1,550.9 MWh (MAPE 2.69%).
# 2. All three RNNs beat every non-operator model on identical hours with the same tuning budget. The GRU cuts the
#    naive error by 51% versus 36% for LightGBM and 21% for SARIMAX, and its advantage over LightGBM is
#    statistically significant (Diebold-Mariano p = 2.2e-7). ERCOT's operational forecast is still about 29% more
#    accurate (1,104.0 MWh, p = 2.1e-10).
# 3. About 290 MWh of the GRU's MAE comes from weather-forecast error (1,261.8 MWh with actual weather). Errors are
#    largest in January, in the coldest 5% of hours, and for the evening peak of the target day (lead 31 to 33 hours),
#    and they persist across days for every model. At a week-ahead horizon without weather, the LSTM and LightGBM are
#    tied (MAE about 3,640 MWh), about 14% better than naive: beyond two days, missing weather forecasts matter more
#    than the model.
#
# **Assumptions and limits.** The 10:00 origin is an assumption (ERCOT's issue time is not published). Models are
# trained on actual weather and tested on forecasts. Recorded demand during load shedding (Uri) is not true demand.
# The test year is a single year, and ERCOT's forecast likely uses inputs this study does not have.
#
# **Future work.** Train on archived weather forecasts as they accumulate; add probabilistic (quantile) forecasts
# for reserve planning; add longer-range weather forecasts for the week-ahead horizon; test pretrained time-series
# foundation models (for example Chronos) against the GRU; retrain on a rolling schedule to track demand growth.
