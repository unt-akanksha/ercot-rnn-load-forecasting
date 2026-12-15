"""Exogenous-variable check: same LightGBM on lag + calendar features, with vs without weather.

Day-ahead setting: only demand lags >= 24 h. Weather is the actual value at the target hour, a
perfect-forecast proxy, so the gain is an upper bound. Test = last 365 days of demand (same window as
the EDA benchmarks), limited to hours where all inputs exist. Validation = the 365 days before test,
used only for early stopping. Writes reports/exog_check.json.

Two target modes: "level" (raw MWh) and "ratio" (demand and demand-lag inputs divided by the mean of
the 168 h ending 24 h earlier).
Trees cannot predict outside the training range, so with demand growing ~27% since 2019 the level
target under-forecasts recent peaks; the ratio target removes the level and is the fairer test.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/Chicago"
SEED = 42
PARAMS = {"objective": "regression_l1", "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 50,
          "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "n_estimators": 3000,
          "random_state": SEED, "deterministic": True, "verbose": -1}


def load_demand() -> pd.DataFrame:
    path = sorted((ROOT / "data" / "raw").glob("eia930_erco_D_DF_hourly_*.csv"))[-1]
    raw = pd.read_csv(path)
    raw["ts"] = pd.to_datetime(raw["period"], format="%Y-%m-%dT%H", utc=True)
    df = raw.pivot(index="ts", columns="type", values="value").astype(float)
    d_last = df["D"].last_valid_index()
    full = pd.date_range(df.index.min(), d_last, freq="h", tz="UTC", name="ts")
    return df.reindex(full)


def load_weather() -> pd.DataFrame:
    frames = []
    for path in sorted((ROOT / "data" / "raw" / "weather").glob("openmeteo_era5_*.json")):
        h = json.loads(path.read_text())["hourly"]
        w = pd.DataFrame(h)
        w["ts"] = pd.to_datetime(w["time"], utc=True)
        frames.append(w.set_index("ts").drop(columns="time"))
    # Equal-weight average over the four cities
    return pd.concat(frames).groupby(level=0).mean()


def features(df: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    y = df["D"].interpolate(limit=2)  # fills the single DST hour for lag features only
    X = pd.DataFrame(index=df.index)
    for lag in (24, 48, 72, 168, 336):
        X[f"lag{lag}"] = y.shift(lag)
    X["roll24_mean_l24"] = y.shift(24).rolling(24).mean()
    X["roll168_mean_l24"] = y.shift(24).rolling(168).mean()
    local = df.index.tz_convert(TZ)
    hol = USFederalHolidayCalendar().holidays(start="2018-12-01", end="2027-01-31")
    X["hour"] = local.hour
    X["dow"] = local.day_of_week
    X["month"] = local.month
    X["doy_sin"] = np.sin(2 * np.pi * local.day_of_year / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * local.day_of_year / 365.25)
    X["holiday"] = local.normalize().tz_localize(None).isin(hol).astype(int)
    w = w.reindex(df.index)
    X["w_temp"] = w["temperature_2m"]
    X["w_dew"] = w["dew_point_2m"]
    X["w_rh"] = w["relative_humidity_2m"]
    X["w_temp_roll24"] = w["temperature_2m"].rolling(24).mean()
    X["w_temp_delta24"] = w["temperature_2m"] - w["temperature_2m"].shift(24)
    return X


def metrics(y: pd.Series, p: pd.Series) -> dict:
    e = y - p
    return {"n": int(len(y)), "MAE": round(float(e.abs().mean()), 1), "RMSE": round(float(np.sqrt((e ** 2).mean())), 1),
            "MAPE_pct": round(float((e.abs() / y).mean() * 100), 2)}


def fit_predict(X: pd.DataFrame, y: pd.Series, tr, va, te) -> tuple[pd.Series, int]:
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(X[tr], y[tr], eval_X=(X[va],), eval_y=(y[va],), eval_metric="l1",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return pd.Series(model.predict(X[te]), index=X.index[te]), int(model.best_iteration_)


def main() -> None:
    df, w = load_demand(), load_weather()
    X = features(df, w)
    y = df["D"]
    weather_cols = [c for c in X.columns if c.startswith("w_")]
    base_cols = [c for c in X.columns if c not in weather_cols]

    last = y.last_valid_index()
    test_start = last - pd.Timedelta(days=365) + pd.Timedelta(hours=1)
    val_start = test_start - pd.Timedelta(days=365)
    ok = y.notna() & X.notna().all(axis=1)  # identical rows for both models
    tr = ok & (X.index < val_start)
    va = ok & (X.index >= val_start) & (X.index < test_start)
    te = ok & (X.index >= test_start)
    print(f"Weather nulls (4-city mean temp): {int(w['temperature_2m'].isna().sum())}, "
          f"last non-null {w['temperature_2m'].last_valid_index()}")
    print(f"train {tr.sum():,} h [{X.index[tr][0]} .. {X.index[tr][-1]}], val {va.sum():,} h, "
          f"test {te.sum():,} h [{X.index[te][0]} .. {X.index[te][-1]}]")

    yt, temp = y[te], X.loc[te, "w_temp"]
    out: dict = {"test_window_utc": [str(X.index[te][0]), str(X.index[te][-1])],
                 "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}}
    for mode in ("level", "ratio"):
        Xm, bc = X, base_cols
        if mode == "ratio":  # scale target AND demand-level inputs by the same lagged weekly mean
            scale = X["roll168_mean_l24"]
            Xm = X.copy()
            lag_cols = [c for c in X.columns if c.startswith(("lag", "roll"))]
            Xm[lag_cols] = X[lag_cols].div(scale, axis=0)
            Xm = Xm.drop(columns="roll168_mean_l24")
            bc = [c for c in base_cols if c != "roll168_mean_l24"]
        else:
            scale = pd.Series(1.0, index=X.index)
        p_base, it_base = fit_predict(Xm[bc], y / scale, tr, va, te)
        p_wx, it_wx = fit_predict(Xm[bc + weather_cols], y / scale, tr, va, te)
        out[mode] = evaluate(df, X, yt, temp, te, p_base * scale[te], p_wx * scale[te], it_base, it_wx)
    print(json.dumps(out, indent=2))
    (ROOT / "reports" / "exog_check.json").write_text(json.dumps(out, indent=2))


def evaluate(df, X, yt, temp, te, p_base, p_wx, it_base, it_wx) -> dict:
    hot, cold = temp >= temp.quantile(0.95), temp <= temp.quantile(0.05)
    df_te = df.loc[te, "DF"]
    has_df = df_te.notna()
    res: dict = {"best_iter": {"no_weather": it_base, "with_weather": it_wx},
                 "temp_thresholds_C": {"hot_p95": round(float(temp.quantile(0.95)), 2),
                                       "cold_p05": round(float(temp.quantile(0.05)), 2)}}
    for name, mask in [("all", pd.Series(True, index=yt.index)), ("hottest_5pct", hot), ("coldest_5pct", cold)]:
        a, b = metrics(yt[mask], p_base[mask]), metrics(yt[mask], p_wx[mask])
        m_df = mask & has_df
        res[name] = {"no_weather": a, "with_weather": b,
                     "MAE_improvement_pct": round(100 * (a["MAE"] - b["MAE"]) / a["MAE"], 1),
                     "bias_with_weather_MWh": round(float((yt[mask] - p_wx[mask]).mean()), 1),
                     "ercot_DF_same_hours": metrics(yt[m_df], df_te[m_df])}
    res["max_pred_with_weather"] = round(float(p_wx.max()), 1)
    return res


if __name__ == "__main__":
    main()
