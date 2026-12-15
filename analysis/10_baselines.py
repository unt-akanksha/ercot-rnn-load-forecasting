"""Day-ahead baselines in the shared harness: naive, ERCOT DF, LightGBM, SARIMAX.

All use the harness origin (10:00 CDT on D-1), identical test hours, and bias-corrected GFS weather
forecasts at test time (models are trained on actual ERA5 weather, like the RNNs).

LightGBM: one direct model over all lead times. Demand inputs and target are divided by the mean demand of
  the 168 h before the origin (same level scaling as the RNNs). Tuning: 8 random configurations, chosen by
  validation MAE (the same budget the RNNs get).
SARIMAX: regression with ARIMA(2,1,2) errors on log demand (order chosen by AIC among (1,1,1), (2,1,1), (2,1,2));
  exogenous Fourier terms (daily, weekly), cooling / heating degree-hours, holiday. Three specifications
  (base, rich with temperature x time-of-day interactions, rich + seasonal ARMA(1,1) at lag 24) are compared on
  validation MAE. Fitted on the 2 years before validation; at each origin the model is re-filtered on the last
  30 days and forecast 38 h ahead.

Usage: python analysis/10_baselines.py --model naive|lgbm|sarimax
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

SEED = 42
OUT = H.ROOT / "reports" / "final"


def run_naive(df: pd.DataFrame, orig: np.ndarray) -> None:
    fut = H.score_index(orig)
    lead = np.arange(H.SCORE.start, H.SCORE.stop) + 1
    D = df["D_filled"].to_numpy()
    H.save_preds("naive_recent", df, orig, D[fut - 24 * np.ceil(lead / 24).astype(int)])
    H.save_preds("naive_168h", df, orig, D[fut - 168])
    H.save_preds("ercot_DF", df, orig, df["DF"].to_numpy()[fut])
    print("saved naive_recent, naive_168h, ercot_DF")


# ---------------- LightGBM ----------------
def lgbm_rows(df: pd.DataFrame, orig: np.ndarray, steps: np.ndarray, wx: pd.DataFrame):
    """Feature matrix for (origin, step) pairs. wx = harness.future_weather(...) frame."""
    D = df["D_filled"].to_numpy()
    o = np.repeat(orig, len(steps))
    k = np.tile(steps, len(orig))
    t = o + k
    lead = k + 1
    cs = np.concatenate([[0.0], np.cumsum(D)])
    scale = (cs[o] - cs[o - 168]) / 168
    use1 = k <= H.DAY1_MAX_STEP
    X = pd.DataFrame({
        "lead": lead,
        "last_obs": D[o - 1] / scale,
        "same_hour_latest": D[t - 24 * np.ceil(lead / 24).astype(int)] / scale,
        "same_hour_lastweek": D[t - 168] / scale,
        "same_hour_2weeks": D[t - 336] / scale,
        "mean_last24": (cs[o] - cs[o - 24]) / 24 / scale,
        "hour": df["hour"].to_numpy()[t], "dow": df["dow"].to_numpy()[t], "month": df["month"].to_numpy()[t],
        "doy_sin": df["doy_sin"].to_numpy()[t], "doy_cos": df["doy_cos"].to_numpy()[t],
        "holiday": df["holiday"].to_numpy()[t],
    })
    for c in H.WX:
        X[c] = np.where(use1, wx[f"{c}_d1"].to_numpy()[t], wx[f"{c}_d2"].to_numpy()[t])
    y = df["D"].to_numpy()[t] / scale
    return X, y, scale


def run_lgbm(df: pd.DataFrame, orig_te: np.ndarray) -> None:
    import lightgbm as lgb
    val_start, test_start, _ = H.split_bounds(df)
    bias = H.forecast_bias(df)
    wx_act = H.future_weather(df, "actual")
    wx_te = H.future_weather(df, "forecast_bc", bias)
    all_steps = np.arange(H.H_OUT)
    scored = np.arange(H.SCORE.start, H.SCORE.stop)

    tr_all = H.origins(df, df.index[0], val_start, daily=False, need_cols=H.WX)
    tr = tr_all[df.index[tr_all].hour % 3 == 0]  # every 3rd hour keeps rows manageable
    va = H.origins(df, val_start, test_start, daily=True, need_cols=H.WX)
    Xtr, ytr, _ = lgbm_rows(df, tr, all_steps, wx_act)
    Xva, yva, sva = lgbm_rows(df, va, scored, wx_act)
    print(f"LightGBM rows: train {len(Xtr):,} ({len(tr):,} origins), val {len(Xva):,} ({len(va)} days)", flush=True)

    rng = np.random.default_rng(SEED)
    trials = []
    for i in range(8):
        params = {"objective": "regression_l1", "n_estimators": 5000, "random_state": SEED, "verbose": -1,
                  "deterministic": True, "subsample_freq": 1,
                  "learning_rate": float(rng.choice([0.02, 0.03, 0.05])),
                  "num_leaves": int(rng.choice([31, 63, 127, 255])),
                  "min_child_samples": int(rng.choice([20, 50, 100, 200])),
                  "subsample": float(rng.choice([0.7, 0.8, 1.0])),
                  "colsample_bytree": float(rng.choice([0.6, 0.8, 1.0]))}
        m = lgb.LGBMRegressor(**params)
        m.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), eval_metric="l1",
              callbacks=[lgb.early_stopping(200, verbose=False)])
        val_mae = float(np.abs((m.predict(Xva) - yva) * sva).mean())
        trials.append({"trial": i, "val_MAE": round(val_mae, 1), "best_iter": int(m.best_iteration_),
                       **{k: v for k, v in params.items() if k in ("learning_rate", "num_leaves", "min_child_samples", "subsample", "colsample_bytree")}})
        print(f"  trial {i}: val MAE {val_mae:8.1f} | {trials[-1]}", flush=True)
        if val_mae <= min(t["val_MAE"] for t in trials):
            best_model = m

    best = min(trials, key=lambda t: t["val_MAE"])
    out = {}
    for mode, wx in [("forecast_bc", wx_te), ("actual", wx_act)]:
        Xte, _, ste = lgbm_rows(df, orig_te, scored, wx)
        pred = best_model.predict(Xte) * ste
        name = "lgbm" if mode == "forecast_bc" else "lgbm_actualwx"
        H.save_preds(name, df, orig_te, pred.reshape(len(orig_te), -1))
        out[name] = name
    imp = dict(zip(Xtr.columns, best_model.feature_importances_.tolist()))
    (OUT / "lgbm_tuning.json").write_text(json.dumps({"trials": trials, "best": best, "feature_importance_splits": imp}, indent=2))
    print("best:", best, "| saved lgbm, lgbm_actualwx")


# ---------------- SARIMAX ----------------
SARIMAX_SPECS = {  # name: (daily Fourier K, weekly Fourier K, temperature x time-of-day interactions, seasonal order)
    "base": (3, 2, False, (0, 0, 0, 0)),
    "rich": (6, 4, True, (0, 0, 0, 0)),
    "rich_s24": (6, 4, True, (1, 0, 1, 24)),
}


def sarimax_exog(df: pd.DataFrame, temp: pd.Series, spec: str = "base") -> pd.DataFrame:
    kd, kw, inter, _ = SARIMAX_SPECS[spec]
    h, w = df["hour"].to_numpy(), (df["dow"].to_numpy() * 24 + df["hour"].to_numpy())
    X = pd.DataFrame(index=df.index)
    for k in range(1, kd + 1):
        X[f"d_sin{k}"], X[f"d_cos{k}"] = np.sin(2 * np.pi * k * h / 24), np.cos(2 * np.pi * k * h / 24)
    for k in range(1, kw + 1):
        X[f"w_sin{k}"], X[f"w_cos{k}"] = np.sin(2 * np.pi * k * w / 168), np.cos(2 * np.pi * k * w / 168)
    X["cdh"] = np.maximum(temp.to_numpy() - 18.0, 0)  # cooling degree-hours, base 18 °C
    X["hdh"] = np.maximum(18.0 - temp.to_numpy(), 0)  # heating degree-hours
    X["cdh2"] = X["cdh"] ** 2
    if inter:  # temperature response that varies over the day
        X["hdh2"] = X["hdh"] ** 2
        for k in (1, 2):
            X[f"cdh_dsin{k}"], X[f"cdh_dcos{k}"] = X["cdh"] * X[f"d_sin{k}"], X["cdh"] * X[f"d_cos{k}"]
        X["hdh_dsin1"], X["hdh_dcos1"] = X["hdh"] * X["d_sin1"], X["hdh"] * X["d_cos1"]
    X["holiday"] = df["holiday"].to_numpy()
    return X


def sarimax_forecast(res, df, y, spec, orig, wx) -> np.ndarray:
    """Re-filter the fitted model on the 30 days before each origin and forecast 38 h; return scored steps."""
    X_hist = sarimax_exog(df, df["temp"], spec)
    steps = np.arange(H.H_OUT)
    out = []
    for o in orig:
        temp_f = np.where(steps <= H.DAY1_MAX_STEP, wx["temp_d1"].to_numpy()[o + steps], wx["temp_d2"].to_numpy()[o + steps])
        Xf = sarimax_exog(df.iloc[o:o + H.H_OUT], pd.Series(temp_f, index=df.index[o:o + H.H_OUT]), spec)
        r = res.apply(y.iloc[o - 720:o], exog=X_hist.iloc[o - 720:o])
        out.append(np.exp(r.forecast(H.H_OUT, exog=Xf).to_numpy())[H.SCORE])
    return np.array(out)


def run_sarimax(df: pd.DataFrame, orig_te: np.ndarray) -> None:
    """Order (2,1,2) chosen by AIC earlier; specification chosen by validation MAE among 3 candidates."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    warnings.filterwarnings("ignore")
    val_start, test_start, _ = H.split_bounds(df)
    fit_lo = val_start - pd.Timedelta(days=730)
    y = np.log(df["D_filled"])
    m = (df.index >= fit_lo) & (df.index < val_start)
    va = H.origins(df, val_start, test_start, daily=True, need_cols=H.WX)
    y_va = df["D"].to_numpy()[H.score_index(va)]
    wx_act = H.future_weather(df, "actual")
    trials, fits = [], {}
    for spec, (_, _, _, sorder) in SARIMAX_SPECS.items():
        t0 = time.time()
        X = sarimax_exog(df, df["temp"], spec)
        res = SARIMAX(y[m], exog=X[m], order=(2, 1, 2), seasonal_order=sorder, trend="n").fit(disp=False, maxiter=200)
        val_mae = float(np.abs(y_va - sarimax_forecast(res, df, y, spec, va, wx_act)).mean())
        fits[spec] = res
        trials.append({"spec": spec, "n_exog": X.shape[1], "seasonal_order": list(sorder), "aic": round(res.aic, 1),
                       "val_MAE": round(val_mae, 1), "seconds": round(time.time() - t0)})
        print(f"  SARIMAX {spec}: val MAE {val_mae:8.1f} AIC {res.aic:.1f} ({time.time() - t0:.0f}s)", flush=True)
    best = min(trials, key=lambda t: t["val_MAE"])
    spec, res = best["spec"], fits[best["spec"]]
    bias = H.forecast_bias(df)
    for mode in ("forecast_bc", "actual"):
        pred = sarimax_forecast(res, df, y, spec, orig_te, H.future_weather(df, mode, bias))
        name = "sarimax" if mode == "forecast_bc" else "sarimax_actualwx"
        H.save_preds(name, df, orig_te, pred)
        print(f"saved {name} (spec {spec})", flush=True)
    (OUT / "sarimax_fit.json").write_text(json.dumps({
        "fit_window_utc": [str(fit_lo), str(val_start)], "order": [2, 1, 2], "trials": trials, "chosen_spec": spec,
        "params": {k: round(float(v), 5) for k, v in res.params.items()}}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["naive", "lgbm", "sarimax"], required=True)
    args = ap.parse_args()
    df = H.load_frame()
    orig = H.test_origins(df)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"test origins: {len(orig)} | scored hours: {len(orig) * (H.SCORE.stop - H.SCORE.start)}", flush=True)
    {"naive": run_naive, "lgbm": run_lgbm, "sarimax": run_sarimax}[args.model](df, orig)


if __name__ == "__main__":
    main()
