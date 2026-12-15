"""Final evaluation of all models on identical test hours.

- Day-ahead table: MAE, RMSE, MAPE, bias overall and in the hottest / coldest 5% of hours (ERA5 temperature).
  Restricted to hours where every model and ERCOT DF exist.
- RNN seed spread (mean ± sd of single-seed MAE) and the 3-seed ensemble.
- The "best RNN" is picked by validation MAE (not test) to avoid selection bias.
- Monthly MAE (drift), MAE by lead time, Diebold-Mariano tests on daily mean absolute errors
  (Newey-West variance, Harvey-Leybourne-Newbold small-sample correction), Ljung-Box on residuals.
- Week-ahead table by forecast day.
Writes reports/final/results.json and figures 07-10.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

style = importlib.import_module("03_eda")
PRED = H.PRED_DIR
OUT = H.ROOT / "reports" / "final"
LABEL = {"ercot_DF": "ERCOT day-ahead forecast", "lstm": "LSTM", "gru": "GRU", "attn": "LSTM + attention",
         "lgbm": "LightGBM", "sarimax": "SARIMAX", "naive_recent": "Naive (latest same hour)",
         "naive_168h": "Naive (same hour last week)"}
DA_MODELS = ["ercot_DF", "lstm", "gru", "attn", "lgbm", "sarimax", "naive_recent", "naive_168h"]


def mets(a, p) -> dict:
    return H.metrics(np.asarray(a), np.asarray(p))


def dm_test(e1: pd.Series, e2: pd.Series, lag: int = 7) -> dict:
    """DM test on daily mean absolute errors; positive stat means model 1 has larger loss."""
    d = (e1.abs().groupby(level=0).mean() - e2.abs().groupby(level=0).mean()).dropna().to_numpy()
    n, dbar = len(d), d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(lag + 1)]
    lrv = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    dm = dbar / np.sqrt(lrv / n)
    h = 1  # one daily loss per origin
    dm_hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(dm_hln), df=n - 1)
    return {"n_days": n, "mean_daily_loss_diff_MWh": round(float(dbar), 1), "DM_stat": round(float(dm_hln), 3), "p_value": float(f"{p:.3g}")}


def main() -> None:
    df = H.load_frame()
    preds = {}
    for name in DA_MODELS + ["lstm_actualwx", "gru_actualwx", "attn_actualwx", "lgbm_actualwx", "sarimax_actualwx"]:
        p = PRED / f"{name}.parquet"
        if p.exists():
            preds[name] = pd.read_parquet(p)
    base = preds["ercot_DF"]
    common = base["pred"].notna().to_numpy().copy()
    for p in preds.values():
        assert (p["ts_utc"].to_numpy() == base["ts_utc"].to_numpy()).all()
        common &= p["pred"].notna().to_numpy()
    actual = base["actual"].to_numpy()
    temp = df["temp"].reindex(pd.DatetimeIndex(base["ts_utc"])).to_numpy()
    hot = common & (temp >= np.nanquantile(temp[common], 0.95))
    cold = common & (temp <= np.nanquantile(temp[common], 0.05))
    res = {"n_hours_common": int(common.sum()), "test_target_window_utc": [str(base.ts_utc[common].min()), str(base.ts_utc[common].max())],
           "hot_threshold_C": round(float(np.nanquantile(temp[common], 0.95)), 2),
           "cold_threshold_C": round(float(np.nanquantile(temp[common], 0.05)), 2), "day_ahead": {}}
    for name, p in preds.items():
        res["day_ahead"][name] = {k: mets(actual[m], p["pred"].to_numpy()[m]) for k, m in [("all", common), ("hottest_5pct", hot), ("coldest_5pct", cold)]}

    # Seed spread and best RNN by validation MAE
    seeds, val = {}, {}
    for cell in ("lstm", "gru", "attn"):
        f = OUT / f"rnn_tuning_{cell}.json"
        if not f.exists():
            continue
        tj = json.loads(f.read_text())
        val[cell] = float(np.mean(list(tj["seed_val_MAE"].values())))
        maes = [mets(actual[common], pd.read_parquet(PRED / f"{cell}_s{s}.parquet")["pred"].to_numpy()[common])["MAE"] for s in (42, 43, 44)]
        seeds[cell] = {"single_seed_MAE": maes, "mean": round(float(np.mean(maes)), 1), "sd": round(float(np.std(maes, ddof=1)), 1),
                       "best_config": tj["best_config"], "mean_val_MAE": round(val[cell], 1)}
    res["rnn_seeds"] = seeds
    best_rnn = min(val, key=val.get)
    res["best_rnn_by_validation"] = best_rnn

    # Monthly MAE (drift) and MAE by lead
    ts = pd.DatetimeIndex(base["ts_utc"]).tz_convert(H.TZ)
    month = ts.tz_localize(None).to_period("M").astype(str)
    show = [m for m in ("ercot_DF", best_rnn, "lgbm", "sarimax") if m in preds]
    res["monthly_MAE"] = {m: pd.Series(np.abs(actual - preds[m]["pred"].to_numpy())[common], index=month[common]).groupby(level=0).mean().round(1).to_dict() for m in show}
    res["MAE_by_lead"] = {m: pd.Series(np.abs(actual - preds[m]["pred"].to_numpy())[common], index=base["lead_h"].to_numpy()[common]).groupby(level=0).mean().round(1).to_dict() for m in show}

    # Diebold-Mariano: best RNN vs every other model (daily losses keyed by origin)
    origin = pd.DatetimeIndex(base["origin_utc"])[common]
    err = {m: pd.Series(actual[common] - preds[m]["pred"].to_numpy()[common], index=origin) for m in DA_MODELS if m in preds}
    res["diebold_mariano_vs_best_rnn"] = {m: dm_test(err[best_rnn], err[m]) for m in err if m != best_rnn}

    # Residual diagnostics for the best RNN and ERCOT: Ljung-Box on daily mean errors
    res["ljung_box_daily_mean_error"] = {}
    for m in (best_rnn, "ercot_DF", "lgbm"):
        daily = err[m].groupby(level=0).mean()
        lb = acorr_ljungbox(daily, lags=[7, 14])
        res["ljung_box_daily_mean_error"][m] = {f"lag{int(k)}": {"Q": round(float(r.lb_stat), 2), "p": float(f"{r.lb_pvalue:.3g}")} for k, r in lb.iterrows()}

    # Week-ahead
    wa = {}
    for name in ("wa_lstm", "wa_lgbm", "wa_naive_weekly", "wa_naive_recent"):
        p = PRED / f"{name}.parquet"
        if p.exists():
            w = pd.read_parquet(p)
            day = (w["lead_h"].to_numpy() - 15) // 24 + 1
            wa[name] = {"all": mets(w["actual"], w["pred"]),
                        "MAE_by_day": pd.Series(np.abs(w["actual"] - w["pred"]).to_numpy(), index=day).groupby(level=0).mean().round(1).to_dict()}
    res["week_ahead"] = wa

    # Annual error volume vs naive (MWh), for the economic discussion
    mae = {m: res["day_ahead"][m]["all"]["MAE"] for m in DA_MODELS if m in preds}
    res["annual_abs_error_GWh"] = {m: round(v * 8760 / 1000, 1) for m, v in mae.items()}

    # ---------- Figures ----------
    # 07: MAE by model (horizontal bars, single series)
    order = sorted([m for m in DA_MODELS if m in preds], key=lambda m: mae[m])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh([LABEL[m] for m in order][::-1], [mae[m] for m in order][::-1], color=style.C1, height=0.6)
    for i, m in enumerate(order[::-1]):
        ax.annotate(f"{mae[m]:,.0f}", (mae[m], i), xytext=(4, 0), textcoords="offset points", va="center", color=style.INK, fontsize=9)
    ax.set_title("Day-ahead MAE on the test year, identical hours")
    ax.set_xlabel("Mean absolute error (MWh)")
    ax.grid(axis="y", visible=False)
    style.save(fig, "07_model_mae.png")

    # 08: monthly MAE (drift)
    fig, ax = plt.subplots(figsize=(9, 4))
    for m, c in zip(show, (style.C1, style.C2, style.C3, "#eda100")):
        s = pd.Series(res["monthly_MAE"][m])
        ax.plot(range(len(s)), s.values, color=c, marker="o", markersize=3, label=LABEL[m])
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels([pd.Period(x, "M").strftime("%b\n%y") for x in s.index], rotation=0, fontsize=8)
    ax.set_title("Day-ahead MAE by month of the test year")
    ax.set_ylabel("MAE (MWh)")
    ax.legend(loc="upper left", fontsize=8)
    style.save(fig, "08_monthly_mae.png")

    # 09: example week around the test-year peak: actual vs best RNN vs ERCOT
    peak_ts = base["ts_utc"][common].iloc[np.argmax(actual[common])]
    win = (base["ts_utc"] >= peak_ts - pd.Timedelta(days=3)) & (base["ts_utc"] <= peak_ts + pd.Timedelta(days=3))
    t_local = pd.DatetimeIndex(base["ts_utc"][win]).tz_convert(H.TZ)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t_local, actual[win] / 1000, color=style.INK, linewidth=1.6, label="Actual")
    ax.plot(t_local, preds[best_rnn]["pred"][win] / 1000, color=style.C2, label=LABEL[best_rnn])
    ax.plot(t_local, preds["ercot_DF"]["pred"][win] / 1000, color=style.C1, label=LABEL["ercot_DF"])
    ax.set_title("Week around the test-year demand peak (Texas time)")
    ax.set_ylabel("Demand (GWh per hour)")
    ax.legend(loc="upper left", fontsize=8)
    fig.autofmt_xdate()
    style.save(fig, "09_peak_week.png")

    # 10: MAE by lead
    fig, ax = plt.subplots(figsize=(8, 4))
    for m, c in zip(show, (style.C1, style.C2, style.C3, "#eda100")):
        s = pd.Series(res["MAE_by_lead"][m])
        ax.plot(s.index, s.values, color=c, label=LABEL[m])
    ax.set_title("Day-ahead MAE by lead time (hours after the 10:00 forecast)")
    ax.set_xlabel("Lead time (hours)")
    ax.set_ylabel("MAE (MWh)")
    ax.legend(loc="upper left", fontsize=8)
    style.save(fig, "10_mae_by_lead.png")

    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"common hours: {res['n_hours_common']} | best RNN (validation): {best_rnn}")
    for m in [x for x in DA_MODELS if x in preds] + [x for x in preds if x.endswith("actualwx")]:
        r = res["day_ahead"][m]
        print(f"  {m:18s} MAE {r['all']['MAE']:7.1f} RMSE {r['all']['RMSE']:7.1f} MAPE {r['all']['MAPE_pct']:5.2f} bias {r['all']['bias']:7.1f} | hot {r['hottest_5pct']['MAE']:7.1f} | cold {r['coldest_5pct']['MAE']:7.1f}")
    print("seeds:", {k: (v["mean"], v["sd"], v["mean_val_MAE"]) for k, v in seeds.items()})
    print("DM vs best RNN:", json.dumps(res["diebold_mariano_vs_best_rnn"]))
    print("Ljung-Box:", json.dumps(res["ljung_box_daily_mean_error"]))
    print("week-ahead:", json.dumps({k: (v["all"]["MAE"], v["MAE_by_day"]) for k, v in wa.items()}))


if __name__ == "__main__":
    main()
