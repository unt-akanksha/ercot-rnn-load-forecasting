"""Residual diagnostics for the chosen SARIMAX model (report rubric: conditions checked for inference).

Refits the chosen "rich" specification on the same two-year window as the final run (same code as the notebook,
section 8), checks that the coefficients reproduce reports/final/sarimax_fit.json, and tests the in-sample
residuals: Ljung-Box (autocorrelation), Jarque-Bera (normality), and statsmodels' heteroskedasticity test.
Output: reports/final/sarimax_diagnostics.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_frame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "final"
warnings.filterwarnings("ignore")

SPEC = (6, 4, True)  # "rich": 6 daily and 4 weekly Fourier pairs, interactions on


def sarimax_exog(frame: pd.DataFrame, temp: pd.Series) -> pd.DataFrame:
    kd, kw, inter = SPEC
    h, wk = frame["hour"].to_numpy(), frame["dow"].to_numpy() * 24 + frame["hour"].to_numpy()
    X = pd.DataFrame(index=frame.index)
    for k in range(1, kd + 1):
        X[f"d_sin{k}"], X[f"d_cos{k}"] = np.sin(2 * np.pi * k * h / 24), np.cos(2 * np.pi * k * h / 24)
    for k in range(1, kw + 1):
        X[f"w_sin{k}"], X[f"w_cos{k}"] = np.sin(2 * np.pi * k * wk / 168), np.cos(2 * np.pi * k * wk / 168)
    X["cdh"], X["hdh"] = np.maximum(temp.to_numpy() - 18.0, 0), np.maximum(18.0 - temp.to_numpy(), 0)
    X["cdh2"] = X["cdh"] ** 2
    if inter:
        X["hdh2"] = X["hdh"] ** 2
        for k in (1, 2):
            X[f"cdh_dsin{k}"], X[f"cdh_dcos{k}"] = X["cdh"] * X[f"d_sin{k}"], X["cdh"] * X[f"d_cos{k}"]
        X["hdh_dsin1"], X["hdh_dcos1"] = X["hdh"] * X["d_sin1"], X["hdh"] * X["d_cos1"]
    X["holiday"] = frame["holiday"].to_numpy()
    return X


def main() -> None:
    df = load_frame()
    saved = json.loads((OUT / "sarimax_fit.json").read_text())
    fit_lo, val_start = (pd.Timestamp(t) for t in saved["fit_window_utc"])  # same window as the final fit
    m = (df.index >= fit_lo) & (df.index < val_start)
    y_log = np.log(df["D_filled"])
    X = sarimax_exog(df, df["temp"])
    t0 = time.time()
    res = SARIMAX(y_log[m], exog=X[m], order=(2, 1, 2), trend="n").fit(disp=False, maxiter=200)
    print(f"fit {time.time() - t0:.0f}s, n={int(m.sum())}, AIC {res.aic:.1f}")

    diffs = [abs(float(res.params[k]) - v) for k, v in saved["params"].items()]
    reproduced = max(diffs) < 1e-3
    print(f"coefficients reproduce saved fit: {reproduced} (max abs diff {max(diffs):.2e})")

    resid = res.resid.iloc[1:]  # first residual reflects differencing initialization
    lb = acorr_ljungbox(resid, lags=[24, 168])
    jb = res.test_normality("jarquebera")[0]  # statistic, p, skew, kurtosis
    het = res.test_heteroskedasticity("breakvar")[0]  # statistic, p
    acf = {lag: float(resid.autocorr(lag)) for lag in (1, 24, 168)}
    pvals = res.pvalues
    weather = [c for c in X.columns if c.startswith(("cdh", "hdh"))]
    out = {
        "fit_window_utc": [str(fit_lo), str(val_start)],
        "n_obs": int(m.sum()),
        "coefficients_reproduce_saved_fit": bool(reproduced),
        "max_abs_coef_diff": float(max(diffs)),
        "ljung_box": {str(k): {"Q": round(float(lb.loc[k, "lb_stat"]), 1), "p": float(f"{lb.loc[k, 'lb_pvalue']:.3g}")} for k in (24, 168)},
        "residual_autocorrelation": {str(k): round(v, 3) for k, v in acf.items()},
        "jarque_bera": {"stat": round(float(jb[0]), 1), "p": float(f"{jb[1]:.3g}"), "skew": round(float(jb[2]), 3),
                        "kurtosis": round(float(jb[3]), 2)},
        "heteroskedasticity_breakvar": {"stat": round(float(het[0]), 3), "p": float(f"{het[1]:.3g}")},
        "residual_sd_log": round(float(resid.std()), 5),
        "weather_terms_p_below_0.05": int((pvals[weather] < 0.05).sum()),
        "weather_terms_total": len(weather),
    }
    (OUT / "sarimax_diagnostics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
