"""Collect every number used in the slides from saved results (no hand-typed figures)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
from harness import load_frame  # noqa: E402

r = json.loads((ROOT / "reports/final/results.json").read_text())
da = r["day_ahead"]
out = {
    "mae": {k: da[k]["all"]["MAE"] for k in ("ercot_DF", "gru", "lstm", "attn", "lgbm", "sarimax", "naive_recent")},
    "mae_actualwx": {k: da[f"{k}_actualwx"]["all"]["MAE"] for k in ("gru", "lstm")},
    "cold": {k: da[k]["coldest_5pct"] for k in ("ercot_DF", "gru")},
    "monthly": {k: r["monthly_MAE"][k] for k in ("ercot_DF", "gru")},
    "week_ahead": {k: r["week_ahead"][k]["all"]["MAE"] for k in r["week_ahead"]},
    "wa_lstm_day1": r["week_ahead"]["wa_lstm"]["MAE_by_day"]["1"],
    "annual_GWh": r["annual_abs_error_GWh"],
    "energy_TWh": r["test_year_energy_TWh"],
    "dm": {k: r["diebold_mariano_vs_best_rnn"][k]["p_value"] for k in ("ercot_DF", "lgbm")},
}
# Temperature-demand curve (2 °C bins, Texas time), 2019 vs 2025, bins with >= 20 hours in both years
df = load_frame().tz_convert("America/Chicago")
d = df[["D", "temp"]].dropna()
curves = {}
for y in (2019, 2025):
    g = d[d.index.year == y]
    b = np.floor(g["temp"] / 2) * 2 + 1
    m = g.groupby(b)["D"].agg(["mean", "size"])
    curves[y] = m[m["size"] >= 20]["mean"]
bins = sorted(set(curves[2019].index) & set(curves[2025].index))
out["temp_curve"] = {
    "label_F": [f"{round(c * 9 / 5 + 32)}°F" for c in bins],
    "y2019_GW": [round(curves[2019][c] / 1000, 1) for c in bins],
    "y2025_GW": [round(curves[2025][c] / 1000, 1) for c in bins],
}
# Peak week actual demand (decorative line on the title slide)
p = pd.read_parquet(ROOT / "reports/final/preds/gru.parquet")
loc = p["ts_utc"].dt.tz_convert("America/Chicago")
w = p[(loc >= "2026-07-20") & (loc < "2026-07-26")]
out["peak_week_actual_GW"] = [round(v / 1000, 2) for v in w["actual"]]
# Worst GRU day (26 Jan 2026), daily means
e = pd.read_parquet(ROOT / "reports/final/preds/ercot_DF.parquet")
day = (loc.dt.date == pd.Timestamp("2026-01-26").date())
out["jan26"] = {"actual": round(p.loc[day, "actual"].mean()), "gru": round(p.loc[day, "pred"].mean()),
                "ercot": round(e.loc[day, "pred"].mean())}
(ROOT / "tools/slides/deck_data.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("mae", "jan26", "wa_lstm_day1")}))
print(out["temp_curve"]["label_F"][0], out["temp_curve"]["label_F"][-1], len(out["peak_week_actual_GW"]))
