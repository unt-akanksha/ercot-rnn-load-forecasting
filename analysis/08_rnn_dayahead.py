"""Day-ahead LSTM/GRU with a realistic forecast origin and real weather FORECASTS at test time.

Setup
- Origin: 15:00 UTC (10:00 CDT / 09:00 CST) on day D-1; inputs = 168 h ending at the origin.
- Decoder: 38 future steps; scored steps 14..37 = 05:00 UTC D .. 04:00 UTC D+1 (≈ local day D),
  i.e. lead times 15-38 h. ERCOT DF is "yesterday's forecast for today" (EIA-930 instructions);
  its exact issue time is not published, so this origin is a conservative choice.
- Training and validation (early stopping) use actual ERA5 weather. Test is scored three ways with the same model:
  actual ERA5 (upper bound), GFS forecasts (Open-Meteo Previous Runs), and GFS forecasts bias-corrected with
  the mean (forecast - ERA5) error measured on the validation year only.
  Forecast lead rule (no look-ahead): step k <= 23 uses *_previous_day1, steps 24..37 use *_previous_day2.
- Per-window scaling by input-window mean demand; split identical to analysis/05 and 06.

Usage: python analysis/08_rnn_dayahead.py --cell lstm --weather --seed 42
Writes reports/rnn_da/<run>.json, <run>_preds.parquet, appends reports/rnn_da/runs.jsonl.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
base = importlib.import_module("06_rnn_feasibility")  # reuse load_frame, Seq2Seq, metrics

ROOT = Path(__file__).resolve().parents[1]
L_IN, H_OUT, ORIGIN_HOUR_UTC = 168, 38, 15
SCORE = slice(14, 38)
DAY1_MAX_STEP = 23
WX = ["temp", "dew", "rh"]
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "holiday"]


def add_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for p in sorted((ROOT / "data" / "raw" / "weather_forecast").glob("openmeteo_gfs_prevruns_*.json")):
        h = json.loads(p.read_text())["hourly"]
        w = pd.DataFrame(h)
        w["ts"] = pd.to_datetime(w["time"], utc=True)
        frames.append(w.set_index("ts").drop(columns="time"))
    fc = pd.concat(frames).groupby(level=0).mean().reindex(df.index)
    for short, var in zip(WX, ("temperature_2m", "dew_point_2m", "relative_humidity_2m")):
        for d in (1, 2):
            df[f"{short}_fc{d}"] = fc[f"{var}_previous_day{d}"]
    return df


def feature_tensor(df: pd.DataFrame, wcols: list[str], stats: dict, bias: dict | None = None) -> torch.Tensor:
    """Standardized [weather (from wcols, mapped onto WX slots), calendar]; bias (raw units) subtracted if given."""
    parts = []
    for slot, col in zip(WX, wcols):
        v = df[col] - (bias.get(col, 0.0) if bias else 0.0)
        parts.append(((v - stats[slot][0]) / stats[slot][1]).to_numpy())
    parts += [df[c].to_numpy() for c in CAL]
    return torch.tensor(np.column_stack(parts), dtype=torch.float32)


def origins(df: pd.DataFrame, need: np.ndarray, lo, hi, daily: bool) -> torch.Tensor:
    """Origins whose scored target hours fall in [lo, hi) with complete inputs (need) and observed demand."""
    idx = np.arange(L_IN, len(df) - H_OUT + 1)
    ts = df.index[idx]
    keep = (ts + pd.Timedelta(hours=SCORE.start) >= lo) & (ts + pd.Timedelta(hours=H_OUT - 1) < hi)
    if daily:
        keep &= ts.hour == ORIGIN_HOUR_UTC
    ok_y = df["D"].notna().to_numpy()
    good = [i for i in idx[keep] if need[i - L_IN:i + H_OUT].all() and ok_y[i:i + H_OUT].all()]
    return torch.tensor(good, dtype=torch.long)


def batch(y, F_past, F_fut1, F_fut2, o):
    past = o[:, None] + torch.arange(-L_IN, 0)
    fut = o[:, None] + torch.arange(0, H_OUT)
    y_past = y[past]
    scale = y_past.mean(dim=1, keepdim=True)
    enc = torch.cat([(y_past / scale).unsqueeze(-1), F_past[past]], dim=-1)
    use1 = (torch.arange(H_OUT) <= DAY1_MAX_STEP)[None, :, None]
    dec = torch.where(use1, F_fut1[fut], F_fut2[fut])
    return enc, dec, y[fut] / scale, scale


def predict(model, y, F_past, F1, F2, o, device, bs=1024) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(o), bs):
            enc, dec, _, scale = batch(y, F_past, F1, F2, o[b:b + bs])
            out.append((model(enc.to(device), dec.to(device)).cpu() * scale).numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["lstm", "gru"], default="lstm")
    ap.add_argument("--weather", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    args = ap.parse_args()
    base.seed_all(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    run = f"{args.cell}_{'wx' if args.weather else 'nowx'}_s{args.seed}"

    df = add_forecasts(base.load_frame())
    last = df["D"].last_valid_index()
    test_start = last - pd.Timedelta(days=365) + pd.Timedelta(hours=1)
    val_start = test_start - pd.Timedelta(days=365)
    tr_mask = df.index < val_start
    stats = {c: (float(df.loc[tr_mask, c].mean()), float(df.loc[tr_mask, c].std())) for c in WX}

    # Validation-year forecast bias (raw units), used only for the bias-corrected test variant
    va_mask = (df.index >= val_start) & (df.index < test_start)
    bias = {f"{c}_fc{d}": float((df.loc[va_mask, f"{c}_fc{d}"] - df.loc[va_mask, c]).mean()) for c in WX for d in (1, 2)}

    y = torch.tensor(df["D_filled"].to_numpy(), dtype=torch.float32)
    if args.weather:
        F_act = feature_tensor(df, WX, stats)
        F_fc1 = feature_tensor(df, [f"{c}_fc1" for c in WX], stats)
        F_fc2 = feature_tensor(df, [f"{c}_fc2" for c in WX], stats)
        F_fc1b = feature_tensor(df, [f"{c}_fc1" for c in WX], stats, bias)
        F_fc2b = feature_tensor(df, [f"{c}_fc2" for c in WX], stats, bias)
    else:  # calendar only: weather slots dropped
        F_act = torch.tensor(df[CAL].to_numpy(), dtype=torch.float32)
    # Identical origins for every run: require actual weather and both forecasts to exist
    need_tr = ~df[WX].isna().any(axis=1).to_numpy()
    need_te = ~df[WX + [f"{c}_fc{d}" for c in WX for d in (1, 2)]].isna().any(axis=1).to_numpy()
    tr = origins(df, need_tr, df.index[0], val_start, daily=False)
    va = origins(df, need_tr, val_start, test_start, daily=True)
    te = origins(df, need_te, test_start, last + pd.Timedelta(hours=1), daily=True)
    print(f"[{run}] device={device} train origins={len(tr):,} val days={len(va)} test days={len(te)}", flush=True)

    n_f = F_act.shape[1]
    model = base.Seq2Seq(args.cell, 1 + n_f, n_f, args.hidden, args.layers, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.L1Loss()
    fut_va = (va[:, None] + torch.arange(H_OUT)).numpy()[:, SCORE]
    y_va = df["D"].to_numpy()[fut_va]
    best, best_state, bad, hist, t0 = np.inf, None, 0, [], time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = tr[torch.randperm(len(tr))]
        tot = 0.0
        for b in range(0, len(perm), args.batch):
            enc, dec, tgt, _ = batch(y, F_act, F_act, F_act, perm[b:b + args.batch])
            opt.zero_grad()
            loss = loss_fn(model(enc.to(device), dec.to(device)), tgt.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(enc)
        val_mae = float(np.abs(y_va - predict(model, y, F_act, F_act, F_act, va, device)[:, SCORE]).mean())
        sched.step(val_mae)
        hist.append({"epoch": ep, "train_l1_scaled": round(tot / len(perm), 5), "val_MAE": round(val_mae, 1)})
        print(f"  ep {ep:2d} train L1 {tot / len(perm):.5f} | val MAE {val_mae:8.1f} | {time.time() - t0:5.0f}s", flush=True)
        if val_mae < best - 1:
            best, bad = val_mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)

    # Test scoring on identical hours
    fut = (te[:, None] + torch.arange(H_OUT)).numpy()[:, SCORE]
    lead = np.arange(SCORE.start, SCORE.stop) + 1  # hours after origin
    actual = df["D"].to_numpy()[fut]
    D = df["D_filled"].to_numpy()
    naive_recent = D[fut - 24 * np.ceil(lead / 24).astype(int)]  # latest same hour known at origin
    naive168 = D[fut - 168]
    dfc = df["DF"].to_numpy()[fut]
    temp = df["temp"].to_numpy()[fut]
    has_df = ~np.isnan(dfc)
    hot, cold = temp >= np.quantile(temp, 0.95), temp <= np.quantile(temp, 0.05)

    preds = {"actual_wx" if args.weather else "no_wx": predict(model, y, F_act, F_act, F_act, te, device)[:, SCORE]}
    if args.weather:
        preds["forecast_wx"] = predict(model, y, F_act, F_fc1, F_fc2, te, device)[:, SCORE]
        preds["forecast_wx_biascorr"] = predict(model, y, F_act, F_fc1b, F_fc2b, te, device)[:, SCORE]

    res = {"run": run, "config": vars(args), "device": str(device), "git_commit": "none (no repo yet)",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "origin_hour_utc": ORIGIN_HOUR_UTC, "scored_lead_hours": [int(lead[0]), int(lead[-1])],
           "val_forecast_bias_raw": {k: round(v, 3) for k, v in bias.items()},
           "n_train_origins": len(tr), "n_val_days": len(va), "n_test_days": len(te),
           "test_first_target_utc": str(df.index[fut.min()]), "test_last_target_utc": str(df.index[fut.max()]),
           "best_val_MAE": round(best, 1), "epochs_run": len(hist), "train_seconds": round(time.time() - t0),
           "history": hist, "test": {}}
    for name, m in [("all", np.ones_like(hot)), ("hottest_5pct", hot), ("coldest_5pct", cold)]:
        mm = m & has_df
        row = {k: base.metrics(actual[mm], p[mm]) for k, p in preds.items()}
        row.update({"naive_recent": base.metrics(actual[mm], naive_recent[mm]),
                    "naive_168h": base.metrics(actual[mm], naive168[mm]),
                    "ercot_DF": base.metrics(actual[mm], dfc[mm])})
        res["test"][name] = row
    res["test"]["MAE_by_lead"] = {k: [round(float(v), 1) for v in np.abs(actual - p).mean(axis=0)] for k, p in preds.items()}

    out = ROOT / "reports" / "rnn_da"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run}.json").write_text(json.dumps(res, indent=2))
    cols = {"ts": df.index[fut.ravel()], "actual": actual.ravel(), "naive_recent": naive_recent.ravel(),
            "ercot_DF": dfc.ravel(), "temp": temp.ravel(), "lead_h": np.tile(lead, len(te))}
    cols.update({f"pred_{k}": p.ravel() for k, p in preds.items()})
    pd.DataFrame(cols).to_parquet(out / f"{run}_preds.parquet")
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps({k: v for k, v in res.items() if k != "history"}) + "\n")
    t = res["test"]["all"]
    print(f"[{run}] TEST n={t['ercot_DF']['n']} h | " + " | ".join(f"{k} MAE {v['MAE']}" for k, v in t.items()), flush=True)


if __name__ == "__main__":
    main()
