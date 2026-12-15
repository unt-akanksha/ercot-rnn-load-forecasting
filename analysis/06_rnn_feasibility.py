"""RNN feasibility check: LSTM / GRU encoder-decoder for day-ahead (24 h) ERCOT demand.

Setup
- Forecast origin: every day at 05:00 UTC (about local midnight). Input = last 168 h, output = next 24 h.
- Encoder: LSTM or GRU over 168 past steps [demand/scale, weather, calendar].
- Decoder: same cell type over 24 future steps [known future inputs], initialized with the encoder state.
- Per-window scaling: demand inputs and target divided by the mean demand of the 168 h input window
  (fixes the level-drift problem found in the weather check).
- Future weather = actual ERA5 (perfect-forecast proxy, upper bound) when --weather is on.
- Split (identical to analysis/05): train < val_start, val = 365 d (early stopping), test = last 365 d.
  Training uses every hourly origin; val/test use daily 05:00 UTC origins.
- Compared on identical target hours with seasonal naive 24 h / 168 h and ERCOT DF.

Usage: python analysis/06_rnn_feasibility.py --cell lstm --weather
Writes reports/rnn/<run>.json, reports/rnn/<run>_preds.parquet, appends reports/rnn/runs.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/Chicago"
SEED = 42
L_IN, H_OUT, ORIGIN_HOUR_UTC = 168, 24, 5


def seed_all(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_frame() -> pd.DataFrame:
    """Hourly UTC frame: D, DF, 4-city mean weather, calendar features."""
    path = sorted((ROOT / "data" / "raw").glob("eia930_erco_D_DF_hourly_*.csv"))[-1]
    raw = pd.read_csv(path)
    raw["ts"] = pd.to_datetime(raw["period"], format="%Y-%m-%dT%H", utc=True)
    df = raw.pivot(index="ts", columns="type", values="value").astype(float)
    full = pd.date_range(df.index.min(), df["D"].last_valid_index(), freq="h", tz="UTC", name="ts")
    df = df.reindex(full)
    df["D_filled"] = df["D"].interpolate(limit=2)  # the single DST hour, inputs only

    frames = []
    for p in sorted((ROOT / "data" / "raw" / "weather").glob("openmeteo_era5_*.json")):
        h = json.loads(p.read_text())["hourly"]
        w = pd.DataFrame(h)
        w["ts"] = pd.to_datetime(w["time"], utc=True)
        frames.append(w.set_index("ts").drop(columns="time"))
    w = pd.concat(frames).groupby(level=0).mean().reindex(df.index)
    df[["temp", "dew", "rh"]] = w[["temperature_2m", "dew_point_2m", "relative_humidity_2m"]].to_numpy()

    local = df.index.tz_convert(TZ)
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = USFederalHolidayCalendar().holidays(start="2018-12-01", end="2027-01-31")
    df["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * local.day_of_week / 7)
    df["dow_cos"] = np.cos(2 * np.pi * local.day_of_week / 7)
    df["doy_sin"] = np.sin(2 * np.pi * local.day_of_year / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * local.day_of_year / 365.25)
    df["holiday"] = local.normalize().tz_localize(None).isin(hol).astype(float)
    return df


class Seq2Seq(nn.Module):
    def __init__(self, cell: str, n_enc: int, n_dec: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.enc = rnn(n_enc, hidden, layers, batch_first=True, dropout=dropout)
        self.dec = rnn(n_dec, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x_enc: torch.Tensor, x_dec: torch.Tensor) -> torch.Tensor:
        _, state = self.enc(x_enc)
        out, _ = self.dec(x_dec, state)
        return self.head(out).squeeze(-1)  # (batch, 24) in scaled units


def build_tensors(df: pd.DataFrame, weather: bool, train_end: pd.Timestamp):
    wcols = ["temp", "dew", "rh"] if weather else []
    cal = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "holiday"]
    feats = df[wcols + cal].copy()
    stats = {}
    for c in wcols:  # standardize weather with training-window statistics only
        mu, sd = feats.loc[feats.index < train_end, c].mean(), feats.loc[feats.index < train_end, c].std()
        feats[c] = (feats[c] - mu) / sd
        stats[c] = (round(float(mu), 3), round(float(sd), 3))
    y = torch.tensor(df["D_filled"].to_numpy(), dtype=torch.float32)
    F = torch.tensor(feats.to_numpy(), dtype=torch.float32)
    return y, F, stats


def windows(y: torch.Tensor, F: torch.Tensor, origins: torch.Tensor):
    """origins = index of the first forecast hour. Returns enc (B,168,1+f), dec (B,24,f), target/scale, scale."""
    past = origins[:, None] + torch.arange(-L_IN, 0)
    fut = origins[:, None] + torch.arange(0, H_OUT)
    y_past = y[past]
    scale = y_past.mean(dim=1, keepdim=True)
    enc = torch.cat([(y_past / scale).unsqueeze(-1), F[past]], dim=-1)
    return enc, F[fut], y[fut] / scale, scale


def valid_origins(df: pd.DataFrame, F: torch.Tensor, lo: pd.Timestamp, hi: pd.Timestamp, daily: bool) -> torch.Tensor:
    """Origins whose 24 target hours fall in [lo, hi), with complete inputs and observed targets."""
    idx = np.arange(L_IN, len(df) - H_OUT + 1)
    ts = df.index[idx]
    keep = (ts >= lo) & (ts + pd.Timedelta(hours=H_OUT - 1) < hi)
    if daily:
        keep &= ts.hour == ORIGIN_HOUR_UTC
    idx = idx[keep]
    ok_feat = ~torch.isnan(F).any(dim=1).numpy()
    ok_y = df["D"].notna().to_numpy()
    good = [i for i in idx if ok_feat[i - L_IN:i + H_OUT].all() and ok_y[i:i + H_OUT].all()]
    return torch.tensor(good, dtype=torch.long)


def predict(model, y, F, origins, device, bs=1024) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(origins), bs):
            enc, dec, _, scale = windows(y, F, origins[b:b + bs])
            out.append((model(enc.to(device), dec.to(device)).cpu() * scale).numpy())
    return np.concatenate(out)


def metrics(a: np.ndarray, p: np.ndarray) -> dict:
    e = a - p
    return {"n": int(e.size), "MAE": round(float(np.abs(e).mean()), 1), "RMSE": round(float(np.sqrt((e ** 2).mean())), 1),
            "MAPE_pct": round(float((np.abs(e) / a).mean() * 100), 2), "bias": round(float(e.mean()), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["lstm", "gru"], default="lstm")
    ap.add_argument("--weather", action="store_true")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    args = ap.parse_args()
    seed_all()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    run = f"{args.cell}_{'wx' if args.weather else 'nowx'}"

    df = load_frame()
    last = df["D"].last_valid_index()
    test_start = last - pd.Timedelta(days=365) + pd.Timedelta(hours=1)
    val_start = test_start - pd.Timedelta(days=365)
    y, F, wstats = build_tensors(df, args.weather, val_start)
    # Origins: weather availability is checked for all runs so every run is scored on identical hours
    F_check = torch.tensor(df[["temp", "dew", "rh"]].to_numpy(), dtype=torch.float32)
    F_mask = torch.cat([F, F_check], dim=1)
    tr = valid_origins(df, F_mask, df.index[0], val_start, daily=False)
    va = valid_origins(df, F_mask, val_start, test_start, daily=True)
    te = valid_origins(df, F_mask, test_start, last + pd.Timedelta(hours=1), daily=True)
    print(f"[{run}] device={device} train origins={len(tr):,} val days={len(va)} test days={len(te)}")

    model = Seq2Seq(args.cell, 1 + F.shape[1], F.shape[1], args.hidden, args.layers, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.L1Loss()
    y_va = torch.stack([y[i:i + H_OUT] for i in va]).numpy()
    best, best_state, bad, hist = np.inf, None, 0, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = tr[torch.randperm(len(tr))]
        tot = 0.0
        for b in range(0, len(perm), args.batch):
            enc, dec, tgt, _ = windows(y, F, perm[b:b + args.batch])
            opt.zero_grad()
            loss = loss_fn(model(enc.to(device), dec.to(device)), tgt.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(enc)
        val_mae = float(np.abs(y_va - predict(model, y, F, va, device)).mean())
        sched.step(val_mae)
        hist.append({"epoch": ep, "train_l1_scaled": round(tot / len(perm), 5), "val_MAE": round(val_mae, 1)})
        print(f"  ep {ep:2d} train L1 {tot / len(perm):.5f} | val MAE {val_mae:8.1f} | {time.time() - t0:5.0f}s")
        if val_mae < best - 1:
            best, bad = val_mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)

    # Test: identical target hours for every method
    pred = predict(model, y, F, te, device)
    fut = (te[:, None] + torch.arange(H_OUT)).numpy()
    ts = df.index[fut.ravel()]
    actual = df["D"].to_numpy()[fut]
    D = df["D_filled"].to_numpy()
    naive24, naive168 = D[fut - 24], D[fut - 168]
    dfc = df["DF"].to_numpy()[fut]
    temp = df["temp"].to_numpy()[fut]
    hot, cold = temp >= np.quantile(temp, 0.95), temp <= np.quantile(temp, 0.05)
    has_df = ~np.isnan(dfc)

    res = {"run": run, "config": vars(args), "seed": SEED, "device": str(device), "git_commit": "none (no repo yet)",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "origin_hour_utc": ORIGIN_HOUR_UTC, "input_hours": L_IN, "horizon_hours": H_OUT,
           "weather_standardization": wstats, "n_train_origins": len(tr), "n_val_days": len(va), "n_test_days": len(te),
           "test_first_target_utc": str(ts.min()), "test_last_target_utc": str(ts.max()),
           "best_val_MAE": round(best, 1), "epochs_run": len(hist), "train_seconds": round(time.time() - t0),
           "history": hist, "test": {}}
    for name, m in [("all", np.ones_like(hot)), ("hottest_5pct", hot), ("coldest_5pct", cold)]:
        mm = m & has_df  # restrict to hours where ERCOT DF exists so all four are on identical hours
        res["test"][name] = {"rnn": metrics(actual[mm], pred[mm]), "naive_24h": metrics(actual[mm], naive24[mm]),
                             "naive_168h": metrics(actual[mm], naive168[mm]), "ercot_DF": metrics(actual[mm], dfc[mm])}
    res["test"]["rnn_MAE_by_horizon"] = [round(float(v), 1) for v in np.abs(actual - pred).mean(axis=0)]

    out = ROOT / "reports" / "rnn"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run}.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame({"ts": ts, "actual": actual.ravel(), "pred": pred.ravel(), "naive24": naive24.ravel(),
                  "ercot_DF": dfc.ravel(), "temp": temp.ravel()}).to_parquet(out / f"{run}_preds.parquet")
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps({k: v for k, v in res.items() if k != "history"}) + "\n")
    t = res["test"]["all"]
    print(f"[{run}] TEST (n={t['rnn']['n']} h): RNN MAE {t['rnn']['MAE']} MAPE {t['rnn']['MAPE_pct']}% | "
          f"naive24 {t['naive_24h']['MAE']} | naive168 {t['naive_168h']['MAE']} | ERCOT DF {t['ercot_DF']['MAE']} MAPE {t['ercot_DF']['MAPE_pct']}%")


if __name__ == "__main__":
    main()
