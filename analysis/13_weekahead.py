"""Week-ahead (168 h) light comparison: LSTM vs LightGBM vs naive, without weather inputs.

Origin as in the harness (10:00 CDT on D-1); scored steps 14..181 = local days D..D+6 (lead 15-182 h).
No weather forecasts beyond 2 days were pulled, so all models use demand history and calendar only.
Each model reuses its day-ahead tuned configuration (no extra tuning); LSTM uses seed 42 only.

Usage: python analysis/13_weekahead.py --part naive|lgbm|lstm
Run LightGBM and the LSTM in separate processes: loading PyTorch and LightGBM together on macOS
loads two OpenMP runtimes and segfaults.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

H_OUT = 182
STEPS = slice(14, 182)
OUT = H.ROOT / "reports" / "final"
RUNS = OUT / "weekahead_runs.json"


def log_run(**kw) -> None:
    runs = json.loads(RUNS.read_text()) if RUNS.exists() else {}
    runs.update(kw)
    RUNS.write_text(json.dumps(runs, indent=2))


def lgbm_rows(df: pd.DataFrame, orig: np.ndarray, steps: np.ndarray):
    D = df["D_filled"].to_numpy()
    o, k = np.repeat(orig, len(steps)), np.tile(steps, len(orig))
    t, lead = o + k, k + 1
    cs = np.concatenate([[0.0], np.cumsum(D)])
    scale = (cs[o] - cs[o - 168]) / 168
    wk = 168 * np.ceil(lead / 168).astype(int)  # latest same hour-of-week known at the origin
    X = pd.DataFrame({
        "lead": lead, "last_obs": D[o - 1] / scale,
        "same_hour_latest_day": D[t - 24 * np.ceil(lead / 24).astype(int)] / scale,
        "same_hour_latest_week": D[t - wk] / scale, "same_hour_prev_week": D[t - wk - 168] / scale,
        "mean_last24": (cs[o] - cs[o - 24]) / 24 / scale,
        "hour": df["hour"].to_numpy()[t], "dow": df["dow"].to_numpy()[t], "month": df["month"].to_numpy()[t],
        "doy_sin": df["doy_sin"].to_numpy()[t], "doy_cos": df["doy_cos"].to_numpy()[t], "holiday": df["holiday"].to_numpy()[t],
    })
    return X, df["D"].to_numpy()[t] / scale, scale


def lstm_batch(y, F, o):
    import torch
    past = o[:, None] + torch.arange(-H.L_IN, 0)
    fut = o[:, None] + torch.arange(0, H_OUT)
    y_past = y[past]
    scale = y_past.mean(dim=1, keepdim=True)
    enc = torch.cat([(y_past / scale).unsqueeze(-1), F[past]], dim=-1)
    return enc, F[fut], y[fut] / scale, scale


def lstm_predict(model, y, F, o, device, bs=512):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(o), bs):
            enc, dec, _, scale = lstm_batch(y, F, o[b:b + bs])
            out.append((model(enc.to(device), dec.to(device)).cpu() * scale).numpy())
    return np.concatenate(out)[:, STEPS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["naive", "lgbm", "lstm"], required=True)
    part = ap.parse_args().part
    df = H.load_frame()
    val_start, test_start, last = H.split_bounds(df)
    kw = dict(need_cols=[], h_out=H_OUT, score_start=STEPS.start)
    te = H.origins(df, test_start, last + pd.Timedelta(hours=1), daily=True, **kw)
    va = H.origins(df, val_start, test_start, daily=True, **kw)
    tr_all = H.origins(df, df.index[0], val_start, daily=False, **kw)
    print(f"week-ahead: train origins {len(tr_all):,}, val days {len(va)}, test days {len(te)}", flush=True)
    fut = te[:, None] + np.arange(STEPS.start, STEPS.stop)[None, :]
    lead = np.arange(STEPS.start, STEPS.stop) + 1
    D = df["D_filled"].to_numpy()

    t0 = time.time()
    if part == "naive":
        H.save_preds("wa_naive_recent", df, te, D[fut - 24 * np.ceil(lead / 24).astype(int)], STEPS)
        H.save_preds("wa_naive_weekly", df, te, D[fut - 168 * np.ceil(lead / 168).astype(int)], STEPS)
        log_run(n_test_origins=len(te), scored_steps=[STEPS.start, STEPS.stop])
        print("saved wa_naive_recent, wa_naive_weekly", flush=True)
    elif part == "lgbm":
        run_lgbm(df, tr_all, va, te)
    else:
        run_lstm(df, tr_all, va, te, D, t0)


def run_lgbm(df, tr_all, va, te) -> None:
    import lightgbm as lgb
    # LightGBM with the day-ahead tuned parameters
    best = json.loads((OUT / "lgbm_tuning.json").read_text())["best"]
    params = {"objective": "regression_l1", "n_estimators": 5000, "random_state": 42, "verbose": -1, "deterministic": True,
              "subsample_freq": 1, **{k: best[k] for k in ("learning_rate", "num_leaves", "min_child_samples", "subsample", "colsample_bytree")}}
    tr = tr_all[df.index[tr_all].hour % 12 == 3]  # every 12th hour: rows grow with 182 steps
    Xtr, ytr, _ = lgbm_rows(df, tr, np.arange(H_OUT))
    Xva, yva, _ = lgbm_rows(df, va, np.arange(STEPS.start, STEPS.stop))
    t0 = time.time()
    m = lgb.LGBMRegressor(**params).fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), eval_metric="l1",
                                        callbacks=[lgb.early_stopping(200, verbose=False)])
    Xte, _, ste = lgbm_rows(df, te, np.arange(STEPS.start, STEPS.stop))
    H.save_preds("wa_lgbm", df, te, (m.predict(Xte) * ste).reshape(len(te), -1), STEPS)
    log_run(lgbm_params=params, lgbm_best_iter=int(m.best_iteration_))
    print(f"LightGBM: {len(Xtr):,} rows, best iter {m.best_iteration_}, {time.time() - t0:.0f}s, saved wa_lgbm", flush=True)


def run_lstm(df, tr_all, va, te, D, t0) -> None:
    import torch
    from torch import nn
    rnn = importlib.import_module("12_rnn_final")
    CAL = rnn.CAL
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # LSTM with the day-ahead tuned configuration, calendar inputs only
    cfg = json.loads((OUT / "rnn_tuning_lstm.json").read_text())["best_config"]
    y = torch.tensor(D, dtype=torch.float32)
    F = torch.tensor(df[CAL].to_numpy(), dtype=torch.float32)
    rnn.seed_all(42)
    model = rnn.Seq2Seq("lstm", 1 + F.shape[1], F.shape[1], cfg["hidden"], cfg["layers"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    y_va = df["D"].to_numpy()[va[:, None] + np.arange(STEPS.start, STEPS.stop)[None, :]]
    tr_t, va_t = torch.tensor(tr_all), torch.tensor(va)
    best_v, state, bad, hist = np.inf, None, 0, []
    for ep in range(1, 26):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        for b in range(0, len(perm), cfg["batch"]):
            enc, dec, tgt, _ = lstm_batch(y, F, perm[b:b + cfg["batch"]])
            opt.zero_grad()
            loss = nn.functional.l1_loss(model(enc.to(device), dec.to(device)), tgt.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = float(np.abs(y_va - lstm_predict(model, y, F, va_t, device)).mean())
        sched.step(v)
        hist.append(round(v, 1))
        print(f"  LSTM ep {ep:2d} val MAE {v:8.1f} | {time.time() - t0:5.0f}s", flush=True)
        if v < best_v - 1:
            best_v, bad, state = v, 0, {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(state)
    H.save_preds("wa_lstm", df, te, lstm_predict(model, y, F, torch.tensor(te), device), STEPS)
    log_run(lstm_config=cfg, lstm_val_history=hist)
    print("saved wa_lstm", flush=True)


if __name__ == "__main__":
    main()
