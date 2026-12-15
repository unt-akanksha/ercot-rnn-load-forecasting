"""Final day-ahead RNNs in the shared harness: LSTM, GRU, and LSTM encoder-decoder with attention.

Same budget as LightGBM: 8 random configurations per architecture (seed 42), chosen by validation MAE
(validation uses actual weather, like LightGBM). The best configuration is retrained with seeds 43 and 44;
the best tuning run serves as seed 42. Test predictions use bias-corrected GFS forecasts (main result) and
actual weather (upper bound). The 3-seed mean prediction is saved as the model's ensemble.

Architecture (all): encoder over the 168 h before the origin [demand / window mean, weather, calendar];
decoder over the 38 future steps [weather at forecast time, calendar], initialized with the encoder state.
"attn" adds Luong (general) attention from each decoder step over all encoder outputs.

Usage: python analysis/12_rnn_final.py --cell lstm|gru|attn [--trials 8 --epochs 25 --patience 5]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "holiday"]
OUT = H.ROOT / "reports" / "final"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Seq2Seq(nn.Module):
    def __init__(self, cell: str, n_enc: int, n_dec: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.attn = cell == "attn"
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        drop = dropout if layers > 1 else 0.0
        self.enc = rnn(n_enc, hidden, layers, batch_first=True, dropout=drop)
        self.dec = rnn(n_dec, hidden, layers, batch_first=True, dropout=drop)
        if self.attn:
            self.W = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Sequential(nn.Linear(hidden * (2 if self.attn else 1), hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x_enc: torch.Tensor, x_dec: torch.Tensor) -> torch.Tensor:
        enc_out, state = self.enc(x_enc)
        dec_out, _ = self.dec(x_dec, state)
        if self.attn:
            scores = torch.bmm(self.W(dec_out), enc_out.transpose(1, 2))  # (B, T_dec, T_enc)
            context = torch.bmm(torch.softmax(scores, dim=-1), enc_out)
            dec_out = torch.cat([dec_out, context], dim=-1)
        return self.head(dec_out).squeeze(-1)


class Data:
    """Tensors for windowed batches; weather standardized with training-window statistics."""

    def __init__(self, df, val_start, bias):
        tr = df.index < val_start
        self.stats = {c: (float(df.loc[tr, c].mean()), float(df.loc[tr, c].std())) for c in H.WX}
        self.y = torch.tensor(df["D_filled"].to_numpy(), dtype=torch.float32)
        cal = df[CAL].to_numpy()
        self.past = self._feat(H.future_weather(df, "actual"), cal, "d1")
        self.fut = {mode: (self._feat(H.future_weather(df, mode, bias), cal, "d1"),
                           self._feat(H.future_weather(df, mode, bias), cal, "d2"))
                    for mode in ("actual", "forecast_bc")}

    def _feat(self, wx, cal, lead):
        cols = [((wx[f"{c}_{lead}"] - self.stats[c][0]) / self.stats[c][1]).to_numpy() for c in H.WX]
        return torch.tensor(np.column_stack(cols + [cal]), dtype=torch.float32)

    def batch(self, o: torch.Tensor, mode: str = "actual"):
        past = o[:, None] + torch.arange(-H.L_IN, 0)
        fut = o[:, None] + torch.arange(0, H.H_OUT)
        y_past = self.y[past]
        scale = y_past.mean(dim=1, keepdim=True)
        enc = torch.cat([(y_past / scale).unsqueeze(-1), self.past[past]], dim=-1)
        f1, f2 = self.fut[mode]
        use1 = (torch.arange(H.H_OUT) <= H.DAY1_MAX_STEP)[None, :, None]
        dec = torch.where(use1, f1[fut], f2[fut])
        return enc, dec, self.y[fut] / scale, scale


def predict(model, data: Data, o: torch.Tensor, device, mode="actual", bs=1024) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(o), bs):
            enc, dec, _, scale = data.batch(o[b:b + bs], mode)
            out.append((model(enc.to(device), dec.to(device)).cpu() * scale).numpy())
    return np.concatenate(out)[:, H.SCORE]


def train(cfg: dict, seed: int, data: Data, tr, va, y_va, device, epochs: int, patience: int):
    seed_all(seed)
    n_f = data.past.shape[1]
    model = Seq2Seq(cfg["cell"], 1 + n_f, n_f, cfg["hidden"], cfg["layers"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.L1Loss()
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        perm = tr[torch.randperm(len(tr))]
        for b in range(0, len(perm), cfg["batch"]):
            enc, dec, tgt, _ = data.batch(perm[b:b + cfg["batch"]])
            opt.zero_grad()
            loss = loss_fn(model(enc.to(device), dec.to(device)), tgt.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val_mae = float(np.abs(y_va - predict(model, data, va, device)).mean())
        sched.step(val_mae)
        hist.append(round(val_mae, 1))
        if val_mae < best - 1:
            best, bad = val_mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, hist


def reseed42(args, data, tr, va, y_va, te, te_np, df, device, t0) -> None:
    """Retrain seed 42 with the saved best config (training is deterministic on MPS) and rebuild the ensembles."""
    import pandas as pd
    f = OUT / f"rnn_tuning_{args.cell}.json"
    tj = json.loads(f.read_text())
    cfg = tj["best_config"]
    model, v, _ = train(cfg, 42, data, tr, va, y_va, device, args.epochs, args.patience)
    best_trial = min(t["val_MAE"] for t in tj["trials"])
    print(f"[{args.cell}] seed 42 retrained: val MAE {v:.1f} (tuning best {best_trial}) | {time.time() - t0:.0f}s", flush=True)
    tj["seed_val_MAE"]["42"] = round(v, 1)
    tj["seed42_retrained"] = True
    for mode in ("forecast_bc", "actual"):
        tag = f"{args.cell}{'' if mode == 'forecast_bc' else '_actualwx'}"
        H.save_preds(f"{tag}_s42", df, te_np, predict(model, data, te, device, mode))
        ps = [pd.read_parquet(H.PRED_DIR / f"{tag}_s{s}.parquet")["pred"].to_numpy().reshape(len(te_np), -1) for s in (42, 43, 44)]
        H.save_preds(tag, df, te_np, np.mean(ps, axis=0))
    f.write_text(json.dumps(tj, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["lstm", "gru", "attn"], required=True)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--reseed42", action="store_true",
                    help="skip the search: retrain seed 42 from the saved best config and rebuild the ensemble")
    args = ap.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    df = H.load_frame()
    val_start, test_start, _ = H.split_bounds(df)
    data = Data(df, val_start, H.forecast_bias(df))
    tr = torch.tensor(H.origins(df, df.index[0], val_start, daily=False, need_cols=H.WX))
    va = torch.tensor(H.origins(df, val_start, test_start, daily=True, need_cols=H.WX))
    te_np = H.test_origins(df)
    te = torch.tensor(te_np)
    y_va = df["D"].to_numpy()[H.score_index(va.numpy())]
    print(f"[{args.cell}] device={device} train origins={len(tr):,} val days={len(va)} test days={len(te)}", flush=True)

    t0 = time.time()
    if args.reseed42:
        reseed42(args, data, tr, va, y_va, te, te_np, df, device, t0)
        return
    rng = np.random.default_rng(42)
    trials, best_model, best_raw = [], None, np.inf
    for i in range(args.trials):
        cfg = {"cell": args.cell, "hidden": int(rng.choice([64, 128, 256])), "layers": int(rng.choice([1, 2])),
               "dropout": float(rng.choice([0.0, 0.1, 0.2])), "lr": float(rng.choice([5e-4, 1e-3, 2e-3])),
               "batch": int(rng.choice([256, 512]))}
        model, val_mae, hist = train(cfg, 42, data, tr, va, y_va, device, args.epochs, args.patience)
        trials.append({"trial": i, **cfg, "val_MAE": round(val_mae, 1), "epochs": len(hist), "val_history": hist})
        print(f"  trial {i}: val MAE {val_mae:8.1f} epochs {len(hist):2d} | {cfg} | {time.time() - t0:5.0f}s", flush=True)
        if val_mae < best_raw:  # compare unrounded values
            best_raw, best_model = val_mae, model
    best = min(trials, key=lambda t: t["val_MAE"])
    cfg = {k: best[k] for k in ("cell", "hidden", "layers", "dropout", "lr", "batch")}
    print(f"[{args.cell}] best config: {cfg} (val MAE {best['val_MAE']})", flush=True)

    preds = {"forecast_bc": [], "actual": []}
    seed_val = {42: best["val_MAE"]}
    for seed in (42, 43, 44):
        model = best_model if seed == 42 else None
        if model is None:
            model, v, _ = train(cfg, seed, data, tr, va, y_va, device, args.epochs, args.patience)
            seed_val[seed] = round(v, 1)
            print(f"  seed {seed}: val MAE {v:8.1f} | {time.time() - t0:5.0f}s", flush=True)
        for mode in preds:
            p = predict(model, data, te, device, mode)
            preds[mode].append(p)
            H.save_preds(f"{args.cell}{'' if mode == 'forecast_bc' else '_actualwx'}_s{seed}", df, te_np, p)
    for mode, ps in preds.items():
        H.save_preds(f"{args.cell}{'' if mode == 'forecast_bc' else '_actualwx'}", df, te_np, np.mean(ps, axis=0))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"rnn_tuning_{args.cell}.json").write_text(json.dumps(
        {"trials": trials, "best_config": cfg, "seed_val_MAE": seed_val, "total_seconds": round(time.time() - t0),
         "device": str(device)}, indent=2))
    print(f"[{args.cell}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
