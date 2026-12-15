"""Data report for the raw ERCO pull: range, row counts, missing hours, duplicates, value stats.

Reads the newest raw CSV (read-only). Writes reports/data_report.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_raw() -> pd.DataFrame:
    path = sorted((ROOT / "data" / "raw").glob("eia930_erco_D_DF_hourly_*.csv"))[-1]
    print("File:", path.relative_to(ROOT))
    df = pd.read_csv(path)
    df["ts"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H", utc=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def summarize(g: pd.DataFrame) -> dict:
    first, last = g["ts"].min(), g["ts"].max()
    full = pd.date_range(first, last, freq="h", tz="UTC")
    present = pd.DatetimeIndex(g["ts"].unique())
    missing = full.difference(present)
    v = g["value"]
    # Contiguous gap runs
    gaps = []
    if len(missing):
        run_id = (missing.to_series().diff() != pd.Timedelta("1h")).cumsum()
        for _, run in missing.to_series().groupby(run_id):
            gaps.append({"start": run.iloc[0].isoformat(), "end": run.iloc[-1].isoformat(), "hours": len(run)})
    gaps.sort(key=lambda x: -x["hours"])
    return {
        "first_hour_utc": first.isoformat(),
        "last_hour_utc": last.isoformat(),
        "span_days": round((last - first) / pd.Timedelta("1D"), 1),
        "rows": len(g),
        "expected_hourly_rows": len(full),
        "duplicate_timestamps": int(g["ts"].duplicated().sum()),
        "missing_hours": len(missing),
        "missing_pct": round(100 * len(missing) / len(full), 3),
        "null_values": int(v.isna().sum()),
        "zero_values": int((v == 0).sum()),
        "negative_values": int((v < 0).sum()),
        "min": float(v.min()), "mean": round(float(v.mean()), 1), "max": float(v.max()),
        "min_at": g.loc[v.idxmin(), "ts"].isoformat(), "max_at": g.loc[v.idxmax(), "ts"].isoformat(),
        "gap_runs": len(gaps),
        "largest_gaps": gaps[:10],
    }


def main() -> None:
    df = load_raw()
    print("Units:", df["value-units"].unique().tolist(), "| respondents:", df["respondent"].unique().tolist())
    report = {t: summarize(g) for t, g in df.groupby("type")}
    for t, r in report.items():
        print(f"\n== type {t} ==")
        for k, val in r.items():
            if k != "largest_gaps":
                print(f"  {k}: {val}")
        for gap in r["largest_gaps"]:
            print(f"  gap: {gap['start']} -> {gap['end']} ({gap['hours']} h)")
    (ROOT / "reports" / "data_report.json").write_text(json.dumps(report, indent=2))
    print("\nSaved reports/data_report.json")


if __name__ == "__main__":
    main()
