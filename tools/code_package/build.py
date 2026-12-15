"""Assemble the code-and-data submission: submission/Tiwari_ERCOT_Code/ and submission/Tiwari_ERCOT_Code.zip.

Run from anywhere: python tools/code_package/build.py
Copies the executed notebook, requirements, raw data, merged data set, saved outputs, figures, and the SARIMAX
diagnostics script. Never copies .env or anything else secret.
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "submission" / "Tiwari_ERCOT_Code"
ZIP = ROOT / "submission" / "Tiwari_ERCOT_Code"  # make_archive appends .zip

COPIES = [
    (ROOT / "notebooks" / "Tiwari_ERCOT_RNN_Final.ipynb", PKG / "Tiwari_ERCOT_RNN_Final.ipynb"),
    (ROOT / "requirements.txt", PKG / "requirements.txt"),
    (ROOT / "tools" / "code_package" / "README.md", PKG / "README.md"),
    (ROOT / "data" / "raw", PKG / "data" / "raw"),
    (ROOT / "submission" / "ercot_dataset" / "ercot_hourly_dataset.csv", PKG / "data" / "ercot_hourly_dataset.csv"),
    (ROOT / "submission" / "ercot_dataset" / "README.md", PKG / "data" / "DATA_DICTIONARY.md"),
    (ROOT / "reports" / "final", PKG / "reports" / "final"),
    (ROOT / "reports" / "figures", PKG / "reports" / "figures"),
    (ROOT / "analysis" / "harness.py", PKG / "analysis" / "harness.py"),
    (ROOT / "analysis" / "15_sarimax_diagnostics.py", PKG / "analysis" / "15_sarimax_diagnostics.py"),
]
SKIP = shutil.ignore_patterns(".DS_Store", "__pycache__", "*.pyc", ".env", "*.log")


def main() -> None:
    if PKG.exists():
        shutil.rmtree(PKG)  # rebuild from scratch so removed files do not linger
    for src, dst in COPIES:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=SKIP)
        else:
            shutil.copy2(src, dst)
    assert not list(PKG.rglob(".env")), ".env must never be packaged"
    archive = shutil.make_archive(str(ZIP), "zip", root_dir=PKG.parent, base_dir=PKG.name)
    n = sum(1 for p in PKG.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in PKG.rglob("*") if p.is_file()) / 1e6
    print(f"{PKG.relative_to(ROOT)}: {n} files, {size:.1f} MB -> {Path(archive).name} ({Path(archive).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
