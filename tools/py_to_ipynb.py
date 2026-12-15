"""Convert a percent-format Python file ("# %%" code cells, "# %% [markdown]" markdown cells) to .ipynb.

Usage: python tools/py_to_ipynb.py notebooks/ercot_rnn_forecast.py notebooks/Tiwari_ERCOT_RNN_Final.ipynb
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat


def convert(src: Path) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    kind, buf = None, []

    def flush():
        text = "\n".join(buf).strip("\n")
        if kind == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ("" if ln.strip() == "#" else ln) for ln in text.splitlines()]
            nb.cells.append(nbformat.v4.new_markdown_cell("\n".join(lines)))
        elif kind == "code" and text:
            nb.cells.append(nbformat.v4.new_code_cell(text))

    for line in src.read_text().splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        elif kind is not None:
            buf.append(line)
    if kind is not None:
        flush()
    return nb


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    nbformat.write(convert(src), dst)
    print(f"wrote {dst} ({len(convert(src).cells)} cells)")
