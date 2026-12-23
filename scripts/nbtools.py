"""Tiny helper to write Jupyter notebooks from Python lists of cells.

Keeping notebook sources in ``scripts/notebook_*.py`` makes them easy to review
in a diff; ``python scripts/notebook_01.py`` writes and executes the notebook.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]


def build(name: str, cells: list[tuple[str, str]], execute: bool = True, timeout: int = 3600) -> Path:
    """Write ``notebooks/<name>.ipynb`` from ``(kind, source)`` cells and execute it."""
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, src in cells:
        src = src.strip("\n")
        nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == "md"
                        else nbformat.v4.new_code_cell(src))
    path = ROOT / "notebooks" / f"{name}.ipynb"
    if execute:
        ep = ExecutePreprocessor(timeout=timeout, kernel_name="python3")
        ep.preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
    nbformat.write(nb, path)
    print(f"wrote {path}", file=sys.stderr)
    return path


SETUP = '''
import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import pandas as pd
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 160)
%matplotlib inline
'''
