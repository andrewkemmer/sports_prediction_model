"""Generate the two Kaggle notebooks for the SI-model six-arm trial (NBA + NHL)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "/kaggle/working/sports_prediction_model"
BRANCH = "freebuff/c55eb1816ecaee47eddbf123"


def clone_cell() -> str:
    return f'''import os, subprocess

REPO = "{REPO}"
URL = "https://github.com/andrewkemmer/sports_prediction_model.git"
BRANCH = "{BRANCH}"
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "--quiet", "--depth", "1",
                    "--branch", BRANCH, "--single-branch", URL, REPO],
                   check=True)
print(subprocess.run(["git", "-C", REPO, "log", "-1", "--oneline"],
                     capture_output=True, text=True).stdout.strip())
'''


def install(packages: str) -> str:
    return f'''import importlib, subprocess, sys
need = [p for p in "{packages}".split() if importlib.util.find_spec(p) is None]
if need:
    print("installing:", need, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need],
                   check=True)
print("deps ok", flush=True)
'''


def run_cell(sport: str) -> str:
    return f'''import subprocess, sys, time
from pathlib import Path

REPO = "{REPO}"
OUT = Path("/kaggle/working/sport_si_abc/{sport}")
FRAME = Path("/kaggle/working/{sport}_si_frame.parquet")
OUT.mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, "sport_si_abc.py", "--sport", "{sport}",
       "--out", str(OUT), "--frame", str(FRAME), "--save-frame", "--refresh-si"]
print(" ".join(cmd), flush=True)
t0 = time.time()
rc = subprocess.call(cmd, cwd=REPO)
print(f"run rc={{rc}} in {{(time.time() - t0) / 60:.1f}} min", flush=True)
if rc:
    raise SystemExit(f"sport_si_abc failed with exit code {{rc}}")
print((OUT / "summary.json").read_text()[:30000])
'''


def notebook(sport: str, title: str, description: str, packages: str) -> dict:
    return {
        "cells": [
            {"cell_type": "markdown", "metadata": {},
             "source": [f"# {title}\n\n{description}\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": [clone_cell()]},
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": [install(packages)]},
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": [run_cell(sport)]},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SPECS = {
    "nba": (
        "NBA six-arm: incumbent vs Stats Insider model vs market offsets",
        "A incumbent production moneyline. B Stats Insider Pythag model "
        "odds (same /pre ingestion as the TAB market pull, closing vintage). "
        "C per-fold fitted blend of A and B. D A with the TAB market offset "
        "held at 1. E SI with the market offset held at 1. F A+SI with the "
        "market offset held at 1. Pooled AUC/logloss plus ROI at TAB "
        "decimals, pooled and per edge band. TAB is the only market series.",
        "pandas numpy scipy sklearn xgboost lightgbm pyarrow "
        "pdfplumber tqdm gitpython openpyxl requests",
    ),
    "nhl": (
        "NHL six-arm: incumbent vs Stats Insider model vs market offsets",
        "A incumbent production moneyline. B Stats Insider Pythag model "
        "odds (same /pre ingestion as the TAB market pull, closing vintage). "
        "C per-fold fitted blend of A and B. D A with the TAB market offset "
        "held at 1. E SI with the market offset held at 1. F A+SI with the "
        "market offset held at 1. Pooled AUC/logloss plus ROI at TAB "
        "decimals, pooled and per edge band. TAB is the only market series.",
        "pandas numpy scipy sklearn xgboost lightgbm pyarrow requests tqdm",
    ),
}

NOTEBOOKS = {"nba": "kaggle_nba_si_abc_v1.ipynb",
             "nhl": "kaggle_nhl_si_abc_v1.ipynb"}


def main() -> None:
    for sport, (title, desc, packages) in SPECS.items():
        path = ROOT / NOTEBOOKS[sport]
        path.write_text(json.dumps(notebook(sport, title, desc, packages),
                                   indent=1) + "\n")
        print("wrote", path)


if __name__ == "__main__":
    main()
