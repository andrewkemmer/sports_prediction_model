"""Generate (and optionally launch) the two Kaggle notebooks for the SI trial.

``python make_si_abc_notebooks.py``
    rewrite ``kaggle_nba_si_abc_v1.ipynb`` / ``kaggle_nhl_si_abc_v1.ipynb``.

``python make_si_abc_notebooks.py --push``
    submit NBA, wait for it to finish, then submit NHL -- one kernel at a
    time on the account, so the two sports never compete for a GPU/CPU
    session or a rate-limit slot. Needs the ``kaggle`` CLI plus
    ``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` (or ``~/.kaggle/kaggle.json``).

Both notebooks clone the repo from GitHub (``main``: the branch that
carries ``sport_si_abc.py`` / ``si_model_odds.py``) and run
``sport_si_abc.py`` there, so the frame is built inside Kaggle and no
dataset is pulled into the local session.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "/kaggle/working/sports_prediction_model"
URL = "https://github.com/andrewkemmer/sports_prediction_model.git"
#: The trial files live on main (HEAD == refs/heads/main).  A stale chat
#: branch here silently breaks the clone: keep this in step with the repo.
BRANCH = "main"
TRIAL_FILES = ["sport_si_abc.py", "si_model_odds.py", "sport_abc.py",
               "ab_delay.py"]


def clone_cell() -> str:
    return f'''import os, subprocess

REPO = "{REPO}"
URL = "{URL}"
BRANCH = "{BRANCH}"
if os.path.isdir(REPO):
    # A restored interactive session keeps the previous /kaggle/working, so an
    # existing clone can be an older commit. Trusting it is how a pre-de-vig
    # run once re-pushed stale files: refresh the tracked tree instead.
    subprocess.run(["git", "-C", REPO, "fetch", "--quiet", "--depth", "1",
                    "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO, "reset", "--hard", "--quiet", "FETCH_HEAD"],
                   check=True)
    print("refreshed existing clone", flush=True)
else:
    subprocess.run(["git", "clone", "--quiet", "--depth", "1",
                    "--branch", BRANCH, "--single-branch", URL, REPO],
                   check=True)
print(subprocess.run(["git", "-C", REPO, "log", "-1", "--oneline"],
                     capture_output=True, text=True).stdout.strip())
# Fail loudly on a stale branch instead of on a confusing ImportError later.
need = {TRIAL_FILES!r}
missing = [f for f in need if not os.path.exists(os.path.join(REPO, f))]
if missing:
    raise SystemExit(f"branch {{BRANCH}} is missing {{missing}}: push or merge "
                     f"the trial files, or change BRANCH in make_si_abc_notebooks.py")
# The whole point of this trial's re-run is the de-vig settlement; a clone that
# predates it would silently report vig-payout ROI under the same filenames.
harness = open(os.path.join(REPO, "sport_si_abc.py"), encoding="utf-8").read()
if "profit_fair" not in harness:
    raise SystemExit("branch {{BRANCH}} predates the de-vig settlement "
                     "(no profit_fair in sport_si_abc.py): pull main before "
                     "running, or the ROI tables would be vig payouts")
print("harness has de-vig settlement: profit_fair present", flush=True)
print("trial files present:", need, flush=True)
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


#: Pushed by the final cell: the A-F answer set without the heavy OOF frame.
#: oof_merged.csv is the graded per-game frame (one row per game, every arm);
#: the four light files carry the metrics and the ROI tables themselves.
PUSH_TEMPLATE = '''# Push the light A-F results to kaggle/daily-<date> so a cancelled or
# disconnected session cannot lose them. oof_merged.csv is deliberately left
# behind. Token: env -> /kaggle/input dataset file -> MY_GITHUB_TOKEN secret.
import base64, os, time, traceback
from datetime import datetime, timezone
import requests

REPO = "andrewkemmer/sports_prediction_model"
API = "https://api.github.com"
SPORT = "__SPORT__"
OUT = "/kaggle/working/sport_si_abc/" + SPORT
LIGHT = ["summary.json", "metrics.csv", "roi_bands.csv", "roi_threshold.csv",
         "roi_prob_bands.csv", "oof_selections.csv"]

NOW = datetime.now(timezone.utc)
BRANCH = "kaggle/daily-" + NOW.strftime("%Y-%m-%d")
PREFIX = "kaggle_logs/si_abc/" + SPORT + "/" + NOW.strftime("%Y-%m-%d")


def token():
    for name in ("GITHUB_TOKEN", "MY_GITHUB_TOKEN"):
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip(), "env:" + name
    import glob as _glob
    for path in sorted(_glob.glob("/kaggle/input/**/*", recursive=True)):
        if not os.path.isfile(path):
            continue
        if os.path.basename(path) not in ("github_token.txt", "gh_token.txt",
                                          "token.txt", "github_token", "gh_token"):
            continue
        try:
            val = open(path).read().strip().splitlines()[0].strip()
        except (OSError, IndexError):
            continue
        if val:
            return val, "dataset:" + os.path.relpath(path, "/kaggle/input")
    try:
        from kaggle_secrets import UserSecretsClient
    except Exception as exc:
        return "", "no secret runtime:" + type(exc).__name__
    client = UserSecretsClient()
    for name in ("MY_GITHUB_TOKEN", "GITHUB_TOKEN"):
        try:
            val = client.get_secret(name)
        except Exception:
            continue
        if val and val.strip():
            return val.strip(), "kaggle_secret:" + name
    return "", "missing: no token in env, /kaggle/input or attached secret"


def hdr(tok):
    return {"Authorization": "Bearer " + tok,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"}


def ensure_branch(tok):
    r = requests.get(API + "/repos/" + REPO + "/git/ref/heads/" + BRANCH,
                     headers=hdr(tok), timeout=30)
    if r.status_code == 200:
        return "exists"
    if r.status_code != 404:
        raise RuntimeError("branch lookup " + str(r.status_code) + ": " + r.text[:200])
    r = requests.get(API + "/repos/" + REPO + "/git/ref/heads/main",
                     headers=hdr(tok), timeout=30)
    r.raise_for_status()
    sha = r.json()["object"]["sha"]
    r = requests.post(API + "/repos/" + REPO + "/git/refs", headers=hdr(tok),
                      timeout=30, json={"ref": "refs/heads/" + BRANCH, "sha": sha})
    if r.status_code not in (201, 422):
        raise RuntimeError("branch create " + str(r.status_code) + ": " + r.text[:200])
    return "created"


def put(tok, path, data, message):
    url = API + "/repos/" + REPO + "/contents/" + path
    body = {"message": message, "branch": BRANCH,
            "content": base64.b64encode(data).decode("ascii")}
    r = requests.get(url, headers=hdr(tok), params={"ref": BRANCH}, timeout=30)
    if r.status_code == 200:
        body["sha"] = r.json()["sha"]
    elif r.status_code != 404:
        raise RuntimeError("lookup " + path + " " + str(r.status_code))
    r = requests.put(url, headers=hdr(tok), json=body, timeout=120)
    if r.status_code not in (200, 201):
        raise RuntimeError("put " + path + " " + str(r.status_code) + ": " + r.text[:200])
    return r.json()["content"]["sha"]


print("result dir " + OUT + " -> "
      + (str(sorted(os.listdir(OUT))) if os.path.isdir(OUT) else "MISSING"), flush=True)
present = [n for n in LIGHT if os.path.exists(os.path.join(OUT, n))]
missing = [n for n in LIGHT if n not in present]
if not present:
    raise SystemExit("no result files in " + OUT + ": the run cell did not get far "
                     "enough to write results")

# Kaggle keeps executing later cells after an exception, and a restored session
# keeps the previous /kaggle/working. Together those re-pushed a PREVIOUS run's
# files as if they were fresh. Refuse anything old or pre-de-vig.
FRESH_MIN = 180
for name in present:
    age = (time.time() - os.path.getmtime(os.path.join(OUT, name))) / 60
    print("  %-18s %7.1f min old" % (name, age), flush=True)
stale = [n for n in present
         if (time.time() - os.path.getmtime(os.path.join(OUT, n))) / 60 > FRESH_MIN]
if stale:
    raise SystemExit("refusing to push stale results (older than " + str(FRESH_MIN)
                     + " min): " + ", ".join(stale)
                     + " -- the fit cell did not run in this session")
bands = os.path.join(OUT, "roi_bands.csv")
if "roi_fair" not in open(bands, encoding="utf-8").readline():
    raise SystemExit("refusing to push: roi_bands.csv has no roi_fair column, "
                     "so these are vig-payout results, not the de-vig build")

tok, src = token()
print("token_source " + src, flush=True)
if not tok:
    raise SystemExit("no GitHub token attached: cannot push results to " + BRANCH)

stamp = NOW.strftime("%Y-%m-%dT%H:%M:%SZ")
print("branch " + BRANCH + " (" + ensure_branch(tok) + ")", flush=True)
note = ["sport " + SPORT, "branch " + BRANCH, "prefix " + PREFIX,
        "started " + str(present), "missing " + str(missing)]
for name in present:
    with open(os.path.join(OUT, name), "rb") as fh:
        data = fh.read()
    sha = put(tok, PREFIX + "/" + name, data,
              "si_abc " + SPORT + " " + name + " " + stamp)
    note.append(name + " " + str(len(data)) + " B sha " + sha[:10])
    print("pushed " + name + " (" + str(len(data)) + " B)", flush=True)

put(tok, PREFIX + "/push_note.txt", ("\\n".join(note) + "\\n").encode(),
    "si_abc " + SPORT + " push note " + stamp)

verified = 0
for name in present + ["push_note.txt"]:
    r = requests.get(API + "/repos/" + REPO + "/contents/" + PREFIX + "/" + name,
                     headers=hdr(tok), params={"ref": BRANCH}, timeout=30)
    if r.status_code == 200:
        verified += 1
print("verified " + str(verified) + "/" + str(len(present) + 1) + " on " + BRANCH
      + " under " + PREFIX, flush=True)
if verified != len(present) + 1:
    raise SystemExit("push verification failed: " + str(verified) + " readable back")
'''


def push_cell(sport: str) -> str:
    return PUSH_TEMPLATE.replace("__SPORT__", sport)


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
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": [push_cell(sport)]},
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
        "C per-fold offset fit between A and B. D A with the TAB market "
        "offset held at 1. E SI with the market offset held at 1. F A+SI "
        "with the market offset held at 1. Pooled AUC/logloss plus ROI at "
        "TAB decimals, pooled and per model edge band. TAB is the only "
        "market series ingested.",
        "pandas numpy scipy sklearn xgboost lightgbm pyarrow "
        "pdfplumber tqdm gitpython openpyxl requests",
    ),
    "nhl": (
        "NHL six-arm: incumbent vs Stats Insider model vs market offsets",
        "A incumbent production moneyline. B Stats Insider Pythag model "
        "odds (same /pre ingestion as the TAB market pull, closing vintage). "
        "C per-fold offset fit between A and B. D A with the TAB market "
        "offset held at 1. E SI with the market offset held at 1. F A+SI "
        "with the market offset held at 1. Pooled AUC/logloss plus ROI at "
        "TAB decimals, pooled and per model edge band. TAB is the only "
        "market series ingested.",
        "pandas numpy scipy sklearn xgboost lightgbm pyarrow requests tqdm",
    ),
}

NOTEBOOKS = {"nba": "kaggle_nba_si_abc_v1.ipynb",
             "nhl": "kaggle_nhl_si_abc_v1.ipynb"}
#: Kaggle rejects a kernel whose title does not slugify to its id, so the
#: published title is the slug in words -- the descriptive title lives in the
#: notebook's first markdown cell instead.
KERNEL_TITLES = {"nba": "Sports Prediction Model SI ABC NBA",
                 "nhl": "Sports Prediction Model SI ABC NHL"}
#: Order matters: NBA first, NHL only after NBA reports COMPLETE.
ORDER = ("nba", "nhl")


def kaggle_username() -> str:
    env = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env:
        return env
    try:
        out = subprocess.run(["kaggle", "config", "view"], check=True,
                             capture_output=True, text=True).stdout
    except Exception as exc:  # noqa: BLE001 - no CLI, no launch
        raise SystemExit(f"no KAGGLE_USERNAME and `kaggle config view` failed: "
                         f"{exc}: export KAGGLE_USERNAME/KAGGLE_KEY first") from exc
    for line in out.splitlines():
        if line.strip().lower().startswith("username"):
            return line.split("=", 1)[1].strip()
    raise SystemExit("could not read the Kaggle username from `kaggle config view`")


def _slug(sport: str) -> str:
    return f"sports-prediction-model-si-abc-{sport}"


def push_one(sport: str, user: str, wait_min: int, poll_s: int = 60,
             wait: bool = True) -> str:
    """Push one notebook; optionally block until its kernel leaves the run.

    With ``wait=False`` this submits and returns the kernel ref without
    ever asking for status -- the submit-and-move-on path when the caller
    has no way to hold a long-lived process open. The wait, when asked for,
    happens inside this one command (``kaggle kernels status`` every
    ``poll_s`` seconds), so the caller never polls a chat.
    """
    stage = Path(tempfile.mkdtemp(prefix=f"si_abc_{sport}_"))
    nb = NOTEBOOKS[sport]
    shutil.copy(ROOT / nb, stage / nb)
    ref = f"{user}/{_slug(sport)}"
    meta = {
        "id": ref,
        "title": KERNEL_TITLES[sport],
        "code_file": nb,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "keywords": [],
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"[{sport}] pushing {ref}", flush=True)
    subprocess.run(["kaggle", "kernels", "push", "-p", str(stage)], check=True)
    if not wait:
        print(f"[{sport}] submitted {ref} (not waiting)", flush=True)
        return ref
    deadline = time.time() + wait_min * 60
    while time.time() < deadline:
        st = subprocess.run(["kaggle", "kernels", "status", ref],
                            capture_output=True, text=True)
        line = (st.stdout or st.stderr).strip().replace("\n", " ")
        print(f"[{sport}] {line}", flush=True)
        low = line.lower()
        if "complete" in low:
            return ref
        if "error" in low or "cancel" in low:
            raise SystemExit(f"[{sport}] kernel failed: {line}")
        time.sleep(poll_s)
    raise SystemExit(f"[{sport}] timed out after {wait_min} min waiting on {ref}")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--push", action="store_true",
                    help="submit NBA, wait, then NHL (one kernel at a time)")
    ap.add_argument("--only", default="", choices=("", "nba", "nhl"))
    ap.add_argument("--no-wait", action="store_true",
                    help="submit and return immediately; never poll status")
    ap.add_argument("--wait-min", type=int, default=300,
                    help="per-kernel wait budget (default 300)")
    ap.add_argument("--poll-s", type=int, default=60)
    ap.add_argument("--out-dir", default="si_abc_out",
                    help="where completed kernels' outputs are downloaded")
    args = ap.parse_args(argv)

    for sport in ORDER:
        path = ROOT / NOTEBOOKS[sport]
        path.write_text(json.dumps(notebook(sport, *SPECS[sport]),
                                   indent=1) + "\n")
        print("wrote", path, flush=True)
    if not args.push:
        return 0

    user = kaggle_username()
    out_root = ROOT / args.out_dir
    for sport in ([args.only] if args.only else list(ORDER)):
        ref = push_one(sport, user, args.wait_min, args.poll_s,
                       wait=not args.no_wait)
        if args.no_wait:
            continue
        dest = out_root / sport
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[{sport}] downloading outputs -> {dest}", flush=True)
        subprocess.run(["kaggle", "kernels", "output", ref, "-p", str(dest)],
                       check=False)
        summary = dest / "sport_si_abc" / sport / "summary.json"
        if summary.exists():
            print(summary.read_text()[:20000], flush=True)
        else:
            print(f"[{sport}] summary.json not found under {dest}: inspect the "
                  f"{ref} log", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
