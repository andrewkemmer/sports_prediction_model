"""Build and push the NBA/NHL residual-stack A/B Kaggle kernels.

Scenario A: incumbent ensemble, offset 0, no market input.
Scenario B: Elastic-Net logit init_score + tree residual, log-loss.
"""
from __future__ import annotations
import json, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "/kaggle/working/sports_prediction_model"
URL = "https://github.com/andrewkemmer/sports_prediction_model.git"
BRANCH = "main"
TRIAL_FILES = ["ab_delay.py"]


def harness_cell() -> str:
    import base64
    raw = (ROOT / "resid_stack_ab.py").read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return (
        "import base64\n"
        f"HARNESS_B64 = \"{b64}\"\n"
        f"REPO = \"{REPO}\"\n"
        "open(REPO + \"/resid_stack_ab.py\", \"wb\").write(base64.b64decode(HARNESS_B64))\n"
        "print(\"harness written\", flush=True)\n"
    )

def clone_cell() -> str:
    return f'''import os, subprocess
REPO = "{REPO}"
URL = "{URL}"
BRANCH = "{BRANCH}"
if os.path.isdir(REPO):
    subprocess.run(["git", "-C", REPO, "fetch", "--quiet", "--depth", "1", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO, "reset", "--quiet", "--hard", "FETCH_HEAD"], check=True)
    print("refreshed existing clone", flush=True)
else:
    subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", BRANCH, "--single-branch", URL, REPO], check=True)
print(subprocess.run(["git", "-C", REPO, "log", "-1", "--oneline"], capture_output=True, text=True).stdout.strip())
need = {TRIAL_FILES!r}
missing = [f for f in need if not os.path.exists(os.path.join(REPO, f))]
if missing:
    raise SystemExit(f"branch {{BRANCH}} is missing {{missing}}")
print("trial files present", flush=True)
'''

def install(packages: str) -> str:
    return f'''import importlib, subprocess, sys
need = [p for p in "{packages}".split() if importlib.util.find_spec(p) is None]
if need:
    print("installing:", need, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
print("deps ok", flush=True)
'''

def run_cell(sport: str) -> str:
    return f'''import subprocess, sys, time
from pathlib import Path
REPO = "{REPO}"
OUT = Path("/kaggle/working/resid_stack/{sport}")
OUT.mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, "resid_stack_ab.py", "--sport", "{sport}", "--out", str(OUT)]
print(" ".join(cmd), flush=True)
t0 = time.time()
rc = subprocess.call(cmd, cwd=REPO)
print(f"run rc={{rc}} in {{(time.time() - t0) / 60:.1f}} min", flush=True)
if rc:
    raise SystemExit("resid_stack_ab failed")
print((OUT / "summary.json").read_text()[:20000])
print(open(REPO + "/../commit.txt", "w").write("") if False else "")
import subprocess as _sp
print(_sp.run(["git", "-C", REPO, "log", "-1", "--oneline"], capture_output=True, text=True).stdout.strip())
'''

PUSH_TEMPLATE = '''import base64, os, time, traceback
from datetime import datetime, timezone
import requests
REPO = "andrewkemmer/sports_prediction_model"
API = "https://api.github.com"
SPORT = "__SPORT__"
OUT = "/kaggle/working/resid_stack/" + SPORT
LIGHT = ["summary.json", "metrics.csv", "oof_merged.csv"]
NOW = datetime.now(timezone.utc)
BRANCH = "kaggle/daily-" + NOW.strftime("%Y-%m-%d")
PREFIX = "kaggle_logs/resid_stack/" + SPORT + "/" + NOW.strftime("%Y-%m-%d")
def token():
    for name in ("GITHUB_TOKEN", "MY_GITHUB_TOKEN"):
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip(), "env:" + name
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
    return "", "missing token"
def hdr(tok):
    return {"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
def ensure_branch(tok):
    r = requests.get(API + "/repos/" + REPO + "/git/ref/heads/" + BRANCH, headers=hdr(tok), timeout=30)
    if r.status_code == 200:
        return "exists"
    if r.status_code != 404:
        raise RuntimeError("branch lookup " + str(r.status_code))
    r = requests.get(API + "/repos/" + REPO + "/git/ref/heads/main", headers=hdr(tok), timeout=30)
    r.raise_for_status()
    sha = r.json()["object"]["sha"]
    r = requests.post(API + "/repos/" + REPO + "/git/refs", headers=hdr(tok), timeout=30, json={"ref": "refs/heads/" + BRANCH, "sha": sha})
    if r.status_code not in (201, 422):
        raise RuntimeError("branch create " + str(r.status_code) + ": " + r.text[:200])
    return "created"
def put(tok, path, data, message):
    url = API + "/repos/" + REPO + "/contents/" + path
    body = {"message": message, "branch": BRANCH, "content": base64.b64encode(data).decode("ascii")}
    r = requests.get(url, headers=hdr(tok), params={"ref": BRANCH}, timeout=30)
    if r.status_code == 200:
        body["sha"] = r.json()["sha"]
    r = requests.put(url, headers=hdr(tok), json=body, timeout=120)
    if r.status_code not in (200, 201):
        raise RuntimeError("put " + path + " " + str(r.status_code) + ": " + r.text[:200])
    return r.json()["content"]["sha"]
print("result dir " + OUT, flush=True)
present = [n for n in LIGHT if os.path.exists(os.path.join(OUT, n))]
if not present:
    raise SystemExit("no result files in " + OUT)
tok, src = token()
print("token_source " + src, flush=True)
if not tok:
    raise SystemExit("no GitHub token: cannot push results to " + BRANCH)
stamp = NOW.strftime("%Y-%m-%dT%H:%M:%SZ")
print("branch " + BRANCH + " (" + ensure_branch(tok) + ")", flush=True)
for name in present:
    with open(os.path.join(OUT, name), "rb") as fh:
        data = fh.read()
    sha = put(tok, PREFIX + "/" + name, data, "resid_stack " + SPORT + " " + name + " " + stamp)
    print("pushed " + name + " sha " + sha[:10], flush=True)
'''

def push_cell(sport: str) -> str:
    return PUSH_TEMPLATE.replace("__SPORT__", sport)

def notebook(sport: str) -> dict:
    title = f"NBA residual stack A/B (EN logit + tree residual)" if sport == "nba" else f"NHL residual stack A/B (EN logit + tree residual)"
    desc = ("Scenario A: incumbent ensemble, offset 0, no market. Scenario B: Elastic-Net logit as "
            "init_score/base_margin for XGBoost+LightGBM, binary log-loss. No market, F0, or SI data in training. "
            "Market is used only for the own-edge metric slice when available.")
    return {"cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [f"# {title}\n\n{desc}\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [clone_cell()]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [harness_cell()]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": [install("pandas numpy scipy sklearn xgboost lightgbm pyarrow requests tqdm")]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [run_cell(sport)]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [push_cell(sport)]},
    ], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                    "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}

NOTEBOOKS = {"nba": "kaggle_nba_resid_stack_v1.ipynb", "nhl": "kaggle_nhl_resid_stack_v1.ipynb"}
TITLES = {"nba": "Resid Stack Ab Nba V1", "nhl": "Resid Stack Ab Nhl V1"}
ORDER = ("nba", "nhl")

def kaggle_username() -> str:
    import os
    env = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env:
        return env
    out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True)
    for line in (out.stdout or "").splitlines():
        if line.strip().lower().startswith("username"):
            return line.split("=", 1)[1].strip()
    raise SystemExit("no Kaggle username")

def _slug(sport: str) -> str:
    return f"resid-stack-ab-{sport}-v1"

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--only", default="", choices=("", "nba", "nhl"))
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--wait-min", type=int, default=300)
    args = ap.parse_args(argv)
    for sport in ORDER:
        path = ROOT / NOTEBOOKS[sport]
        path.write_text(json.dumps(notebook(sport), indent=1) + "\n")
        print("wrote", path, flush=True)
    if not args.push:
        return 0
    user = kaggle_username()
    for sport in ([args.only] if args.only else list(ORDER)):
        stage = Path(tempfile.mkdtemp(prefix=f"resid_{sport}_"))
        nb = NOTEBOOKS[sport]
        shutil.copy(ROOT / nb, stage / nb)
        ref = f"{user}/{_slug(sport)}"
        meta = {"id": ref, "title": TITLES[sport], "code_file": nb, "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
                "enable_internet": True, "dataset_sources": [], "competition_sources": [],
                "kernel_sources": [], "keywords": []}
        (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        print(f"[{sport}] pushing {ref}", flush=True)
        subprocess.run(["kaggle", "kernels", "push", "-p", str(stage)], check=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
