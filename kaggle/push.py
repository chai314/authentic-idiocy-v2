"""Package the code as a private Kaggle dataset and launch a private GPU (T4 x2) kernel.

    python kaggle/push.py --user <kaggle-username> --session 1
    python kaggle/push.py --user <kaggle-username> --session 2      # merges session 1's outputs
    python kaggle/push.py --user <kaggle-username> --code-only      # just update the code

Uses the Kaggle CLI and its own token (~/.kaggle); this script never reads the token. Both the
dataset and the kernels are created private.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(Path(sys.executable).parent / "kaggle")
INCLUDE = ["src", "scripts", "train", "kaggle", "app", "tests", "manifests", "pyproject.toml",
           "README.md"]
SLUG_CODE = "authidiocy-code"


def run(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    print("$ kaggle", " ".join(args), flush=True)
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip(), flush=True)
    if check and r.returncode != 0:
        raise SystemExit(r.returncode)
    return r


def push_code(user: str, tmp: Path):
    d = tmp / "dataset"
    code = tmp / "aiv2_code"
    for item in INCLUDE:
        src = ROOT / item
        if src.is_dir():
            shutil.copytree(src, code / item, ignore=shutil.ignore_patterns("__pycache__"))
        elif src.exists():
            shutil.copy2(src, code / item)
    d.mkdir()
    shutil.make_archive(str(d / "aiv2_code"), "zip", tmp, "aiv2_code")
    (d / "dataset-metadata.json").write_text(json.dumps({
        "title": SLUG_CODE, "id": f"{user}/{SLUG_CODE}",
        "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}))
    exists = run("datasets", "status", f"{user}/{SLUG_CODE}", check=False).returncode == 0
    if exists:
        run("datasets", "version", "-p", str(d), "-m", "code update")
    else:
        run("datasets", "create", "-p", str(d))  # private by default
    import time

    for _ in range(40):  # wait until Kaggle has processed the upload
        r = run("datasets", "status", f"{user}/{SLUG_CODE}", check=False)
        if "ready" in r.stdout.lower():
            return
        time.sleep(15)


def push_kernel(user: str, session: int, tmp: Path, smoke: bool = False, budget: float = 10.8,
                timeout_s: int = 42000, only_a: str = "", only_b: str = ""):
    k = tmp / "kernel"
    k.mkdir()
    src = (ROOT / "kaggle" / "kernel_main.py").read_text()
    if smoke:
        src = src.replace('LANES = "AB"', 'LANES = "S"')
    src = src.replace('os.environ.get("AIV2_BUDGET_HOURS", "10.8")', f'"{budget}"')
    src = src.replace('ONLY = {"A": "", "B": ""}', f'ONLY = {{"A": {only_a!r}, "B": {only_b!r}}}')
    (k / "kernel_main.py").write_text(src)
    prev = [] if smoke else [f"{user}/authidiocy-v2-run{i}" for i in range(1, session)]
    name = "authidiocy-v2-smoke" if smoke else f"authidiocy-v2-run{session}"
    meta = {"id": f"{user}/{name}", "title": name,
            "code_file": "kernel_main.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/{SLUG_CODE}"], "kernel_sources": prev,
            "competition_sources": []}
    (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    # hard wall-clock caps so a hang can never burn a whole 12-hour session
    run("kernels", "push", "-p", str(k), "--accelerator", "NvidiaTeslaT4",
        "-t", "5400" if smoke else str(timeout_s))
    print(f"\nstatus: kaggle kernels status {meta['id']}\n"
          f"output: kaggle kernels output {meta['id']} -p kaggle_out/{name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--user", required=True)
    p.add_argument("--session", type=int, default=1)
    p.add_argument("--code-only", action="store_true")
    p.add_argument("--kernel-only", action="store_true")
    p.add_argument("--smoke", action="store_true", help="~30 min test of every GPU path")
    p.add_argument("--budget-hours", type=float, default=10.8)
    p.add_argument("--timeout", type=int, default=42000, help="hard kernel cap, seconds")
    p.add_argument("--only-a", default="")
    p.add_argument("--only-b", default="")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        if not a.kernel_only:
            push_code(a.user, tmp)
        if not a.code_only:
            push_kernel(a.user, a.session, tmp, a.smoke, a.budget_hours, a.timeout, a.only_a,
                        a.only_b)


if __name__ == "__main__":
    main()
