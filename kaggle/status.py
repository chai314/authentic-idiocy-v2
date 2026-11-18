"""Where are the Kaggle runs, and what should happen next? Safe to run any time, by anyone.

    python kaggle/status.py --user <kaggle-username>            # status of every run
    python kaggle/status.py --user <kaggle-username> --pull     # + download finished outputs

For each kernel (smoke, run1, run2, ...) prints its status; with --pull, downloads finished
outputs to kaggle_out/<kernel>/ and summarises its compute logs (ok / failed / skipped), then
prints the exact next command. Downloads are merged into the local repo (results/, calib/,
weights/, manifests/) so the local app picks up new calibrations and weights.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(Path(sys.executable).parent / "kaggle")
MERGE = ("results", "calib", "weights", "manifests", "runs")


def kag(*args: str) -> str:
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def status(kid: str) -> str:
    s = kag("kernels", "status", kid).lower()
    for word in ("complete", "running", "queued", "error", "cancel"):
        if word in s:
            return word
    return "absent"  # unknown kernel (Kaggle's message varies)


def summarise(out: Path) -> tuple[int, int, int]:
    logs = list(out.rglob("compute_log_*.csv"))
    ok = bad = skip = 0
    for f in logs:
        d = pd.read_csv(f)
        ok += (d.status == "ok").sum()
        skip += (d.status == "skipped_budget").sum()
        failed = d[d.status.str.startswith("failed")]
        bad += len(failed)
        for r in failed.itertuples():
            print(f"    FAILED [{r.lane}] {r.stage}: {r.command[:140]}")
        print(f"  {f.name}: {len(d)} commands, {(d.status == 'ok').sum()} ok, "
              f"{len(failed)} failed, {(d.status == 'skipped_budget').sum()} skipped "
              f"({d.minutes.sum() / 60:.1f} h)")
    s = next(iter(out.rglob("summary.md")), None)
    if s:
        print("\n" + s.read_text(encoding="utf-8")[:3000])
    return ok, bad, skip


def merge(out: Path):
    base = next(iter(out.rglob("aiv2")), None)
    if base is None:
        return
    for sub in MERGE:
        if (base / sub).is_dir():
            shutil.copytree(base / sub, ROOT / sub, dirs_exist_ok=True)
    print(f"  merged {', '.join(MERGE)} into {ROOT}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--user", required=True)
    p.add_argument("--pull", action="store_true")
    a = p.parse_args()
    names = ["authidiocy-v2-smoke"] + [f"authidiocy-v2-run{i}" for i in range(1, 6)]
    last_run, last_state = 0, None
    for n in names:
        st = status(f"{a.user}/{n}")
        if st == "absent":
            continue
        print(f"{n}: {st}")
        if n.startswith("authidiocy-v2-run"):
            last_run, last_state = int(n[-1]), st
        if a.pull and st in ("complete", "error"):
            out = ROOT / "kaggle_out" / n
            if not out.exists():
                out.mkdir(parents=True)
                print("  downloading outputs ...")
                kag("kernels", "output", f"{a.user}/{n}", "-p", str(out))
            summarise(out)
            if n.startswith("authidiocy-v2-run"):
                merge(out)

    print("\nNEXT:")
    py = sys.executable
    if last_run == 0:
        print(f"  (after the smoke run is complete and clean)\n"
              f"  {py} kaggle/push.py --user {a.user} --session 1")
    elif last_state in ("running", "queued"):
        print(f"  run{last_run} is still {last_state}; check again later.")
    else:
        print(f"  If run{last_run}'s logs show skipped or failed stages, launch the next session "
              f"(it merges earlier outputs and resumes):\n"
              f"  {py} kaggle/push.py --user {a.user} --session {last_run + 1} --kernel-only\n"
              f"  Otherwise everything is done: {py} app/gradio_app.py")


if __name__ == "__main__":
    main()
