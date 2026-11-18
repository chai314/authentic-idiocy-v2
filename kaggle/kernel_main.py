"""Kaggle kernel entry point: set up, merge earlier sessions' outputs, run both lanes on the
two T4s in parallel. Every lane line is echoed to the kernel log with a [A]/[B] prefix, so
`kaggle kernels logs -f <kernel>` shows live progress. Outputs land in /kaggle/working/aiv2.
"""

import glob
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile

W = "/kaggle/working/aiv2"
BUDGET = os.environ.get("AIV2_BUDGET_HOURS", "10.8")
LANES = "AB"  # push.py --smoke rewrites this to "S"
ONLY = {"A": "", "B": ""}  # push.py --only-a/--only-b: comma lists of stage-name prefixes

# 1. code: the authidiocy-code dataset (a zip that Kaggle may or may not have extracted)
if not os.path.exists(f"{W}/pyproject.toml"):
    found = glob.glob("/kaggle/input/**/aiv2_code/pyproject.toml", recursive=True)
    if found:
        shutil.copytree(os.path.dirname(found[0]), W, dirs_exist_ok=True)
    else:
        z = glob.glob("/kaggle/input/**/aiv2_code.zip", recursive=True)[0]
        zipfile.ZipFile(z).extractall("/kaggle/working/_code")
        shutil.copytree("/kaggle/working/_code/aiv2_code", W, dirs_exist_ok=True)
        shutil.rmtree("/kaggle/working/_code")

# 2. outputs of earlier sessions (attached as kernel sources) are merged in, oldest first
for prev in sorted(glob.glob("/kaggle/input/**/aiv2/results", recursive=True)):
    base = os.path.dirname(prev)
    for sub in ("results", "calib", "features", "weights", "manifests", "data_cache", "runs"):
        if os.path.isdir(f"{base}/{sub}"):
            shutil.copytree(f"{base}/{sub}", f"{W}/{sub}", dirs_exist_ok=True)
    print("merged earlier session outputs from", base, flush=True)

os.chdir(W)
# Kaggle ships torchao 0.10, which makes `peft` refuse to import (needs > 0.16)
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", ".[gpu]",
                       "imageio", "bitsandbytes"])
subprocess.call(["nvidia-smi", "-L"])

env = dict(os.environ, OFFICIAL_DIR="/tmp/official", HF_HUB_DISABLE_PROGRESS_BARS="1",
           TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")


def pump(proc, lane):
    with open(f"{W}/results_lane_{lane}.log", "a") as fh:
        for line in proc.stdout:
            fh.write(line)
            fh.flush()
            if "Retrying in" in line or "unauthenticated requests" in line:
                continue
            print(f"[{lane} {time.strftime('%H:%M')}] {line.rstrip()[:400]}", flush=True)


procs, threads = [], []
for lane, gpu in zip(LANES, "01"):
    pr = subprocess.Popen(
        [sys.executable, "kaggle/run_pipeline.py", "--lane", lane, "--budget-hours", BUDGET]
        + (["--only", ONLY[lane]] if ONLY.get(lane) else []),
        env=dict(env, CUDA_VISIBLE_DEVICES=gpu), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1)
    th = threading.Thread(target=pump, args=(pr, lane), daemon=True)
    th.start()
    procs.append(pr)
    threads.append(th)
    time.sleep(30)  # stagger model downloads
for pr in procs:
    pr.wait()
for th in threads:
    th.join(timeout=60)
print("both lanes done:", [pr.returncode for pr in procs], flush=True)
