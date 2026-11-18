"""The whole experiment programme as two GPU lanes (Kaggle "GPU T4 x2": one lane per GPU).

    CUDA_VISIBLE_DEVICES=0 python kaggle/run_pipeline.py --lane A
    CUDA_VISIBLE_DEVICES=1 python kaggle/run_pipeline.py --lane B

Lane A (headline): train manifest, RIGID (C2, Q1), CLIP probe (Q4), parity gate (T3),
    main manifold run at full DIRECTION size (C1), format-controlled run (Q1), modern holdout
    (T9), app calibration.
Lane B (ablations): holdout build, null models + latent space (C4, Q2), LoRA fine-tunes (Q4),
    corruptions for all detectors (C5), Monte Carlo study at s=32 (C3, Q3), then stretch
    items: LLaVA captions (paper setting) and an SD 2 base-model swap.

Stages run in priority order; anything that would start past --budget-hours is logged as
skipped and picked up by the next session (every store resumes). A failed command is logged
and the lane moves on. Logs: results/compute_log_<lane>.csv.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
OFFICIAL = os.environ.get("OFFICIAL_DIR", "/tmp/official")
OFFICIAL_URL = ("https://github.com/JonathanBrok/Manifold-Induced-Biases-for-Zero-shot-and-"
                "Few-shot-Detection-of-Generated-Images")

ABL = "--per-gen 30 --n-real 210 --sets dev,test"  # ~840 images per ablation
MC = "--per-gen 15 --n-real 105 --sets dev,test"  # ~420 images for s=32 runs
M8 = "--detector manifold --s 8"
MB = M8 + " --caption blip --shared-noise"  # main runs: shared directions (2x faster)
MS = M8 + " --shared-noise"  # corruption study (lane A in session 2)
RL = "--detector rigid --rigid-model facebook/dinov2-large"
RB = "--detector rigid --rigid-model facebook/dinov2-base"
TP = "--detector trained --weights weights/probe-all8"
CORR = ["jpeg90", "jpeg75", "jpeg50", "blur3", "down0.5"]


def ex(args: str) -> str:
    return f"{PY} scripts/extract.py {args}"


def an(args: str) -> str:
    return f"{PY} scripts/analyze.py {args}"


def wait_for(path: str, hours: float = 4) -> str:
    return (f"{PY} -c \"import os,time;t=time.time()\n"
            f"while not os.path.exists('{path}') and time.time()-t<{hours * 3600}: time.sleep(60)\"")


def all_keys(pattern: str = "*") -> str:
    return " ".join(sorted(os.path.basename(d) for d in glob.glob(f"results/scores/{pattern}")
                           if glob.glob(f"{d}/part-*.parquet")))


def train_gen() -> str:
    """Q4's single training generator: SD14 if the train split has it, else SD15."""
    f = ROOT / "manifests" / "train_pool.csv"
    gens = set(pd.read_csv(f, usecols=["generator"]).generator) if f.exists() else set()
    return "SD14" if "SD14" in gens else "SD15"


def final_tables():
    cmds = [lambda: an(f"eval {all_keys()}")]
    for m in ("zero", "echo", "random_init"):
        cmds.append(an(f"compare manifold-clip_iid_s8_empty__raw__sub30 "
                       f"manifold-clip_iid_s8_empty_{m}__raw__sub30"))
    cmds += [an("compare manifold-clip_iid_s8_blip_shared__raw rigid-dinov2-large_lam0.05__raw"),
             an("compare manifold-clip_iid_s8_blip_shared__raw__holdout "
                "rigid-dinov2-large_lam0.05__raw__holdout"),
             an("variance manifold-clip_iid_s32_empty_shared__raw__sub15 "
                "manifold-clip_antithetic_s32_empty_shared__raw__sub15"),
             an("fusion manifold-clip_iid_s8_blip_shared__raw trained-probe-all8-1k__jpeg96"),
             an("summary")]
    return cmds


def lane_a():
    tg = train_gen
    return [
        ("T0 train manifest", [f"{PY} scripts/make_manifests.py --split train",
                               an("metadata")]),
        ("T1 RIGID", [ex(f"{RL} --regime {r}") for r in ("raw", "jpeg96", "jpeg96_res256")]
         + [ex(f"{RL} --lam {lam} --regime raw --sets calib,dev") for lam in (0.01, 0.1)]
         + [ex(f"{RB} --regime jpeg96")]),
        ("T2 probe", [f"{PY} train/extract_features.py --manifest manifests/main.csv",
                      f"{PY} train/extract_features.py --manifest manifests/train_pool.csv",
                      lambda: f"{PY} train/train_probe.py --train-gens {tg()} "
                              f"--tag {tg().lower()}",
                      f"{PY} train/train_probe.py --train-gens all --tag all8 --ns 32,512,all "
                      "--seeds 3",
                      f"{PY} train/train_probe.py --train-gens all --tag all8-1k --final-n 500 "
                      "--ns all"]),
        ("T3 parity", [f"test -d {OFFICIAL} || git clone -q {OFFICIAL_URL} {OFFICIAL}",
                       f"{PY} scripts/parity_official.py --official-dir {OFFICIAL} --n 50 "
                       "--s 8 --repeats 3"]),
        ("T4 main manifold (C1)", [ex(f"{MB} --regime raw")]),
        ("T4 format control (Q1)", [ex(f"{MB} --regime jpeg96 {ABL}"),
                                    ex(f"{MB} --regime jpeg96_res256 {ABL}")]),
        ("T9 holdout extracts",
         [wait_for("manifests/holdout.csv", 1)]
         + [ex(f"{d} --manifest manifests/holdout.csv --sets test --regime {r} --tag holdout")
            for d, r in ((TP, "jpeg96"), (RB, "jpeg96"), (RL, "raw"),
                         (MB, "raw"))]),
        ("T3b parity diagnosis", [f"test -d {OFFICIAL} || git clone -q {OFFICIAL_URL} {OFFICIAL}",
                                  f"{PY} scripts/parity_official.py --official-dir {OFFICIAL} "
                                  "--n 50 --s 8 --repeats 3 --resize torchvision "
                                  "--out parity_torchvision"]),
        ("T7 manifold corruptions (C5)",
         [ex(f"{MS} --regime jpeg96 {ABL}")]
         + [ex(f"{MS} --regime jpeg96 --corruption {c} {ABL}") for c in CORR]),
        ("app calibration", [ex(f"{M8} --regime jpeg96 --per-gen 30 --n-real 210")]),
        ("final tables", final_tables()),
    ]


def lane_b():
    tg = train_gen
    return [
        ("T9 holdout build", [f"{PY} scripts/make_holdout.py --n-fake 1000 --n-real 1000 "
                              "--cap 150"]),
        ("T5 nulls + latent (C4, Q2)",
         [ex(f"{M8} --regime raw {ABL}")]
         + [ex(f"{M8} --regime raw --unet-mode {m} {ABL}") for m in ("zero", "echo",
                                                                    "random_init")]
         + [ex(f"{M8} --regime raw --space latent {ABL}"),
            ex(f"{M8} --regime raw --latent mean {ABL}")]),
        ("T8 LoRA (Q4)",
         [wait_for("manifests/train_pool.csv", 3)]
         + [lambda s=s: f"{PY} train/finetune_lora.py --train-gens {tg()} "
                        f"--tag {tg().lower()}-s{s} --seed {s} --epochs 3" for s in (0, 1, 2)]
         + [lambda n=n: f"{PY} train/finetune_lora.py --train-gens {tg()} "
                        f"--tag {tg().lower()}-n{n} --n-fakes {n} --epochs 5" for n in (32, 128,
                                                                                  512)]
         + [f"{PY} train/finetune_lora.py --train-gens all --tag all8 --n-fakes 6000 "
            "--epochs 3"]),
        ("T7 corruptions (C5)",
         [wait_for("weights/probe-all8/head.safetensors", 3)]
         + [ex(f"{d} --regime jpeg96 {ABL}") for d in (RL, TP)]
         + [ex(f"{d} --regime jpeg96 --corruption {c} {ABL}") for c in CORR
            for d in (RL, TP)]),
        ("T6 Monte Carlo (C3, Q3)",
         [ex(f"--detector manifold --s 32 --sampler {s} --shared-noise --regime raw {MC}")
          for s in ("iid", "antithetic")]
         + [ex("--detector manifold --s 32 --sampler orthogonal --shared-noise --regime raw "
               "--per-gen 8 --n-real 56 --sets dev,test")]),
        ("stretch: LLaVA captions", [f"{PY} -m pip install -q bitsandbytes",
                                     ex(f"{M8} --caption llava --regime raw {ABL}")]),
        ("stretch: SD2 base", [ex(f"{M8} --regime raw --model-id "
                                  f"sd2-community/stable-diffusion-2-base {ABL}")]),
        ("final tables", final_tables()),
    ]


def lane_smoke():
    """Every GPU code path on a handful of images (~30 min). Outputs are tagged 'smoke'."""
    T = "--per-gen 2 --n-real 10 --sets dev,test --tag smoke"
    return [
        ("smoke", [
            f"{PY} scripts/make_manifests.py --split train",
            ex(f"{RL} --regime raw {T}"),
            ex(f"--detector manifold --s 4 --caption blip --regime raw {T}"),
            ex(f"--detector manifold --s 4 --unet-mode random_init --regime raw {T}"),
            ex(f"--detector manifold --s 4 --space latent --regime jpeg96 {T}"),
            ex(f"--detector manifold --s 4 --sampler antithetic --shared-noise --regime raw {T}"),
            ex(f"--detector manifold --s 2 --model-id sd2-community/stable-diffusion-2-base "
               f"--per-gen 1 --n-real 2 --sets test --tag smoke"),
            f"test -d {OFFICIAL} || git clone -q {OFFICIAL_URL} {OFFICIAL}",
            f"{PY} scripts/parity_official.py --official-dir {OFFICIAL} --n 4 --s 4 --repeats 2",
            f"{PY} scripts/make_holdout.py --n-fake 20 --n-real 20 --cap 5",
            ex(f"{RB} --manifest manifests/holdout.csv --sets test --regime jpeg96 --tag smokehold"),
            lambda: f"{PY} train/finetune_lora.py --train-gens {train_gen()} --tag smoke "
                    "--n-fakes 32 --epochs 1",
            lambda: an(f"eval {all_keys('*smoke*')} --orientation dev"),
        ]),
    ]


def run_cmd(cmd: str, timeout_s: float):
    """Run a shell command; on timeout kill its whole process group (so no orphaned Python
    keeps holding the GPU) and report 'timeout'."""
    import signal

    pr = subprocess.Popen(cmd, shell=True, start_new_session=True)
    try:
        return pr.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(pr.pid, signal.SIGKILL)
        pr.wait()
        return "timeout"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lane", choices=["A", "B", "S"], required=True)
    p.add_argument("--budget-hours", type=float, default=11.0)
    p.add_argument("--only", default=None, help="comma list of stage-name prefixes")
    p.add_argument("--cmd-timeout-hours", type=float, default=7.0)
    a = p.parse_args()
    os.chdir(ROOT)
    (ROOT / "results").mkdir(exist_ok=True)
    log = ROOT / "results" / f"compute_log_{a.lane}.csv"
    new = not log.exists()
    t_start = time.time()
    with open(log, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["lane", "stage", "command", "status", "minutes", "started"])
        for name, cmds in {"A": lane_a, "B": lane_b, "S": lane_smoke}[a.lane]():
            if a.only and not any(name.startswith(o) for o in a.only.split(",")):
                continue
            for cmd in cmds:
                cmd = cmd() if callable(cmd) else cmd
                now = time.strftime("%Y-%m-%d %H:%M")
                if (time.time() - t_start) / 3600 > a.budget_hours and name != "final tables":
                    w.writerow([a.lane, name, cmd, "skipped_budget", 0, now])
                    fh.flush()
                    continue
                print(f"\n=== [{a.lane}] [{name}] {cmd}", flush=True)
                t0 = time.time()
                left = a.budget_hours * 3600 - (time.time() - t_start) + 1800
                rc = run_cmd(cmd, max(600, min(a.cmd_timeout_hours * 3600, left)))
                w.writerow([a.lane, name, cmd, "ok" if rc == 0 else f"failed({rc})",
                            round((time.time() - t0) / 60, 1), now])
                fh.flush()
    print(f"\nlane {a.lane} finished in {(time.time() - t_start) / 3600:.2f} h; log: {log}")


if __name__ == "__main__":
    main()
