"""Do the regenerated results match the committed ones?

    python scripts/check_results.py --clean         # before a rebuild: delete what it must recreate
    python scripts/check_results.py [--tol 1e-6]

Compares the working tree with `git show HEAD:<path>` for results/summary.md and every
results/**/*.csv and results/**/*.json, except files that scripts/reproduce_tables.sh does not
regenerate (compute_log_*, parity*, q4_probe_curve*) and the score stores in results/scores/
(they are inputs). Numbers must agree to an absolute tolerance (default 1e-6); everything else
(headers, strings, key sets, row counts) must match exactly. Missing, extra and differing
files all fail the check (exit 1) with a readable report. PNGs are not compared.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import io
import json
import math
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = ("results/compute_log_*", "results/parity*", "results/**/parity*",
        "results/q4_probe_curve*", "results/scores/*", "results/crown_jewel/*",
        "results/eval_log.txt")


def wanted(rel: str) -> bool:
    if rel == "results/summary.md":
        return True
    if not rel.startswith("results/") or not rel.endswith((".csv", ".json")):
        return False
    return not any(fnmatch(rel, pat) for pat in SKIP)


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def committed_paths() -> set[str]:
    out = git("ls-tree", "-r", "--name-only", "HEAD", "--", "results").decode("utf-8")
    return {p for p in out.splitlines() if wanted(p)}


def working_paths() -> set[str]:
    return {p.relative_to(ROOT).as_posix() for p in (ROOT / "results").rglob("*")
            if p.is_file() and wanted(p.relative_to(ROOT).as_posix())}


def num(x: str):
    try:
        return float(x)
    except ValueError:
        return None


def close(a, b, tol: float) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b or abs(a - b) <= tol
    return a == b


def diff_csv(old: str, new: str, tol: float) -> list[str]:
    ra, rb = list(csv.reader(io.StringIO(old))), list(csv.reader(io.StringIO(new)))
    if not ra or not rb or ra[0] != rb[0]:
        return [f"header differs: {ra[:1]} -> {rb[:1]}"]
    if len(ra) != len(rb):
        return [f"row count {len(ra) - 1} -> {len(rb) - 1}"]
    out = []
    for i, (a, b) in enumerate(zip(ra[1:], rb[1:]), start=1):
        for col, x, y in zip(ra[0], a, b):
            fx, fy = num(x), num(y)
            same = close(fx, fy, tol) if fx is not None and fy is not None else x == y
            if not same:
                out.append(f"row {i}, {col}: {x} -> {y}")
    return out


def diff_json(a, b, tol: float, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k}: key only in {'committed' if k in a else 'new'}"
               for k in sorted(a.keys() ^ b.keys())]
        for k in sorted(a.keys() & b.keys()):
            out += diff_json(a[k], b[k], tol, f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} -> {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff_json(x, y, tol,
                                                                          f"{path}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if close(float(a), float(b), tol) else [f"{path}: {a} -> {b}"]
    return [] if a == b else [f"{path}: {a!r} -> {b!r}"]


def diff_file(rel: str, tol: float) -> list[str]:
    old = git("show", f"HEAD:{rel}").decode("utf-8")
    new = (ROOT / rel).read_bytes().decode("utf-8")
    if rel.endswith(".csv"):
        return diff_csv(old, new, tol)
    if rel.endswith(".json"):
        return diff_json(json.loads(old), json.loads(new), tol)
    a, b = old.splitlines(), new.splitlines()
    return [ln for ln in difflib.unified_diff(a, b, "committed", "new", lineterm="", n=0)
            if not ln.startswith(("---", "+++", "@@"))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--clean", action="store_true",
                    help="delete the compared files, so a table the rebuild skips shows as MISSING")
    a = ap.parse_args()
    if a.clean:
        gone = working_paths()
        for rel in gone:
            (ROOT / rel).unlink()
        print(f"deleted {len(gone)} generated files; now run scripts/reproduce_tables.sh")
        return 0
    old, new = committed_paths(), working_paths()
    problems: dict[str, list[str]] = {}
    for rel in sorted(old - new):
        problems[rel] = ["MISSING: committed but not regenerated"]
    for rel in sorted(new - old):
        problems[rel] = ["EXTRA: regenerated but not committed"]
    for rel in sorted(old & new):
        d = diff_file(rel, a.tol)
        if d:
            problems[rel] = d
    print(f"compared {len(old & new)} files against HEAD (tol {a.tol:g})")
    for rel, lines in problems.items():
        print(f"\nFAIL {rel}")
        for ln in lines[:8]:
            print(f"    {ln}")
        if len(lines) > 8:
            print(f"    ... and {len(lines) - 8} more")
    if problems:
        print(f"\n{len(problems)} file(s) differ from the committed results")
        return 1
    print("all results match the committed ones")
    return 0


if __name__ == "__main__":
    sys.exit(main())
