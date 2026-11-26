#!/bin/bash
# Usage: run_final_analysis.sh SCRATCH_DIR   (SCRATCH_DIR holds knots_main/b/c/d/e/f.jsonl and knotsG.w*.jsonl)
S=$1
PY=${PY:-python}
FILES=$S/knots_main.jsonl,$S/knots_b.jsonl,$S/knots_c.jsonl,$S/knots_d.jsonl,$S/knots_e.jsonl,$S/knots_f.jsonl
for g in $S/knotsG.w*.jsonl; do FILES=$FILES,$g; done
HERE=$(dirname "$0")
# all knots (batches 0..5 + every G worker file)
$PY -I -u $HERE/analyze.py $FILES $S/an_all --boot 1000 --shuffles 10 > $S/an_all.log 2>&1
# unenriched generators only (uniform + reduced)
$PY -I -u $HERE/analyze.py $FILES $S/an_random --boot 1000 --shuffles 10 --only_mode uniform,reduced > $S/an_random.log 2>&1
# held-out for the post hoc (g) rule: batches generated after the rule was formulated (f and the G worker files = indices 5..)
IDX=5; for g in $S/knotsG.w*.jsonl; do IDX=$IDX,$((${IDX##*,}+1)); done
$PY -I -u $HERE/analyze.py $FILES $S/an_heldout --boot 1000 --shuffles 10 --only_batch $IDX > $S/an_heldout.log 2>&1
for d in an_all an_random an_heldout; do python3 $HERE/compact_tables.py $S/$d/results.json > $S/$d/compact.md; done
