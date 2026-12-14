#!/usr/bin/env bash
# Rebuild every table and figure in results/ from the committed score stores (CPU only).
# Used by CI (.github/workflows/ci.yml) and locally:  bash scripts/reproduce_tables.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}

keys=$(ls results/scores | grep -v holdout | tr '\n' ' ')
hold=$(ls results/scores | grep holdout | tr '\n' ' ')
$PY scripts/analyze.py eval $keys          # main + ablation keys first (they write calib/)
$PY scripts/analyze.py eval $hold          # holdout keys reuse the main calibrations
$PY scripts/analyze.py metadata
for m in zero echo random_init; do
  $PY scripts/analyze.py compare manifold-clip_iid_s8_empty__raw__sub30 \
                                 manifold-clip_iid_s8_empty_${m}__raw__sub30
done
$PY scripts/analyze.py compare manifold-clip_iid_s8_blip_shared__raw rigid-dinov2-large_lam0.05__raw
$PY scripts/analyze.py compare manifold-clip_iid_s8_blip_shared__raw__holdout \
                               rigid-dinov2-large_lam0.05__raw__holdout
$PY scripts/analyze.py holdout-strata
$PY scripts/analyze.py variance manifold-clip_iid_s32_empty_shared__raw__sub15 \
                                manifold-clip_antithetic_s32_empty_shared__raw__sub15
$PY scripts/analyze.py fusion manifold-clip_iid_s8_blip_shared__raw trained-probe-all8-1k__jpeg96
$PY scripts/mechanism.py
$PY scripts/analyze.py summary
$PY scripts/make_figures.py
$PY scripts/verify_theory.py
$PY scripts/run_audit_scorecard.py
echo "tables and figures rebuilt in results/"
