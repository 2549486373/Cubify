#!/usr/bin/env bash
# Score every finished run and rebuild the tables. Run from the project root.
# A run is scored only if its predictions are complete (107 captures, or as given) and not yet scored.
set -u
PY="${PYTHON:-python} -I"
N_CAPTURES=${N_CAPTURES:-107}

complete() { [ "$(ls runs/$1/preds/*.npz 2>/dev/null | grep -vc _partial)" -ge "$N_CAPTURES" ]; }

if complete rgbd_arkit; then
  [ -f runs/rgbd_arkit/metrics.json ] || $PY repro/scripts/evaluate.py runs/rgbd_arkit --bootstrap 200 > runs/rgbd_arkit/eval.log 2>&1
  [ -f runs/rgbd_arkit/metrics_every2.json ] || $PY repro/scripts/evaluate.py runs/rgbd_arkit --every-nth 2 --tag every2 --bootstrap 200 > runs/rgbd_arkit/eval_every2.log 2>&1
fi
for r in rgb rgbd_faro rgbd_rgb512 rgbd_rgb256; do
  if complete $r && [ ! -f runs/$r/metrics.json ]; then
    $PY repro/scripts/evaluate.py runs/$r --bootstrap 200 > runs/$r/eval.log 2>&1
  fi
done
$PY repro/scripts/make_tables.py > /dev/null && echo "tables -> repro/RESULTS_TABLES.md"
