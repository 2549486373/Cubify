#!/usr/bin/env bash
# Remaining inference runs, executed back-to-back after runs/rgbd_arkit. Resumable: finished
# captures are skipped. Run from the project root:  bash repro/scripts/run_queue.sh
set -u
PY=${PYTHON:-python}
run() {  # name, args...
  local name=$1; shift
  echo "=== $(date '+%F %T') start $name" >> runs/queue.log
  "$PY" -I -u repro/scripts/run_inference.py --out "runs/$name" --workers 6 "$@" 2>&1 \
    | grep --line-buffered -v -i "warn\|_VF.meshgrid" >> "runs/$name.log"
  echo "=== $(date '+%F %T') end $name (exit ${PIPESTATUS[0]})" >> runs/queue.log
}
run rgb          --model models/cutr_rgb.pth                                   # Table 2, RGB only (all frames)
run rgbd_faro    --model models/cutr_rgbd.pth --depth-source gt --every-nth 2  # Table 3, FARO depth 512x384
run rgbd_rgb512  --model models/cutr_rgbd.pth --rgb-scale 0.5 --every-nth 2 # Table 9/10
run rgbd_rgb256  --model models/cutr_rgbd.pth --rgb-scale 0.25 --every-nth 2 # Table 9/10
echo "=== $(date '+%F %T') QUEUE DONE" >> runs/queue.log
