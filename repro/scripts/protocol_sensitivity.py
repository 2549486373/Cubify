"""How specific is the "GT <= 5 m" match to the paper? Re-score a run under alternative range protocols.

The paper does not state how far-away GT is handled. evaluate.py's capped variant (GT with camera depth
z >= 5 m become ignore regions) matches the paper's Table 2 within 0.4 points. This script checks whether
that match is specific: it re-scores the same predictions with
  * ignore regions at other cutoffs (depth z 4.0 ... 7.0 m, and no cutoff),
  * a Euclidean-distance cutoff at 5 m,
  * "remove": GT beyond 5 m deleted (detections on them become false positives),
  * "remove both": GT and predictions whose center is beyond 5 m deleted.
AR is identical under ignore and remove; AP tells them apart.

  python -I repro/scripts/protocol_sensitivity.py runs/rgbd_arkit runs/rgb --every-nth 4 --out runs/protocol_sensitivity.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cubify_repro.geometry import gravity_aligned_iou_3d  # noqa: E402
from cubify_repro.metrics import PooledDetections, match_frame, match_frame_ignore  # noqa: E402
from evaluate import iter_frames  # noqa: E402

CUTOFFS = (4.0, 4.5, 5.0, 5.5, 6.0, 7.0)
THRESHOLDS = (0.25, 0.50)


def variants():
    v = {f"ignore_z{c:g}m": ("ignore", "z", c) for c in CUTOFFS}
    v["all_gt"] = ("ignore", "z", np.inf)
    v["ignore_euclid5m"] = ("ignore", "euclid", 5.0)
    v["remove_gt_z5m"] = ("remove_gt", "z", 5.0)
    v["remove_both_z5m"] = ("remove_both", "z", 5.0)
    return v


def score_capture(path, every_nth, max_dets=100):
    torch.set_num_threads(1)
    V = variants()
    out = {name: {t: ([], [], 0) for t in THRESHOLDS} for name in V}
    for fr in iter_frames(path, every_nth):
        p, g = fr["pred"], fr["gt"]
        idx = np.argsort(-p["scores"], kind="stable")[:max_dets]
        scores, pc = p["scores"][idx], p["center"][idx]
        ious = gravity_aligned_iou_3d(
            torch.as_tensor(pc), torch.as_tensor(p["sizes"][idx]), torch.as_tensor(p["R"][idx]),
            torch.as_tensor(g["center"]), torch.as_tensor(g["sizes"]), torch.as_tensor(g["R"]),
            torch.as_tensor(fr["T_gravity"])).numpy()
        dist = {"z": g["center"][:, 2], "euclid": np.linalg.norm(g["center"], axis=1)}
        for name, (mode, metric, cut) in V.items():
            far = dist[metric] >= cut
            for t in THRESHOLDS:
                sc, tps, ng = out[name][t]
                if mode == "ignore":
                    tp, keep, _ = match_frame_ignore(scores, ious, t, far)
                    s, tp = scores[keep], tp[keep]
                else:
                    pk = pc[:, 2] < cut if mode == "remove_both" else np.ones(len(scores), bool)
                    s = scores[pk]
                    tp, _ = match_frame(s, ious[pk][:, ~far], t)
                sc.append(s); tps.append(tp)
                out[name][t] = (sc, tps, ng + int((~far).sum()))
    return {n: {t: (np.concatenate(sc), np.concatenate(tps), ng) for t, (sc, tps, ng) in d.items()} for n, d in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--every-nth", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="runs/protocol_sensitivity.json")
    args = ap.parse_args()
    res = {"every_nth": args.every_nth, "runs": {}}
    for run in args.runs:
        files = sorted(f for f in glob.glob(os.path.join(run, "preds", "*.npz")) if "_partial" not in f)
        with ProcessPoolExecutor(args.workers) as ex:
            caps = list(ex.map(score_capture, files, [args.every_nth] * len(files)))
        r = {}
        for name in variants():
            m = {}
            for t in THRESHOLDS:
                ap_, ar_ = PooledDetections([c[name][t] for c in caps]).compute()
                k = int(round(t * 100))
                m[f"AP{k}"], m[f"AR{k}"] = round(ap_, 2), round(ar_, 2)
            m["num_gt"] = sum(c[name][0.25][2] for c in caps)
            r[name] = m
            print(f"{Path(run).name:12s} {name:18s} " + " ".join(f"{k}={v}" for k, v in m.items()), flush=True)
        res["runs"][Path(run).name] = r
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
