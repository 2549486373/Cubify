"""Evaluate dumped CuTR predictions on CA-1M (class-agnostic, <=100 detections/frame).

Reports 3D AP/AR @ IoU 0.25/0.50 (paper Tables 2, 3), 2D AR @ IoU 0.50/0.75 vs. the rendered (visible)
GT 2D box (Table 9), and 3D AR25 by GT distance (Table 10). Every metric is also reported range-capped:
GT whose center lies 5 m or more from the camera (depth z) become ignore regions. The paper's numbers
match this variant (see RESULTS.md); it does not state the protocol.

Captures are evaluated in parallel processes; 95 % CIs come from an exact capture-level bootstrap.

  python -I repro/scripts/evaluate.py runs/rgbd_arkit --bootstrap 200 [--every-nth 2 --tag every2]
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
from cubify_repro.geometry import gravity_aligned_iou_3d, iou_2d  # noqa: E402
from cubify_repro.metrics import PooledDetections, bootstrap_weights, match_frame_ignore  # noqa: E402

# Paper Table 10: near 0-2 m, medium 2-4 m, far 4-5 m. 7.6 % of released val boxes lie beyond 5 m in depth (9.6 % by
# Euclidean distance; up to ~10 m),
# so they get their own bucket instead of being folded into "far".
DIST_BUCKETS = {"near_0-2m": (0.0, 2.0), "medium_2-4m": (2.0, 4.0), "far_4-5m": (4.0, 5.0), "beyond_5m": (5.0, np.inf)}
MAX_RANGE = 5.0
# metric families: name -> (IoU kind, thresholds, range-capped?)
FAMILIES = {
    "3d": ("3d", (0.25, 0.50), False),
    "3d_cap5m": ("3d", (0.25, 0.50), True),
    "2d": ("2d_rend", (0.50, 0.75), False),
    "2d_cap5m": ("2d_rend", (0.50, 0.75), True),
    "2d_proj": ("2d_proj", (0.50, 0.75), False),  # alternative 2D GT: box of the projected 3D box
}


def iter_frames(npz_path, every_nth=1):
    """Frame i of a run made with --every-nth 1 is the i-th non-empty frame of the capture, so
    i % n == 0 selects exactly the frames a run with --every-nth n processed."""
    d = np.load(npz_path, allow_pickle=False)
    po, go = d["pred_offsets"], d["gt_offsets"]
    for i in range(0, len(d["timestamps"]), every_nth):
        ps, pe, gs, ge = po[i], po[i + 1], go[i], go[i + 1]
        yield dict(
            pred=dict(scores=d["pred_scores"][ps:pe], classes=d["pred_classes"][ps:pe], boxes_2d=d["pred_boxes_2d"][ps:pe],
                      center=d["pred_center"][ps:pe], sizes=d["pred_sizes"][ps:pe], R=d["pred_R"][ps:pe]),
            gt=dict(center=d["gt_position"][gs:ge], sizes=d["gt_scale"][gs:ge], R=d["gt_R"][gs:ge],
                    box_2d_rend=d["gt_box_2d_rend"][gs:ge], box_2d_proj=d["gt_box_2d_proj"][gs:ge]),
            T_gravity=d["T_gravity"][i], image_size=d["image_size"][i], model_image_size=d["model_image_size"][i])


def evaluate_capture(path, every_nth, max_dets):
    """Match one capture's frames. Returns per-family (scores, tp, num_gt) per threshold + counters."""
    torch.set_num_threads(1)
    out = {f: {t: ([], [], 0) for t in ths} for f, (_, ths, _) in FAMILIES.items()}
    hits = {m: {k: 0 for k in DIST_BUCKETS} for m in ("depth_z", "euclidean")}
    tot = {m: {k: 0 for k in DIST_BUCKETS} for m in ("depth_z", "euclidean")}
    labels, n_frames, n_pred = {}, 0, 0
    for fr in iter_frames(path, every_nth):
        p, g = fr["pred"], fr["gt"]
        for c, n in zip(*np.unique(p["classes"], return_counts=True)):
            labels[int(c)] = labels.get(int(c), 0) + int(n)
        idx = np.argsort(-p["scores"], kind="stable")[:max_dets]
        scores = p["scores"][idx]
        n_pred += len(idx)
        ious = {"3d": gravity_aligned_iou_3d(
            torch.as_tensor(p["center"][idx]), torch.as_tensor(p["sizes"][idx]), torch.as_tensor(p["R"][idx]),
            torch.as_tensor(g["center"]), torch.as_tensor(g["sizes"]), torch.as_tensor(g["R"]),
            torch.as_tensor(fr["T_gravity"])).numpy()}
        # predicted 2D boxes live in the model's input resolution -> map back to native
        sx = fr["image_size"][0] / fr["model_image_size"][0]
        sy = fr["image_size"][1] / fr["model_image_size"][1]
        b2d = torch.as_tensor(p["boxes_2d"][idx] * np.array([sx, sy, sx, sy], dtype=np.float32), dtype=torch.float64)
        for k in ("2d_rend", "2d_proj"):
            ious[k] = iou_2d(b2d, torch.as_tensor(g["box_" + k], dtype=torch.float64)).numpy()
        z = g["center"][:, 2]
        no_ignore = np.zeros(len(z), dtype=bool)
        for fam, (kind, ths, capped) in FAMILIES.items():
            ignore = z >= MAX_RANGE if capped else no_ignore
            for t in ths:
                tp, keep, gm = match_frame_ignore(scores, ious[kind], t, ignore)
                sc, tps, ng = out[fam][t]
                sc.append(scores[keep]); tps.append(tp[keep])
                out[fam][t] = (sc, tps, ng + int((~ignore).sum()))
                if fam == "3d" and t == 0.25:
                    for mode, dist in (("depth_z", z), ("euclidean", np.linalg.norm(g["center"], axis=1))):
                        for k, (lo, hi) in DIST_BUCKETS.items():
                            m = (dist >= lo) & (dist < hi)
                            hits[mode][k] += int(gm[m].sum())
                            tot[mode][k] += int(m.sum())
        n_frames += 1
    for fam in out:
        for t, (sc, tps, ng) in out[fam].items():
            out[fam][t] = (np.concatenate(sc).astype(np.float32) if sc else np.zeros(0, np.float32),
                           np.concatenate(tps) if tps else np.zeros(0, bool), ng)
    return dict(name=Path(path).stem, matches=out, hits=hits, tot=tot, labels=labels, frames=n_frames, n_pred=n_pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--include-partial", action="store_true")
    ap.add_argument("--max-dets", type=int, default=100)
    ap.add_argument("--tag", default=None, help="suffix for the output files")
    ap.add_argument("--every-nth", type=int, default=1, help="subsample frames of a full run (to compare with --every-nth runs)")
    ap.add_argument("--videos-from", default=None, help="only evaluate captures that also exist in this run dir")
    ap.add_argument("--bootstrap", type=int, default=0, help="capture-level bootstrap resamples for 95%% CIs")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.run_dir, "preds", "*.npz")))
    if not args.include_partial:
        files = [f for f in files if not f.endswith("_partial.npz")]
    if args.videos_from:
        other = {Path(f).name for f in glob.glob(os.path.join(args.videos_from, "preds", "*.npz"))}
        files = [f for f in files if Path(f).name in other]
    assert files, "no prediction files found"

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        caps = list(ex.map(evaluate_capture, files, [args.every_nth] * len(files), [args.max_dets] * len(files)))

    pooled = {fam: {t: PooledDetections([c["matches"][fam][t] for c in caps]) for t in ths}
              for fam, (_, ths, _) in FAMILIES.items()}
    metrics = {}
    for fam, d in pooled.items():
        metrics[fam] = {}
        for t, pdet in d.items():
            ap_, ar_ = pdet.compute()
            metrics[fam][f"AP{int(t * 100)}"], metrics[fam][f"AR{int(t * 100)}"] = ap_, ar_
        metrics[fam]["num_gt"] = int(next(iter(d.values())).num_gt.sum())
    ci = {}
    if args.bootstrap:
        W = bootstrap_weights(len(caps), args.bootstrap, seed=0)
        for fam, d in pooled.items():
            ci[fam] = {}
            for t, pdet in d.items():
                s = np.array([pdet.compute(w) for w in W])
                for j, m in enumerate(("AP", "AR")):
                    ci[fam][f"{m}{int(t * 100)}"] = [float(np.percentile(s[:, j], 2.5)), float(np.percentile(s[:, j], 97.5))]

    hits = {m: {k: sum(c["hits"][m][k] for c in caps) for k in DIST_BUCKETS} for m in ("depth_z", "euclidean")}
    tot = {m: {k: sum(c["tot"][m][k] for c in caps) for k in DIST_BUCKETS} for m in ("depth_z", "euclidean")}
    labels = {}
    for c in caps:
        for k, v in c["labels"].items():
            labels[k] = labels.get(k, 0) + v
    res = {
        "run": args.run_dir, "every_nth": args.every_nth, "files": len(files), "frames": sum(c["frames"] for c in caps),
        "num_gt": metrics["3d"]["num_gt"], "num_det": sum(c["n_pred"] for c in caps), "pred_label_histogram": labels,
        "range_cap_note": f"*_cap5m: GT with center depth z >= {MAX_RANGE} m are ignore regions (matched detections dropped, not counted in recall)",
        **metrics,
        "ci95_capture_bootstrap": ci, "bootstrap": args.bootstrap,
        "3d_AR25_by_distance": {m: {k: 100 * hits[m][k] / max(1, tot[m][k]) for k in DIST_BUCKETS} for m in hits},
        "gt_by_distance": tot,
    }
    suffix = ("_" + args.tag) if args.tag else ""
    (Path(args.run_dir) / f"metrics{suffix}.json").write_text(json.dumps(res, indent=2))
    # per-capture matches, for paired bootstrap comparisons between runs (cubify_repro/compare.py)
    pc = {"captures": np.array([c["name"] for c in caps])}
    for fam, (_, ths, _) in FAMILIES.items():
        for t in ths:
            k = f"{fam}_{int(t * 100)}"
            parts = [c["matches"][fam][t] for c in caps]
            pc[f"{k}_scores"] = np.concatenate([q[0] for q in parts])
            pc[f"{k}_tps"] = np.concatenate([q[1] for q in parts])
            pc[f"{k}_offsets"] = np.cumsum([0] + [len(q[0]) for q in parts])
            pc[f"{k}_num_gt"] = np.array([q[2] for q in parts])
    np.savez(Path(args.run_dir) / f"per_capture{suffix}.npz", **pc)
    print(json.dumps({k: v for k, v in res.items() if k not in ("pred_label_histogram",)}, indent=2))


if __name__ == "__main__":
    main()
