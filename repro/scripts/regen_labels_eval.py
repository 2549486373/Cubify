"""End-to-end check of the re-implemented per-frame GT pipeline on held-out captures.

1) Regenerate per-frame labels from world boxes + pose + FARO depth with a fitted config.
2) Label agreement vs released labels: id precision/recall, 3D IoU of shared ids, 2D IoU of box_2d_rend.
3) Downstream: score the SAME CuTR predictions (from a run dir) against released vs regenerated
   labels on the same frames -> how much the metric depends on our reconstruction. Two more label
   sets separate the error sources:
     "regenerated_capture_ids": our rule, applied only to ids Apple labels in SOME frame of the
        capture (i.e. the capture's annotation set is given, the per-frame keep/drop is ours);
     "regenerated_oracle_selection": our boxes for exactly the ids Apple kept in this frame
        (only box geometry differs).

  python -I repro/scripts/regen_labels_eval.py --config runs/labels/fit_v1.json --run runs/rgbd_arkit \
      --tars <held-out tars> --every-nth 10 --out runs/labels/regen_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubify_repro.geometry import gravity_aligned_iou_3d, iou_2d  # noqa: E402
from cubify_repro.metrics import APAccumulator, match_frame  # noqa: E402
from cubify_repro.render_gt import LabelConfig, generate_frame_labels, labeled_ids_in_capture, load_capture  # noqa: E402

DEV = torch.device("cuda")


def load_preds(run_dir, vid):
    p = Path(run_dir) / "preds" / f"{vid}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    by_ts = {}
    po = d["pred_offsets"]
    for i, ts in enumerate(d["timestamps"]):
        a, b = po[i], po[i + 1]
        by_ts[int(round(ts * 1e6))] = dict(scores=d["pred_scores"][a:b], center=d["pred_center"][a:b],
                                           sizes=d["pred_sizes"][a:b], R=d["pred_R"][a:b])
    return by_ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="fit json; the best val-F1 entry is used unless --pick is given")
    ap.add_argument("--pick", type=int, default=None)
    ap.add_argument("--cut", default="frustum+occl", choices=["uncut", "frustum", "frustum+occl"])
    ap.add_argument("--run", default="runs/rgbd_arkit")
    ap.add_argument("--tars", nargs="+", required=True)
    ap.add_argument("--every-nth", type=int, default=10)
    ap.add_argument("--long-side", type=int, default=None, help="render canvas long side (default: the fit's base_width)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    fit = json.loads(Path(args.config).read_text())
    results = fit["results"]
    pick = args.pick if args.pick is not None else int(np.argmax([r["val_selection"]["f1"] for r in results]))
    best = results[pick]
    cfg = LabelConfig(margin=best["margin"], depth_tol=best["tol"], cut=args.cut,
                      min_frustum_vol_frac=best["rule"]["min_frustum_vol_frac"],
                      min_visible_pixel_frac=best["rule"]["min_visible_pixel_frac"])
    long_side = args.long_side or fit.get("base_width", 1920)
    # generate every candidate once (no keep/drop), then apply the fitted rule here
    cfg_all = LabelConfig(margin=cfg.margin, depth_tol=cfg.depth_tol, cut=cfg.cut)
    print("config:", cfg, "long side:", long_side, flush=True)
    sources = ("released", "regenerated", "regenerated_capture_ids", "regenerated_oracle_selection")

    agree = dict(tp=0, fp=0, fn=0, iou3d=[], iou2d=[])
    acc = {src: {t: APAccumulator() for t in (0.25, 0.5)} for src in sources}
    n_boxes = {src: 0 for src in sources}
    n_frames = 0
    for tar in args.tars:
        vid = int(Path(tar).stem.split("-")[-1])
        preds = load_preds(args.run, vid)
        frames, world = load_capture(tar, every_nth=args.every_nth)
        world_t = tuple(torch.tensor([w[k] for w in world], dtype=torch.float32, device=DEV) for k in ("position", "scale", "R"))
        capture_ids = labeled_ids_in_capture(tar)
        for ts, fr in frames.items():
            rel = fr["wide/instances.json"]
            if not rel:
                continue
            ga = generate_frame_labels(fr, world, world_t, cfg_all, long_side=long_side)
            rel_ids = [b["id"] for b in rel]
            rule = ((ga["f_frac"] >= cfg.min_frustum_vol_frac) & (ga["pix_vis"] >= cfg.min_visible_pixel_frac)).cpu().numpy()
            oracle = np.array([i in set(rel_ids) for i in ga["ids"]], dtype=bool)
            sub = lambda m: (torch.as_tensor(np.where(m)[0], device=DEV, dtype=torch.long))
            g = dict(ids=[i for i, k in zip(ga["ids"], rule) if k], Tg=ga["Tg"],
                     **{k: ga[k][sub(rule)] for k in ("center", "sizes", "R", "box_2d_rend")})
            go = {k: ga[k][sub(oracle)] for k in ("center", "sizes", "R")}
            in_cap = rule & np.array([i in capture_ids for i in ga["ids"]], dtype=bool)
            gcap = {k: ga[k][sub(in_cap)] for k in ("center", "sizes", "R")}
            shared = [i for i in g["ids"] if i in set(rel_ids)]
            agree["tp"] += len(shared)
            agree["fp"] += len(g["ids"]) - len(shared)
            agree["fn"] += len(rel_ids) - len(shared)
            if shared:
                gi = torch.tensor([g["ids"].index(i) for i in shared], device=DEV)
                rb = [rel[rel_ids.index(i)] for i in shared]
                rc = torch.tensor([b["position"] for b in rb], device=DEV)
                rs = torch.tensor([b["scale"] for b in rb], device=DEV)
                rR = torch.tensor([b["R"] for b in rb], device=DEV)
                agree["iou3d"].append(gravity_aligned_iou_3d(g["center"][gi], g["sizes"][gi], g["R"][gi], rc, rs, rR, g["Tg"]).diagonal().cpu().numpy())
                agree["iou2d"].append(iou_2d(g["box_2d_rend"][gi].double().cpu(), torch.tensor([b["box_2d_rend"] for b in rb], dtype=torch.float64)).diagonal().numpy())
            p = None if preds is None else preds.get(int(round(int(ts) / 1000)))  # ns -> µs, same rounding as load_preds
            if p is None:
                continue
            n_frames += 1
            pc, ps, pR = (torch.tensor(p[k], device=DEV) for k in ("center", "sizes", "R"))
            gts = {
                "released": (torch.tensor([b["position"] for b in rel], device=DEV), torch.tensor([b["scale"] for b in rel], device=DEV),
                             torch.tensor([b["R"] for b in rel], device=DEV)),
                "regenerated": (g["center"], g["sizes"], g["R"]),
                "regenerated_capture_ids": (gcap["center"], gcap["sizes"], gcap["R"]),
                "regenerated_oracle_selection": (go["center"], go["sizes"], go["R"]),
            }
            for src, (gc, gs, gR) in gts.items():
                n_boxes[src] += len(gc)
                ious = gravity_aligned_iou_3d(pc, ps, pR, gc, gs, gR, g["Tg"]).cpu().numpy()
                for t, a in acc[src].items():
                    tp, _ = match_frame(p["scores"], ious, t)
                    a.add(p["scores"], tp, len(gc))
        print(f"{vid}: done ({n_frames} scored frames so far)", flush=True)

    i3, i2 = np.concatenate(agree["iou3d"]), np.concatenate(agree["iou2d"])
    out = dict(
        config=cfg.__dict__, long_side=long_side, tars=args.tars, every_nth=args.every_nth,
        id_agreement=dict(precision=agree["tp"] / max(1, agree["tp"] + agree["fp"]), recall=agree["tp"] / max(1, agree["tp"] + agree["fn"]),
                          released_boxes=agree["tp"] + agree["fn"], regenerated_boxes=agree["tp"] + agree["fp"]),
        box3d_iou_shared=dict(mean=float(i3.mean()), median=float(np.median(i3)), gt_0p5=float((i3 > 0.5).mean()), gt_0p9=float((i3 > 0.9).mean())),
        box2d_iou_shared=dict(mean=float(np.nanmean(i2)), median=float(np.nanmedian(i2)), gt_0p9=float(np.nanmean(i2 > 0.9))),
        downstream_frames=n_frames, downstream_gt_boxes=n_boxes,
        downstream={src: {f"{m}{int(t * 100)}": 100 * r[m] for t, a in d.items() for r in [a.compute()] for m in ("AP", "AR")} for src, d in acc.items()},
    )
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
