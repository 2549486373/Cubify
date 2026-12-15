"""Fit the unspecified parts of the per-frame GT pipeline against released CA-1M labels.

Variants: frustum margin (the released cuts are looser than the exact image frustum), whether
the frustum/occlusion cuts are applied, occlusion tolerance. For each variant we report
  * box agreement: 3D IoU between our box and the released box (ids present in both),
  * selection agreement: best keep/drop rule (2 thresholds: in-frustum volume fraction and
    visible-pixel fraction), fit on calibration captures, scored on held-out captures.

  python -I repro/scripts/fit_label_pipeline.py --calib <tars...> --val <tars...> --out runs/labels/fit.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubify_repro.geometry import gravity_aligned_iou_3d  # noqa: E402
from cubify_repro.render_gt import (RenderParams, box_corners, cut_box, gravity_enclose,  # noqa: E402
                                    load_capture, native_canvas, render_boxes, resample_depth)

DEV = torch.device("cuda")


def frame_features(fr, world_t, ids, margin, tol, base_w):
    cw, sw, Rw = world_t
    RT = torch.tensor(fr["gt/RT.json"], dtype=torch.float32, device=DEV)
    Rwc, t = RT[:3, :3], RT[:3, 3]
    Tg = torch.tensor(fr["wide/T_gravity.json"], dtype=torch.float32, device=DEV)
    c, s, R = gravity_enclose((cw - t) @ Rwc, sw, Rwc.T[None] @ Rw, Tg)
    W, H, K, _, _ = native_canvas(fr, long_side=base_w, margin=margin)
    K = K.to(DEV)
    depth = resample_depth(torch.tensor(fr["gt/depth.png"], device=DEV),
                           torch.tensor(fr["gt/depth/K.json"], dtype=torch.float32, device=DEV), K, W, H)
    front = (box_corners(c, s, R)[..., 2] > 1e-3).any(-1)
    idx = torch.where(front)[0]
    r_occ = render_boxes(c[idx], s[idx], R[idx], K, depth, RenderParams(width=W, height=H, depth_tol=tol, chunk=8))
    hit = r_occ["n_hit"] > 0
    sel = idx[hit]
    h = torch.where(hit)[0]
    vol = s[sel].prod(-1).clamp_min(1e-12)
    cf, sf, Rf = cut_box(c[sel], s[sel], R[sel], r_occ["f_lo"][h], r_occ["f_hi"][h])
    cv, sv, Rv = cut_box(c[sel], s[sel], R[sel], r_occ["v_lo"][h], r_occ["v_hi"][h])
    return dict(
        ids=[ids[i] for i in sel.tolist()], Tg=Tg,
        boxes={"uncut": (c[sel], s[sel], R[sel]), "frustum": (cf, sf, Rf), "frustum+occl": (torch.nan_to_num(cv), torch.nan_to_num(sv), Rv)},
        f_frac=(sf.prod(-1) / vol).cpu().numpy(),
        v_frac=torch.nan_to_num(sv.prod(-1) / vol, nan=0.0).cpu().numpy(),
        pix_vis=(r_occ["n_vis"][h] / r_occ["n_hit"][h]).cpu().numpy(),
        n_vis=r_occ["n_vis"][h].cpu().numpy() * (1920.0 / base_w) ** 2,
    )


def collect(tars, margin, tol, every_nth, base_w):
    feats = {k: [] for k in ["in_rel", "f_frac", "v_frac", "pix_vis", "n_vis"]}
    ious = {k: [] for k in ["uncut", "frustum", "frustum+occl"]}
    for tar in tars:
        frames, world = load_capture(tar, every_nth=every_nth)
        ids = [w["id"] for w in world]
        world_t = tuple(torch.tensor([w[k] for w in world], dtype=torch.float32, device=DEV) for k in ("position", "scale", "R"))
        for fr in frames.values():
            rel = {b["id"]: b for b in fr["wide/instances.json"]}
            f = frame_features(fr, world_t, ids, margin, tol, base_w)
            in_rel = np.array([i in rel for i in f["ids"]])
            feats["in_rel"].append(in_rel)
            for k in ["f_frac", "v_frac", "pix_vis", "n_vis"]:
                feats[k].append(f[k])
            m = np.where(in_rel)[0]
            if len(m) == 0:
                continue
            rc = torch.tensor([rel[f["ids"][k]]["position"] for k in m], dtype=torch.float32, device=DEV)
            rs = torch.tensor([rel[f["ids"][k]]["scale"] for k in m], dtype=torch.float32, device=DEV)
            rR = torch.tensor([rel[f["ids"][k]]["R"] for k in m], dtype=torch.float32, device=DEV)
            mt = torch.tensor(m, device=DEV)
            for name, (c, s, R) in f["boxes"].items():
                iou = gravity_aligned_iou_3d(c[mt], s[mt], R[mt], rc, rs, rR, f["Tg"]).diagonal()
                ious[name].append(iou.cpu().numpy())
    return {k: np.concatenate(v) for k, v in feats.items()}, {k: np.concatenate(v) for k, v in ious.items()}


THR_F = np.round(np.linspace(0.0, 0.9, 19), 3)
THR_V = np.round(np.linspace(0.0, 0.9, 19), 3)


def fit_rule(F):
    best = None
    for tf, tv in itertools.product(THR_F, THR_V):
        pred = (F["f_frac"] >= tf) & (F["pix_vis"] >= tv)
        tp = (pred & F["in_rel"]).sum(); fp = (pred & ~F["in_rel"]).sum(); fn = (~pred & F["in_rel"]).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if best is None or f1 > best[0]:
            best = (f1, tf, tv)
    return best


def score_rule(F, tf, tv):
    pred = (F["f_frac"] >= tf) & (F["pix_vis"] >= tv)
    tp = (pred & F["in_rel"]).sum(); fp = (pred & ~F["in_rel"]).sum(); fn = (~pred & F["in_rel"]).sum()
    return dict(precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn),
                accuracy=float((pred == F["in_rel"]).mean()))


def summarize_iou(x):
    return dict(mean=float(np.mean(x)), median=float(np.median(x)), gt_0p5=float(np.mean(x > 0.5)),
                gt_0p9=float(np.mean(x > 0.9)), gt_0p99=float(np.mean(x > 0.99)), n=int(len(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    ap.add_argument("--tols", type=float, nargs="+", default=[0.05, 0.1])
    ap.add_argument("--every-nth", type=int, default=15)
    ap.add_argument("--base-width", type=int, default=960, help="long side of the render canvas (native: 1920)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    results = []
    for margin, tol in itertools.product(args.margins, args.tols):
        Fc, Ic = collect(args.calib, margin, tol, args.every_nth, args.base_width)
        Fv, Iv = collect(args.val, margin, tol, args.every_nth, args.base_width)
        f1, tf, tv = fit_rule(Fc)
        res = dict(margin=margin, tol=tol, rule=dict(min_frustum_vol_frac=float(tf), min_visible_pixel_frac=float(tv)),
                   calib_selection=score_rule(Fc, tf, tv), val_selection=score_rule(Fv, tf, tv),
                   val_box_iou={k: summarize_iou(v) for k, v in Iv.items()})
        results.append(res)
        print(json.dumps(dict(margin=margin, tol=tol, rule=res["rule"],
                              val_f1=round(res["val_selection"]["f1"], 3),
                              val_iou_mean={k: round(v["mean"], 3) for k, v in res["val_box_iou"].items()},
                              val_iou_gt0p9={k: round(v["gt_0p9"], 3) for k, v in res["val_box_iou"].items()})), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(calib=args.calib, val=args.val, every_nth=args.every_nth,
                                              base_width=args.base_width, results=results), indent=2))


if __name__ == "__main__":
    main()
