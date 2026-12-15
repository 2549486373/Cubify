"""Which keep/drop rule explains the released per-frame box selection (paper step 7)?

The paper (Supp. 7.2) only says boxes are removed if they "have had too significant of a cut relative to
the original box". This script dumps per-candidate features (every world box that projects into the
frame) and whether Apple kept it, then compares rule families fit on calibration captures and scored
on held-out captures, plus a gradient-boosted classifier as an upper bound for these features.

  python -I repro/scripts/analyze_selection.py dump --tars <tars> --out runs/labels/sel_feats_960.npz
  python -I repro/scripts/analyze_selection.py fit --feats runs/labels/sel_feats_960.npz --splits runs/labels/splits.txt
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
from cubify_repro.render_gt import LabelConfig, generate_frame_labels, labeled_ids_in_capture, load_capture  # noqa: E402

DEV = torch.device("cuda")
FEATURES = ["f_frac", "v_frac", "pix_vis", "log_n_hit", "log_n_vis", "depth", "log_volume", "max_size"]


def dump(args):
    cfg = LabelConfig(margin=args.margin, depth_tol=args.tol, cut="uncut")
    rows = {k: [] for k in ["vid", "in_rel", "ever", "id"] + FEATURES}
    missing = 0
    for tar in args.tars:
        vid = int(Path(tar).stem.split("-")[-1])
        frames, world = load_capture(tar, every_nth=args.every_nth)
        world_t = tuple(torch.tensor([w[k] for w in world], dtype=torch.float32, device=DEV) for k in ("position", "scale", "R"))
        ever = labeled_ids_in_capture(tar)
        for fr in frames.values():
            rel = {b["id"] for b in fr["wide/instances.json"]}
            if not rel:
                continue
            g = generate_frame_labels(fr, world, world_t, cfg, long_side=args.long_side)
            missing += len(rel - set(g["ids"]))
            n = len(g["ids"])
            n_hit = g["n_hit"].cpu().numpy()
            pix_vis = g["pix_vis"].cpu().numpy()
            sizes = g["sizes"].cpu().numpy()
            rows["vid"].append(np.full(n, vid))
            rows["in_rel"].append(np.array([i in rel for i in g["ids"]]))
            rows["ever"].append(np.array([i in ever for i in g["ids"]]))
            rows["id"].append(np.array([str(i) for i in g["ids"]]))
            rows["f_frac"].append(g["f_frac"].cpu().numpy())
            rows["v_frac"].append(g["v_frac"].cpu().numpy())
            rows["pix_vis"].append(pix_vis)
            rows["log_n_hit"].append(np.log10(np.maximum(n_hit, 1)))
            rows["log_n_vis"].append(np.log10(np.maximum(n_hit * pix_vis, 1)))
            rows["depth"].append(g["center"][:, 2].cpu().numpy())
            rows["log_volume"].append(np.log10(np.maximum(sizes.prod(-1), 1e-9)))
            rows["max_size"].append(sizes.max(-1))
        print(f"{vid}: {sum(len(v) for v in rows['vid'])} candidates", flush=True)
    out = {k: np.concatenate(v) for k, v in rows.items()}
    out["released_not_candidate"] = np.array(missing)
    np.savez(args.out, **out)
    print(f"released boxes that are not candidates (absent from world file or no visible pixel): {missing}")


def prf(pred, y):
    tp = (pred & y).sum(); fp = (pred & ~y).sum(); fn = (~pred & y).sum()
    return dict(precision=float(tp / max(1, tp + fp)), recall=float(tp / max(1, tp + fn)),
                f1=float(2 * tp / max(1, 2 * tp + fp + fn)))


VIS_FEATURES = ["f_frac", "v_frac", "pix_vis", "log_n_hit", "log_n_vis"]  # no object-identifying size/depth


def fit_families(d, y, calib, val, tag):
    grid = np.round(np.linspace(0.0, 0.95, 20), 3)
    pix_grid = np.round(np.linspace(1.0, 4.0, 13), 2)  # log10 visible pixels at 1920x1440
    families = {
        "v_frac (paper wording: cut volume / original)": (["v_frac"], [grid]),
        "f_frac": (["f_frac"], [grid]),
        "pix_vis": (["pix_vis"], [grid]),
        "f_frac & pix_vis (fit_label_pipeline rule)": (["f_frac", "pix_vis"], [grid, grid]),
        "f_frac & v_frac": (["f_frac", "v_frac"], [grid, grid]),
        "v_frac & pix_vis": (["v_frac", "pix_vis"], [grid, grid]),
        "f_frac & pix_vis & visible px": (["f_frac", "pix_vis", "log_n_vis"], [grid, grid, pix_grid]),
        "v_frac & visible px": (["v_frac", "log_n_vis"], [grid, pix_grid]),
    }
    res = {"candidates": dict(calib=int(calib.sum()), val=int(val.sum()), kept_fraction=float(y[calib | val].mean()))}
    print(f"--- {tag}: {res['candidates']}")
    for name, (feats, grids) in families.items():
        best = None
        for thr in itertools.product(*grids):
            pred = np.ones_like(y)
            for f, t in zip(feats, thr):
                pred &= d[f] >= t
            sc = prf(pred[calib], y[calib])
            if best is None or sc["f1"] > best[0]["f1"]:
                best = (sc, thr, pred)
        res[name] = dict(thresholds=dict(zip(feats, map(float, best[1]))), calib=best[0], val=prf(best[2][val], y[val]))
        print(f"{name:48s} thr={tuple(float(t) for t in best[1])}  calib F1={best[0]['f1']:.3f}  val F1={res[name]['val']['f1']:.3f}", flush=True)

    from sklearn.ensemble import HistGradientBoostingClassifier
    for name, feats in (("gradient boosting, visibility features", VIS_FEATURES), ("gradient boosting, all features", FEATURES)):
        X = np.stack([d[f] for f in feats], 1)
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=100,
                                             random_state=0).fit(X[calib], y[calib])
        pc, pv = clf.predict_proba(X[calib])[:, 1], clf.predict_proba(X[val])[:, 1]
        thr = max(np.linspace(0.05, 0.95, 19), key=lambda t: prf(pc >= t, y[calib])["f1"])
        res[name] = dict(features=feats, threshold=float(thr), calib=prf(pc >= thr, y[calib]), val=prf(pv >= thr, y[val]))
        print(f"{name:48s} calib F1={res[name]['calib']['f1']:.3f}  val F1={res[name]['val']['f1']:.3f}", flush=True)
    return res


def fit(args):
    d = dict(np.load(args.feats))
    lines = Path(args.splits).read_text().splitlines()
    cut = next(i for i, l in enumerate(lines) if "held-out" in l)
    vids = lambda ls: {int(Path(l).stem.split("-")[-1]) for l in ls if l.startswith("data")}
    calib, val = np.isin(d["vid"], list(vids(lines[:cut]))), np.isin(d["vid"], list(vids(lines[cut:])))
    y = d["in_rel"].astype(bool)
    out = {"released_not_candidate": int(d["released_not_candidate"])}
    out["all_candidates"] = fit_families(d, y, calib, val, "all candidates")
    if "ever" in d:
        ever = d["ever"].astype(bool)
        full = (d["f_frac"] > 0.95) & (d["pix_vis"] > 0.9)
        out["labeled_anywhere"] = dict(
            candidates_never_labeled_in_capture=float((~ever).mean()),
            apple_drops_that_are_never_labeled_ids=float((~ever[~y]).mean()),
            fully_visible_kept_all=float(y[full].mean()),
            fully_visible_kept_if_labeled_anywhere=float(y[full & ever].mean()),
            fully_visible_never_labeled_share=float((~ever[full]).mean()),
        )
        print("--- per-capture annotation set:", json.dumps(out["labeled_anywhere"]))
        out["restricted_to_ids_labeled_anywhere"] = fit_families(d, y, calib & ever, val & ever, "ids labeled in some frame of the capture")
    Path(args.out).write_text(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("dump")
    a.add_argument("--tars", nargs="+", required=True)
    a.add_argument("--every-nth", type=int, default=15)
    a.add_argument("--long-side", type=int, default=960)
    a.add_argument("--margin", type=float, default=0.0)
    a.add_argument("--tol", type=float, default=0.05)
    a.add_argument("--out", required=True)
    b = sub.add_parser("fit")
    b.add_argument("--feats", required=True)
    b.add_argument("--splits", default="runs/labels/splits.txt")
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    dump(args) if args.cmd == "dump" else fit(args)


if __name__ == "__main__":
    main()
