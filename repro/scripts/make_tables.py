"""Collect metrics JSONs into paper-vs-reproduced tables (markdown + JSON).

  python -I repro/scripts/make_tables.py --runs-root runs --out repro/RESULTS_TABLES.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubify_repro.compare import paired_bootstrap  # noqa: E402

# Numbers quoted from arXiv:2412.04458v1 (the only version).
PAPER = {
    "table2_rgbd": {"AP25": 40.9, "AR25": 62.3, "AP50": 12.7, "AR50": 29.1},
    "table2_rgb": {"AP25": 13.5, "AR25": 35.4, "AP50": 2.4, "AR50": 12.9},
    "table3_rgbd_faro": {"AP25": 46.7, "AR25": 67.2, "AP50": 15.6, "AR50": 33.1},
    "table9": {
        "1024x768": {"2D AR50": 83.6, "2D AR75": 55.2, "3D AR25": 62.3, "3D AR50": 29.1},
        "512x384": {"2D AR50": 81.7, "2D AR75": 52.2, "3D AR25": 59.3, "3D AR50": 26.0},
        "256x192": {"2D AR50": 81.1, "2D AR75": 51.9, "3D AR25": 50.7, "3D AR50": 19.5},
    },
    "table10": {
        "1024x768": {"near_0-2m": 68.4, "medium_2-4m": 58.8, "far_4-5m": 40.0},
        "512x384": {"near_0-2m": 66.4, "medium_2-4m": 54.5, "far_4-5m": 35.4},
        "256x192": {"near_0-2m": 59.1, "medium_2-4m": 44.5, "far_4-5m": 24.8},
    },
    # point-based baselines on CA-1M (not reproduced here; for context only)
    "table2_baselines_ca1m": {
        "FCAF": {"AP25": 29.3, "AR25": 49.5, "AP50": 11.2, "AR50": 22.6},
        "TR3D": {"AP25": 22.0, "AR25": 51.9, "AP50": 4.4, "AR50": 20.0},
        "TR3D + FF": {"AP25": 24.8, "AR25": 52.9, "AP50": 4.7, "AR50": 21.0},
        "ImVoxelNet (RGB)": {"AP25": 10.1, "AR25": 22.8, "AP50": 2.3, "AR50": 6.3},
        "Cube R-CNN (RGB)": {"AP25": 4.6, "AR25": 20.1, "AP50": 1.0, "AR50": 4.7},
    },
}


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


VARIANTS = (("3d_cap5m", "2d_cap5m", "GT ≤ 5 m"), ("3d", "2d", "all GT"))


def fmt(x):
    return "—" if x is None else f"{x:.1f}"


def cell(paper, mm, fam, k):
    """`paper / **ours** [95 % CI]`"""
    if mm is None:
        return f"{fmt(paper)} / **—**"
    ci = (mm.get("ci95_capture_bootstrap") or {}).get(fam, {}).get(k)
    tail = f" [{ci[0]:.1f}, {ci[1]:.1f}]" if ci else ""
    return f"{fmt(paper)} / **{mm[fam][k]:.1f}**{tail}"


def rows3d(name, paper, mm):
    return [f"| {name}, {lab} | " + " | ".join(cell(paper[k], mm, fam, k) for k in ("AP25", "AR25", "AP50", "AR50")) + " |"
            for fam, _, lab in VARIANTS]


def paired_rows(pairs, paper, n_boot):
    """pairs: {label: (per_capture A, per_capture B, paper key A, paper key B)} -> rows of B − A per variant."""
    rows, out = [], {}
    for label, (pa, pb, ka, kb) in pairs.items():
        if not (Path(pa).exists() and Path(pb).exists()):
            continue
        for fam, _, lab in VARIANTS:
            d = paired_bootstrap(pa, pb, family=fam, n=n_boot)
            out[f"{label} ({lab})"] = d
            cells = []
            for k in ("AP25", "AR25", "AP50", "AR50"):
                pd = paper[kb][k] - paper[ka][k] if k in paper[ka] and k in paper[kb] else None
                lo, hi = d[k]["ci95"]
                cells.append(f"{'—' if pd is None else f'{pd:+.1f}'} / **{d[k]['delta']:+.1f}** [{lo:+.1f}, {hi:+.1f}]")
            rows.append(f"| {label}, {lab} | " + " | ".join(cells) + " |")
    return rows, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out", default="repro/RESULTS_TABLES.md")
    ap.add_argument("--paired-bootstrap", type=int, default=200)
    args = ap.parse_args()
    R = Path(args.runs_root)
    m = {
        "rgbd": load(R / "rgbd_arkit" / "metrics.json"),
        "rgbd_n2": load(R / "rgbd_arkit" / "metrics_every2.json"),
        "rgb": load(R / "rgb" / "metrics.json"),
        "faro": load(R / "rgbd_faro" / "metrics.json"),
        "rgb512": load(R / "rgbd_rgb512" / "metrics.json"),
        "rgb256": load(R / "rgbd_rgb256" / "metrics.json"),
    }
    L = []
    L.append("Cells are `paper / **reproduced** [95 % CI, capture bootstrap]`. Reproduced numbers come from the released "
             "checkpoints on every released CA-1M val frame unless a row says otherwise (protocol: README). "
             "**GT ≤ 5 m**: boxes whose center is 5 m or more from the camera (7.6 % of released val boxes, by camera depth) are ignore regions. "
             "This is the variant the paper's numbers match; the paper does not state it. **all GT**: every released box.\n")
    L.append("### Table 2: CA-1M columns, CuTR rows (3D, class-agnostic, ≤100 detections)\n")
    L.append("| Model | AP25 | AR25 | AP50 | AR50 |\n|---|---|---|---|---|")
    L.extend(rows3d("CuTR (RGB-D)", PAPER["table2_rgbd"], m["rgbd"]))
    L.extend(rows3d("CuTR (RGB only)", PAPER["table2_rgb"], m["rgb"]))
    for k, name in (("rgbd", "CuTR (RGB-D)"), ("rgb", "CuTR (RGB only)")):
        if m[k]:
            L.append(f"\n{name}: {m[k]['frames']:,} frames, {m[k]['files']} captures, {m[k]['num_gt']:,} GT boxes "
                     f"({m[k]['3d_cap5m']['num_gt']:,} within 5 m).")

    L.append("\n### Table 3: CA-1M with FARO (laser) depth instead of ARKit LiDAR depth\n")
    L.append("| Model | AP25 | AR25 | AP50 | AR50 |\n|---|---|---|---|---|")
    L.extend(rows3d("CuTR (RGB-D), FARO depth", PAPER["table3_rgbd_faro"], m["faro"]))
    if m["rgbd_n2"]:
        L.extend(rows3d("↳ same frames, ARKit depth", PAPER["table2_rgbd"], m["rgbd_n2"]))
    if m["faro"]:
        L.append(f"\nRun on every 2nd frame ({m['faro']['frames']:,} frames); the ARKit rows are the full run scored on the same frames.")

    # Paired differences on identical frames: the paper's ablation claims are about these differences.
    t9 = PAPER["table9"]
    paper_ref = {"arkit": PAPER["table2_rgbd"], "faro": PAPER["table3_rgbd_faro"],
                 **{r: {"AR25": t9[r]["3D AR25"], "AR50": t9[r]["3D AR50"]} for r in t9}}
    ref = R / "rgbd_arkit" / "per_capture_every2.npz"
    rows, paired = paired_rows({
        "FARO − ARKit depth": (ref, R / "rgbd_faro" / "per_capture.npz", "arkit", "faro"),
        "RGB 512×384 − 1024×768": (ref, R / "rgbd_rgb512" / "per_capture.npz", "1024x768", "512x384"),
        "RGB 256×192 − 1024×768": (ref, R / "rgbd_rgb256" / "per_capture.npz", "1024x768", "256x192"),
    }, paper_ref, args.paired_bootstrap)
    if rows:
        L.append("\n### Paired differences on identical frames (3D)\n")
        L.append("Cells are `paper Δ / **reproduced Δ** [95 % CI, paired capture bootstrap]`. "
                 "The paper reports no AP for the resolution ablation.\n")
        L.append("| Comparison | ΔAP25 | ΔAR25 | ΔAP50 | ΔAR50 |\n|---|---|---|---|---|")
        L.extend(rows)
        (R / "paired_deltas.json").write_text(json.dumps(paired, indent=2))

    L.append("\n### Table 9: RGB input resolution (depth fixed at 256×192)\n")
    L.append("| RGB | 2D AR50 | 2D AR75 | 3D AR25 | 3D AR50 |\n|---|---|---|---|---|")
    res_runs = {"1024x768": m["rgbd_n2"] or m["rgbd"], "512x384": m["rgb512"], "256x192": m["rgb256"]}
    for res, mm in res_runs.items():
        p = PAPER["table9"][res]
        for f3, f2, lab in VARIANTS:
            cells = [cell(p["2D AR50"], mm, f2, "AR50"), cell(p["2D AR75"], mm, f2, "AR75"),
                     cell(p["3D AR25"], mm, f3, "AR25"), cell(p["3D AR50"], mm, f3, "AR50")]
            L.append(f"| {res}, {lab} | " + " | ".join(cells) + " |")
    L.append("\n2D GT is the released `box_2d_rend` (box of the visible mask). Scored against `box_2d_proj` (box of the "
             "projected 3D box) instead, 2D AR is much lower (see metrics JSON, `2d_proj`).")

    L.append("\n### Table 10: 3D AR25 by distance (GT box-center camera depth z; Euclidean distance in parentheses)\n")
    L.append("| RGB | near 0–2 m | medium 2–4 m | far 4–5 m | beyond 5 m (not in paper) |\n|---|---|---|---|---|")
    for res, mm in res_runs.items():
        p = PAPER["table10"][res]
        cells = []
        for k in list(p) + ["beyond_5m"]:
            pv = fmt(p.get(k))
            if mm is None:
                cells.append(f"{pv} / **—**")
            else:
                z = mm["3d_AR25_by_distance"]["depth_z"][k]
                e = mm["3d_AR25_by_distance"]["euclidean"][k]
                cells.append(f"{pv} / **{z:.1f}** ({e:.1f})")
        L.append(f"| {res} | " + " | ".join(cells) + " |")
    if res_runs["512x384"]:
        L.append(f"\nResolution runs use every 2nd frame ({res_runs['512x384']['frames']:,} frames); the 1024×768 row is the full run scored on the same frames.")

    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
