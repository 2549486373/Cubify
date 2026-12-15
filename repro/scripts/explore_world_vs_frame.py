"""Exploration: how do released per-frame boxes relate to world (laser-scanner) boxes?

For every per-frame instance, transform its world box (same id) into the camera with RT^-1
and compare center / sizes / IoU. Also count world boxes in front of the camera that are NOT
in the per-frame set.
"""
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubify_repro.geometry import gravity_aligned_iou_3d  # noqa: E402


def read_tar(path):
    frames, world = {}, None
    with tarfile.open(path) as tf:
        for m in tf:
            if not m.isfile():
                continue
            key, rest = m.name.split(".", 1)
            ts = key.split("/")[1]
            data = tf.extractfile(m).read()
            if ts == "world":
                world = json.loads(data)
                continue
            if rest in ("wide/instances.json", "gt/RT.json", "wide/T_gravity.json", "gt/image/K.json", "wide/image/K.json"):
                frames.setdefault(ts, {})[rest] = json.loads(data)
    return frames, world


def world_to_cam(inst, RT):
    Rwc, t = RT[:3, :3], RT[:3, 3]
    c = Rwc.T @ (np.array(inst["position"]) - t)
    R = Rwc.T @ np.array(inst["R"])
    return c, np.array(inst["scale"]), R


def main(path):
    frames, world = read_tar(path)
    wmap = {w["id"]: w for w in world}
    rows = []
    for ts, fr in sorted(frames.items())[::5]:
        RT = np.array(fr["gt/RT.json"])
        Tg = np.array(fr["wide/T_gravity.json"])
        for b in fr["wide/instances.json"]:
            w = wmap.get(b["id"])
            if w is None:
                rows.append(dict(missing=True)); continue
            c, s, R = world_to_cam(w, RT)
            # sizes are along R's columns; compare as a set (axis order may differ)
            iou = gravity_aligned_iou_3d(torch.tensor(c[None]), torch.tensor(s[None]), torch.tensor(R[None]),
                                         torch.tensor([b["position"]], dtype=torch.float64), torch.tensor([b["scale"]], dtype=torch.float64),
                                         torch.tensor([b["R"]], dtype=torch.float64), torch.tensor(Tg)).item()
            rows.append(dict(missing=False, iou=iou, dc=np.linalg.norm(c - np.array(b["position"])),
                             vol_ratio=np.prod(b["scale"]) / np.prod(s),
                             R_diff=np.abs(R - np.array(b["R"])).max()))
    ok = [r for r in rows if not r["missing"]]
    iou = np.array([r["iou"] for r in ok]); vr = np.array([r["vol_ratio"] for r in ok])
    print(f"{Path(path).name}: per-frame instances {len(rows)}, id missing from world: {sum(r['missing'] for r in rows)}")
    print(f"  IoU(world->cam, released): frac>0.999 {np.mean(iou > 0.999):.3f}, p10 {np.percentile(iou, 10):.3f}, min {iou.min():.3f}")
    print(f"  volume ratio released/world: frac<0.99 {np.mean(vr < 0.99):.3f}, p10 {np.percentile(vr, 10):.3f}, min {vr.min():.3f}, max {vr.max():.3f}")
    print(f"  max R diff {max(r['R_diff'] for r in ok):.2e}; center diff p90 {np.percentile([r['dc'] for r in ok], 90):.3f} m")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
