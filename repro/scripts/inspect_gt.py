"""Sanity-check CA-1M per-frame GT properties across tars (gravity alignment, depth range, categories)."""
import collections, glob, io, json, sys, tarfile
import numpy as np

def frames(tar_path):
    with tarfile.open(tar_path) as tf:
        cur = {}
        for m in tf:
            if not m.isfile(): continue
            key, rest = m.name.split(".", 1)
            if cur and cur["__key__"] != key:
                yield cur; cur = {}
            cur["__key__"] = key
            cur[rest] = tf.extractfile(m).read()
        if cur: yield cur

stats = collections.Counter(); cats = collections.Counter(); z_all = []; dist_all = []; misalign = []; nper = []
for tar_path in sys.argv[1:]:
    for fr in frames(tar_path):
        if fr["__key__"].endswith("world"): continue
        stats["frames"] += 1
        Tg = np.array(json.loads(fr["wide/T_gravity.json"]))
        inst = json.loads(fr["wide/instances.json"])
        nper.append(len(inst))
        if len(inst) == 0: stats["empty_frames"] += 1
        for b in inst:
            R = np.array(b["R"]); p = np.array(b["position"])
            Rg = Tg.T @ R
            # which local axis is vertical (gravity = +y in gravity frame)
            ax = int(np.argmax(np.abs(Rg[1, :])))
            stats[f"vertical_axis_{ax}"] += 1
            misalign.append(1 - abs(Rg[1, ax]))
            cats[b["category"]] += 1
            z_all.append(p[2]); dist_all.append(np.linalg.norm(p))
z_all = np.array(z_all); dist_all = np.array(dist_all); misalign = np.array(misalign); nper = np.array(nper)
print(dict(stats))
print("instances:", len(z_all), " per frame mean/max:", nper.mean().round(1), nper.max())
print("center z (m): min %.2f p50 %.2f p99 %.2f max %.2f" % (z_all.min(), np.median(z_all), np.percentile(z_all, 99), z_all.max()))
print("center dist (m): p50 %.2f p99 %.2f max %.2f; frac>5m %.4f" % (np.median(dist_all), np.percentile(dist_all, 99), dist_all.max(), (dist_all > 5).mean()))
print("gravity misalignment (1-|cos|): max %.2e, frac>1e-3 %.4f" % (misalign.max(), (misalign > 1e-3).mean()))
print("top categories:", cats.most_common(15))
print("structural:", {k: cats[k] for k in ["wall", "floor", "ceiling", "door_frame"]})
