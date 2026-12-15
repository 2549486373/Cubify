"""Paired capture-level bootstrap for the difference between two evaluations of the same frames.

Inputs are the per_capture*.npz files written by scripts/evaluate.py. Both runs must cover the same
captures with the same GT (same frames), e.g. a FARO-depth run vs the ARKit run scored with
--every-nth 2. Resampling captures jointly keeps per-capture difficulty paired, so the CI of the
difference is much tighter than the two marginal CIs suggest.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .metrics import PooledDetections, bootstrap_weights

THRESHOLDS = {"3d": (25, 50), "3d_cap5m": (25, 50), "2d": (50, 75), "2d_cap5m": (50, 75), "2d_proj": (50, 75)}


def load_per_capture(path, family="3d"):
    d = np.load(path)
    caps = [str(c) for c in d["captures"]]
    out = {}
    for k in THRESHOLDS[family]:
        key = f"{family}_{k}"
        o = d[f"{key}_offsets"]
        out[k] = [(d[f"{key}_scores"][o[i]:o[i + 1]], d[f"{key}_tps"][o[i]:o[i + 1]], int(d[f"{key}_num_gt"][i]))
                  for i in range(len(caps))]
    return caps, out


def paired_bootstrap(path_a, path_b, family="3d", n=200, seed=0):
    """Metrics of B minus metrics of A (percentage points), with a 95 % paired capture-bootstrap CI."""
    ca, A = load_per_capture(path_a, family)
    cb, B = load_per_capture(path_b, family)
    common = sorted(set(ca) & set(cb))
    ia, ib = [ca.index(c) for c in common], [cb.index(c) for c in common]
    W = bootstrap_weights(len(common), n, seed)
    res = {"family": family, "captures": len(common), "bootstrap": n}
    for k in THRESHOLDS[family]:
        if [A[k][i][2] for i in ia] != [B[k][i][2] for i in ib]:
            raise ValueError(f"{Path(path_a).name} vs {Path(path_b).name}: different GT per capture, not the same frames")
        pa, pb = PooledDetections([A[k][i] for i in ia]), PooledDetections([B[k][i] for i in ib])
        (apa, ara), (apb, arb) = pa.compute(), pb.compute()
        d = np.array([np.subtract(pb.compute(w), pa.compute(w)) for w in W])
        for j, (m, va, vb) in enumerate((("AP", apa, apb), ("AR", ara, arb))):
            res[f"{m}{k}"] = dict(a=va, b=vb, delta=vb - va,
                                 ci95=[float(np.percentile(d[:, j], 2.5)), float(np.percentile(d[:, j], 97.5))])
    return res
