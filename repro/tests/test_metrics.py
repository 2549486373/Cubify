"""Unit tests for VOC/MMDet3D-style matching and AP. Run: python -I repro/tests/test_metrics.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubify_repro.metrics import APAccumulator, match_frame, voc_ap_area  # noqa: E402


def test_match_frame_duplicates_and_threshold():
    ious = np.array([[0.6, 0.0],    # det0 -> gt0
                     [0.7, 0.1],    # det1 -> gt0 (higher IoU) but lower score -> duplicate -> FP
                     [0.0, 0.25],   # det2 -> gt1 at exactly the threshold -> FP (strict >)
                     [0.0, 0.3]])   # det3 -> gt1
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    tp, gm = match_frame(scores, ious, 0.25)
    assert tp.tolist() == [True, False, False, True], tp
    assert gm.tolist() == [True, True]
    # VOC rule: a det goes to its max-IoU GT even if taken (no fallback to the next GT)
    ious2 = np.array([[0.9, 0.5], [0.8, 0.6]])
    tp2, _ = match_frame(np.array([0.9, 0.8]), ious2, 0.25)
    assert tp2.tolist() == [True, False]
    print("match_frame: ok")


def test_ap_hand_computed():
    acc = APAccumulator()
    # frame A: 2 GT, dets (0.9 TP), (0.6 FP); frame B: 1 GT, dets (0.8 TP), (0.5 FP)
    acc.add([0.9, 0.6], [True, False], 2)
    acc.add([0.8, 0.5], [True, False], 1)
    r = acc.compute()
    # sorted: 0.9 TP, 0.8 TP, 0.6 FP, 0.5 FP -> rec [1/3, 2/3, 2/3, 2/3], prec [1, 1, 2/3, 1/2]
    # VOC area: envelope prec = [1, 1, ...] -> AP = 2/3 * 1
    assert abs(r["AP"] - 2 / 3) < 1e-12 and abs(r["AR"] - 2 / 3) < 1e-12, r
    print("AP/AR hand-computed: ok")


def test_voc_area_matches_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(100):
        tp = rng.random(50) < 0.4
        npos = tp.sum() + rng.integers(0, 10)
        rec = np.cumsum(tp) / max(npos, 1)
        prec = np.cumsum(tp) / np.arange(1, 51)
        # brute force: integrate max precision at recall >= r over a fine grid of r
        grid = np.linspace(0, 1, 200001)[1:]
        env = np.array([prec[rec >= g].max() if (rec >= g).any() else 0 for g in grid[::1000]])
        approx = env.mean()
        assert abs(voc_ap_area(rec, prec) - approx) < 0.01
    print("voc_ap_area vs brute force: ok")




def test_match_frame_ignore():
    from cubify_repro.metrics import match_frame_ignore
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    # GT0 normal, GT1 ignored. det0 -> GT0 (TP), det1 -> GT1 (dropped), det2 -> GT1 duplicate (dropped),
    # det3 matches nothing (FP).
    ious = np.array([[0.9, 0.0], [0.0, 0.8], [0.1, 0.6], [0.1, 0.1]])
    tp, keep, gm = match_frame_ignore(scores, ious, 0.25, np.array([False, True]))
    assert tp.tolist() == [True, False, False, False]
    assert keep.tolist() == [True, False, False, True]
    assert gm.tolist() == [True, False]
    # no ignored GT -> identical to match_frame
    tp2, keep2, _ = match_frame_ignore(scores, ious, 0.25, np.array([False, False]))
    assert keep2.all() and tp2.tolist() == match_frame(scores, ious, 0.25)[0].tolist()
    print("match_frame_ignore: ok")


def test_pooled_weighted_bootstrap_exact():
    from cubify_repro.metrics import APAccumulator, PooledDetections, bootstrap_weights
    rng = np.random.default_rng(1)
    caps = []
    for _ in range(9):
        n = int(rng.integers(0, 40))
        caps.append((rng.random(n).astype(np.float32), rng.random(n) < 0.4, int(rng.integers(1, 30))))
    pooled = PooledDetections(caps)
    # unweighted == APAccumulator
    acc = APAccumulator()
    for sc, tp, g in caps:
        acc.add(sc, tp, g)
    r = acc.compute()
    ap, ar = pooled.compute()
    assert abs(ap - 100 * r["AP"]) < 1e-9 and abs(ar - 100 * r["AR"]) < 1e-9
    # weighted == explicit concatenation of the resampled captures
    for w in bootstrap_weights(len(caps), 25, seed=3):
        acc = APAccumulator()
        for i, k in enumerate(w.astype(int)):
            for _ in range(k):
                acc.add(*caps[i])
        r = acc.compute()
        ap, ar = pooled.compute(w)
        assert abs(ap - 100 * r["AP"]) < 1e-9 and abs(ar - 100 * r["AR"]) < 1e-9, (ap, 100 * r["AP"])
    print("pooled weighted bootstrap == explicit resampling: ok")


if __name__ == "__main__":
    test_match_frame_duplicates_and_threshold()
    test_ap_hand_computed()
    test_voc_area_matches_bruteforce()
    test_match_frame_ignore()
    test_pooled_weighted_bootstrap_exact()
    print("ALL METRIC TESTS PASSED")
