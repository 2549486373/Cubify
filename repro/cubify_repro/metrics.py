"""Detection metrics following MMDetection3D's `indoor_eval` (VOC-style) protocol, the
protocol used by the point-based baselines the paper compares against.

Per frame, detections are visited in descending score order; each is matched to the GT with
the highest IoU. If that IoU exceeds the threshold and the GT is not yet taken -> TP, else FP.
Detections are then pooled over all frames (class-agnostic: a single class) to build one
precision/recall curve.
  AP = area under the interpolated PR curve (VOC 'area' mode, all points).
  AR = recall reached with all detections (<= 100 per frame, i.e. MMDet3D's recall[-1]).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


def match_frame(scores: np.ndarray, ious: np.ndarray, thr: float):
    """Greedy VOC matching within one frame.

    Args:
        scores: (D,) detection scores.
        ious: (D, G) IoU matrix.
        thr: IoU threshold (strictly greater-than, as in MMDet3D).
    Returns:
        tp: (D,) bool, in the original detection order.
        gt_matched: (G,) bool.
    """
    D, G = ious.shape
    tp = np.zeros(D, dtype=bool)
    gt_matched = np.zeros(G, dtype=bool)
    if D == 0 or G == 0:
        return tp, gt_matched
    order = np.argsort(-scores, kind="stable")
    best_gt = ious.argmax(axis=1)
    best_iou = ious[np.arange(D), best_gt]
    for d in order:
        if best_iou[d] > thr:
            j = best_gt[d]
            if not gt_matched[j]:
                gt_matched[j] = True
                tp[d] = True
    return tp, gt_matched


def match_frame_ignore(scores: np.ndarray, ious: np.ndarray, thr: float, ignore_gt: np.ndarray):
    """match_frame, with some GT marked "ignore" (COCO-style crowd/out-of-range handling).

    A detection whose matched GT is ignored is removed from the PR curve (neither TP nor FP), and
    ignored GT do not count toward recall. Used to test a range-capped evaluation (GT beyond 5 m).
    Returns:
        tp: (D,) bool; keep: (D,) bool, False for detections to drop; gt_matched: (G,) bool.
    """
    tp, gt_matched = match_frame(scores, ious, thr)
    keep = np.ones(len(scores), dtype=bool)
    if ious.shape[0] and ious.shape[1] and ignore_gt.any():
        best_gt = ious.argmax(axis=1)
        best_iou = ious[np.arange(ious.shape[0]), best_gt]
        hit_ignored = (best_iou > thr) & ignore_gt[best_gt]
        keep &= ~hit_ignored       # TP on an ignored GT, or a duplicate of one: dropped
        tp &= keep
    return tp, keep, gt_matched & ~ignore_gt


def voc_ap_area(rec: np.ndarray, prec: np.ndarray) -> float:
    """VOC 'area' AP (identical to mmdet3d.evaluation.functional.indoor_eval.average_precision)."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]  # precision envelope (same as mmdet3d's backward loop)
    ind = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[ind + 1] - mrec[ind]) * mpre[ind + 1]))


@dataclass
class APAccumulator:
    """Accumulates per-frame matching results for one IoU threshold."""
    scores: List[np.ndarray] = field(default_factory=list)
    tps: List[np.ndarray] = field(default_factory=list)
    num_gt: int = 0

    def add(self, scores: np.ndarray, tp: np.ndarray, num_gt: int):
        self.scores.append(np.asarray(scores, dtype=np.float64))
        self.tps.append(np.asarray(tp, dtype=bool))
        self.num_gt += int(num_gt)

    def compute(self) -> Dict[str, float]:
        if self.num_gt == 0:
            return dict(AP=float("nan"), AR=float("nan"), num_gt=0, num_det=0)
        scores = np.concatenate(self.scores) if self.scores else np.zeros(0)
        tp = np.concatenate(self.tps) if self.tps else np.zeros(0, dtype=bool)
        order = np.argsort(-scores, kind="stable")
        tp = tp[order].astype(np.float64)
        fp = 1.0 - tp
        tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
        rec = tp_c / self.num_gt
        prec = tp_c / np.maximum(tp_c + fp_c, np.finfo(np.float64).eps)
        ap = voc_ap_area(rec, prec) if len(rec) else 0.0
        ar = float(rec[-1]) if len(rec) else 0.0
        return dict(AP=ap, AR=ar, num_gt=self.num_gt, num_det=int(len(tp)))


class PooledDetections:
    """Detections of many captures pooled into one PR curve, with exact capture-level resampling.

    Built once from per-capture (scores, tp, num_gt). A bootstrap sample is a vector of capture weights
    (how often each capture was drawn); duplicated captures only add identical tied detections, so the
    weighted cumulative sums over the single global sort give exactly the AP/AR of the concatenated
    resample (VOC area AP is unchanged by splitting a run of identical TPs into steps).
    """

    def __init__(self, per_capture):
        """per_capture: list of (scores (n_c,), tp (n_c,), num_gt int)."""
        scores = np.concatenate([np.asarray(c[0], dtype=np.float64) for c in per_capture]) if per_capture else np.zeros(0)
        tp = np.concatenate([np.asarray(c[1], dtype=bool) for c in per_capture]) if per_capture else np.zeros(0, bool)
        cap = np.concatenate([np.full(len(c[0]), i) for i, c in enumerate(per_capture)]) if per_capture else np.zeros(0, int)
        order = np.argsort(-scores, kind="stable")
        self.tp = tp[order].astype(np.float64)
        self.cap = cap[order]
        self.num_gt = np.array([c[2] for c in per_capture], dtype=np.float64)
        self.n_captures = len(per_capture)

    def compute(self, weights=None):
        """AP and AR in percent; weights: per-capture multiplicities (None = each capture once)."""
        if weights is None:
            wd, ngt = 1.0, self.num_gt.sum()
        else:
            wd, ngt = weights[self.cap], float((weights * self.num_gt).sum())
        if ngt == 0:
            return float("nan"), float("nan")
        tp_c = np.cumsum(wd * self.tp)
        fp_c = np.cumsum(wd * (1.0 - self.tp))
        rec = tp_c / ngt
        prec = tp_c / np.maximum(tp_c + fp_c, np.finfo(np.float64).eps)
        if len(rec) == 0:
            return 0.0, 0.0
        return 100 * voc_ap_area(rec, prec), 100 * float(rec[-1])


def bootstrap_weights(n_captures, n, seed=0):
    rng = np.random.default_rng(seed)
    return [np.bincount(rng.integers(0, n_captures, n_captures), minlength=n_captures).astype(np.float64) for _ in range(n)]
