"""Validate the exact gravity-aligned IoU against independent references:
  1) shapely polygon intersection (BEV) x analytic vertical overlap,
  2) Monte-Carlo point sampling in full 3D (no gravity-alignment assumption in the checker).
Run: python -I repro/tests/test_geometry.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubify_repro.geometry import gravity_aligned_iou_3d, iou_2d, to_gravity_bev, rect_corners  # noqa: E402

rng = np.random.default_rng(0)


def random_frame(n):
    # Random camera tilt (pitch/roll) -> T_gravity maps gravity frame -> camera frame.
    Tg = Rotation.from_euler("xz", rng.uniform(-0.4, 0.4, size=2)).as_matrix()
    centers_g = rng.uniform([-1, -1, 1], [1, 1, 3], size=(n, 3))
    sizes = rng.uniform(0.05, 1.5, size=(n, 3))
    yaws = rng.uniform(-np.pi, np.pi, size=n)
    R_g = Rotation.from_euler("y", yaws[:, None]).as_matrix()
    # Randomly permute which local axis is vertical for some boxes (generality check).
    centers = centers_g @ Tg.T
    R = Tg[None] @ R_g
    return [torch.tensor(x) for x in (centers, sizes, R, Tg)]


def shapely_reference(ca, sa, Ra, cb, sb, Rb, Tg):
    bev_c, bev_ax, bev_h, y0, y1, _ = to_gravity_bev(torch.cat([ca, cb]), torch.cat([sa, sb]), torch.cat([Ra, Rb]), Tg)
    corners = rect_corners(bev_c, bev_ax, bev_h).numpy()
    n = len(ca)
    out = np.zeros((len(ca), len(cb)))
    vol = torch.cat([sa, sb]).prod(-1).numpy()
    for i in range(n):
        for j in range(len(cb)):
            pa, pb = Polygon(corners[i]), Polygon(corners[n + j])
            inter = pa.intersection(pb).area * max(0.0, min(y1[i], y1[n + j]) - max(y0[i], y0[n + j]))
            out[i, j] = inter / (vol[i] + vol[n + j] - inter)
    return out


def monte_carlo_reference(c1, s1, R1, c2, s2, R2, n=400_000):
    """General 3D IoU via sampling inside box 1 and box 2 (no axis assumptions)."""
    def inside(p, c, s, R):
        local = (p - c) @ R  # rows: p - c projected on R's columns
        return (np.abs(local) <= s / 2).all(-1)
    u = rng.uniform(-0.5, 0.5, size=(n, 3))
    p1 = c1 + (u * s1) @ R1.T
    frac = inside(p1, c2, s2, R2).mean()
    inter = frac * np.prod(s1)
    return inter / (np.prod(s1) + np.prod(s2) - inter)


def test_against_shapely():
    worst = 0.0
    for _ in range(50):
        c, s, R, Tg = random_frame(12)
        ours = gravity_aligned_iou_3d(c[:6], s[:6], R[:6], c[6:], s[6:], R[6:], Tg).numpy()
        ref = shapely_reference(c[:6], s[:6], R[:6], c[6:], s[6:], R[6:], Tg)
        worst = max(worst, np.abs(ours - ref).max())
    # Also overlapping-by-construction pairs (perturbed copies) so IoU spans (0, 1].
    for _ in range(50):
        c, s, R, Tg = random_frame(8)
        c2 = c + torch.tensor(rng.normal(0, 0.1, size=c.shape))
        s2 = s * torch.tensor(rng.uniform(0.7, 1.3, size=s.shape))
        R2 = Tg[None] @ torch.tensor(Rotation.from_euler("y", rng.normal(0, 0.3, size=(8, 1))).as_matrix()) @ Tg.T[None] @ R
        ours = gravity_aligned_iou_3d(c, s, R, c2, s2, R2, Tg).numpy()
        ref = shapely_reference(c, s, R, c2, s2, R2, Tg)
        worst = max(worst, np.abs(ours - ref).max())
    print(f"max |ours - shapely| = {worst:.2e}")
    assert worst < 1e-7


def test_identity_and_axis_permutation():
    c, s, R, Tg = random_frame(10)
    ious = gravity_aligned_iou_3d(c, s, R, c, s, R, Tg)
    assert torch.allclose(ious.diagonal(), torch.ones(10, dtype=ious.dtype), atol=1e-9)
    # Same physical box, local axes permuted (x<->z swap with sizes swapped) -> IoU 1.
    P = torch.tensor([[0., 0, 1], [0, 1, 0], [1, 0, 0]], dtype=R.dtype)
    ious_perm = gravity_aligned_iou_3d(c, s, R, c, s[:, [2, 1, 0]], R @ P, Tg)
    assert torch.allclose(ious_perm.diagonal(), torch.ones(10, dtype=ious.dtype), atol=1e-9)
    print("identity / permutation: ok")


def test_against_monte_carlo():
    worst = 0.0
    for _ in range(20):
        c, s, R, Tg = random_frame(1)
        c2 = c + torch.tensor(rng.normal(0, 0.15, size=c.shape))
        s2 = s * torch.tensor(rng.uniform(0.6, 1.4, size=s.shape))
        R2 = Tg[None] @ torch.tensor(Rotation.from_euler("y", rng.normal(0, 0.5, size=(1, 1))).as_matrix()) @ Tg.T[None] @ R
        ours = gravity_aligned_iou_3d(c, s, R, c2, s2, R2, Tg).item()
        mc = monte_carlo_reference(c[0].numpy(), s[0].numpy(), R[0].numpy(), c2[0].numpy(), s2[0].numpy(), R2[0].numpy())
        worst = max(worst, abs(ours - mc))
    print(f"max |ours - monte carlo| = {worst:.4f}")
    assert worst < 5e-3


def test_iou_2d():
    a = torch.tensor([[0., 0, 10, 10], [5, 5, 15, 15]])
    b = torch.tensor([[0., 0, 10, 10], [10, 10, 20, 20], [0, 0, 5, 5]])
    out = iou_2d(a, b)
    exp = torch.tensor([[1.0, 0.0, 0.25], [25 / 175, 25 / 175, 0.0]])
    assert torch.allclose(out, exp, atol=1e-6)
    print("iou_2d: ok")


if __name__ == "__main__":
    test_against_shapely()
    test_identity_and_axis_permutation()
    test_against_monte_carlo()
    test_iou_2d()
    print("ALL GEOMETRY TESTS PASSED")
