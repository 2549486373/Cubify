"""Unit checks for the per-frame GT re-implementation. Run: python -I repro/tests/test_render_gt.py"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubify_repro.geometry import gravity_aligned_iou_3d  # noqa: E402
from cubify_repro.render_gt import (RenderParams, box_corners, cut_box, gravity_enclose,  # noqa: E402
                                    render_boxes)

torch.manual_seed(0)
rng = np.random.default_rng(0)
dt = torch.float64


def test_enclose_aligned_is_identity():
    Tg = torch.tensor(Rotation.from_euler("xz", [0.2, -0.1]).as_matrix(), dtype=dt)
    c = torch.tensor(rng.uniform([-1, -1, 1], [1, 1, 3], (20, 3)), dtype=dt)
    s = torch.tensor(rng.uniform(0.1, 1.5, (20, 3)), dtype=dt)
    R = Tg[None] @ torch.tensor(Rotation.from_euler("y", rng.uniform(-3, 3, (20, 1))).as_matrix(), dtype=dt)
    c2, s2, R2 = gravity_enclose(c, s, R, Tg)
    iou = gravity_aligned_iou_3d(c, s, R, c2, s2, R2, Tg).diagonal()
    assert torch.allclose(iou, torch.ones_like(iou), atol=1e-6), iou.min()
    # local axis 1 of the output is gravity
    assert torch.allclose(R2[:, :, 1], Tg[:, 1].expand(20, 3), atol=1e-9)
    print("enclose(aligned) == identity: ok")


def test_enclose_tilted_contains_corners():
    Tg = torch.eye(3, dtype=dt)
    c = torch.zeros(10, 3, dtype=dt) + torch.tensor([0, 0, 2.0], dtype=dt)
    s = torch.tensor(rng.uniform(0.1, 1.5, (10, 3)), dtype=dt)
    R = torch.tensor(Rotation.from_euler("xyz", rng.uniform(-0.3, 0.3, (10, 3))).as_matrix(), dtype=dt)
    c2, s2, R2 = gravity_enclose(c, s, R, Tg)
    local = torch.einsum("nij,nki->nkj", R2, box_corners(c, s, R) - c2[:, None])   # corners in enclosing frame
    assert (local.abs() <= s2[:, None] / 2 + 1e-9).all()
    assert (s2.prod(-1) >= s.prod(-1) - 1e-9).all()
    print("enclose(tilted) contains all corners, volume >= original: ok")


def test_render_full_and_cut():
    K = torch.tensor([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
    rp = RenderParams(width=640, height=480, depth_tol=0.05, chunk=2)
    c = torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, 3.0]])
    s = torch.tensor([[1.0, 1.0, 1.0], [6.0, 1.0, 1.0]])                 # 2nd box is wider than the view
    R = torch.eye(3).expand(2, 3, 3).clone()
    out = render_boxes(c, s, R, K, None, rp)
    # fully visible box: local extents recovered to within a pixel footprint
    assert torch.allclose(out["f_lo"][0], -s[0] / 2, atol=0.01) and torch.allclose(out["f_hi"][0], s[0] / 2, atol=0.01)
    # wide box is cut to the frustum in x: at z in [2.5, 3.5] the view spans |x| <= 0.8*3.5 = 2.8
    assert out["f_hi"][1][0] < 2.9 and out["f_hi"][1][0] > 2.6, out["f_hi"][1]
    # occluder: a wall at z=2.0 (in front of the box front face at 2.5) hides the left half of box 0
    depth = torch.full((480, 640), 10.0)
    depth[:, :320] = 2.0
    out = render_boxes(c, s, R, K, depth, rp)
    assert out["n_vis"][0] < out["n_hit"][0]
    cc, ss, _ = cut_box(c[:1], s[:1], R[:1], out["v_lo"][:1], out["v_hi"][:1])
    assert ss[0, 0] < 0.6, ss  # x-extent cut to roughly the right half
    print("render full / frustum cut / occlusion: ok")


if __name__ == "__main__":
    test_enclose_aligned_is_identity()
    test_enclose_tilted_contains_corners()
    test_render_full_and_cut()
    print("ALL RENDER TESTS PASSED")
