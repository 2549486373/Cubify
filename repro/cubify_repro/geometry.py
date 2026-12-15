"""Box geometry for CA-1M evaluation.

Box convention (matches cubifyanything.boxes.GeneralInstance3DBoxes):
    center c (3,), sizes s (3,), rotation R (3, 3); corner_k = c + R @ (sign_k * s / 2).
    i.e. s[i] is the full extent along the i-th column of R.

All CA-1M per-frame GT boxes and all CuTR predictions are gravity-aligned: after mapping
into the gravity frame (x_g = T_gravity^T @ x_cam, y_g points along gravity) one local axis
is exactly vertical. For such boxes the exact 3D IoU factorises into
    IoU = area(BEV_a ∩ BEV_b) * overlap_y / (vol_a + vol_b - intersection)
where BEV is the rotated rectangle in the gravity frame's (x, z) plane.
"""
from __future__ import annotations

import torch

__all__ = [
    "to_gravity_bev",
    "rotated_rect_intersection_area",
    "gravity_aligned_iou_3d",
    "iou_2d",
    "rect_corners",
]


def to_gravity_bev(center: torch.Tensor, sizes: torch.Tensor, R: torch.Tensor, T_gravity: torch.Tensor):
    """Express gravity-aligned boxes as (BEV rect, vertical interval).

    Args:
        center: (N, 3) box centers in camera frame.
        sizes: (N, 3) full extents along R's columns.
        R: (N, 3, 3) box rotations in camera frame.
        T_gravity: (3, 3) rotation mapping gravity frame -> camera frame.

    Returns:
        bev_center (N, 2), bev_axes (N, 2, 2) unit axis vectors (rows), bev_half (N, 2),
        y_min (N,), y_max (N,), max_tilt (float): largest deviation (1 - |cos|) of the
        chosen vertical axis from gravity (≈0 for gravity-aligned boxes).
    """
    Tg_t = T_gravity.transpose(-1, -2).to(center)
    c_g = center @ Tg_t.T                      # (N, 3)
    R_g = Tg_t @ R                             # (N, 3, 3), columns = box axes in gravity frame
    # Vertical axis = the box axis most aligned with gravity (y in the gravity frame).
    vert = R_g[:, 1, :].abs().argmax(dim=-1)   # (N,)
    max_tilt = (1.0 - R_g[:, 1, :].abs().max(dim=-1).values).max().item() if len(center) else 0.0
    idx = torch.arange(3, device=center.device)
    # The two horizontal axes (in increasing index order).
    horiz = torch.stack([idx[idx != v] for v in vert.tolist()]) if len(center) else torch.zeros((0, 2), dtype=torch.long, device=center.device)

    n = torch.arange(len(center), device=center.device)
    height = sizes[n, vert]
    y_min = c_g[:, 1] - height / 2
    y_max = c_g[:, 1] + height / 2

    ax0 = R_g[n, :, horiz[:, 0]][:, [0, 2]]    # (N, 2) projection onto x-z plane
    ax1 = R_g[n, :, horiz[:, 1]][:, [0, 2]]
    ax0 = ax0 / ax0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ax1 = ax1 / ax1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    bev_axes = torch.stack([ax0, ax1], dim=1)  # (N, 2, 2)
    bev_half = torch.stack([sizes[n, horiz[:, 0]], sizes[n, horiz[:, 1]]], dim=-1) / 2
    bev_center = c_g[:, [0, 2]]
    return bev_center, bev_axes, bev_half, y_min, y_max, max_tilt


def rect_corners(center: torch.Tensor, axes: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """(N,2),(N,2,2),(N,2) -> (N,4,2) corners in counter-/clockwise order."""
    signs = torch.tensor([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=center.dtype, device=center.device)
    offs = signs[None, :, :, None] * half[:, None, :, None] * axes[:, None, :, :]  # (N,4,2,2)
    return center[:, None, :] + offs.sum(dim=2)


def _inside_rect(pts: torch.Tensor, center: torch.Tensor, axes: torch.Tensor, half: torch.Tensor, eps: float):
    """pts (P, K, 2); rect params (P, ...) -> (P, K) bool."""
    d = pts - center[:, None, :]
    proj = torch.einsum("pkd,pad->pka", d, axes)  # (P, K, 2)
    return (proj.abs() <= half[:, None, :] + eps).all(dim=-1)


def rotated_rect_intersection_area(ca, aa, ha, cb, ab, hb, eps: float = 1e-9) -> torch.Tensor:
    """Exact intersection area of P pairs of rotated rectangles (convex polygon clipping via
    vertex set + angular sort + shoelace). All inputs have leading dim P."""
    P = ca.shape[0]
    if P == 0:
        return ca.new_zeros((0,))
    A = rect_corners(ca, aa, ha)  # (P,4,2)
    B = rect_corners(cb, ab, hb)

    a_in_b = _inside_rect(A, cb, ab, hb, eps)  # (P,4)
    b_in_a = _inside_rect(B, ca, aa, ha, eps)

    # Edge-edge intersections (4 x 4).
    A0, A1 = A, A.roll(-1, dims=1)
    B0, B1 = B, B.roll(-1, dims=1)
    r = (A1 - A0)[:, :, None, :]           # (P,4,1,2)
    s = (B1 - B0)[:, None, :, :]           # (P,1,4,2)
    qp = B0[:, None, :, :] - A0[:, :, None, :]  # (P,4,4,2)
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    denom = cross(r, s)                    # (P,4,4)
    safe = denom.abs() > 1e-12
    denom_s = torch.where(safe, denom, torch.ones_like(denom))
    t = cross(qp, s) / denom_s
    u = cross(qp, r) / denom_s
    edge_ok = safe & (t >= -eps) & (t <= 1 + eps) & (u >= -eps) & (u <= 1 + eps)
    edge_pts = A0[:, :, None, :] + t[..., None] * r  # (P,4,4,2)

    pts = torch.cat([A, B, edge_pts.reshape(P, 16, 2)], dim=1)        # (P,24,2)
    valid = torch.cat([a_in_b, b_in_a, edge_ok.reshape(P, 16)], dim=1)  # (P,24)
    count = valid.sum(dim=1)

    w = valid.to(pts.dtype)[..., None]
    centroid = (pts * w).sum(dim=1) / count.clamp_min(1)[:, None].to(pts.dtype)
    rel = pts - centroid[:, None, :]
    ang = torch.atan2(rel[..., 1], rel[..., 0])
    ang = torch.where(valid, ang, torch.full_like(ang, 1e9))
    order = ang.argsort(dim=1)
    sp = torch.gather(pts, 1, order[..., None].expand(-1, -1, 2))
    sv = torch.gather(valid, 1, order)
    # Replace invalid (sorted to the end) by the first valid point -> zero-area segments.
    sp = torch.where(sv[..., None], sp, sp[:, :1, :].expand_as(sp))
    nxt = sp.roll(-1, dims=1)
    area = 0.5 * (sp[..., 0] * nxt[..., 1] - nxt[..., 0] * sp[..., 1]).sum(dim=1).abs()
    return torch.where(count >= 3, area, torch.zeros_like(area))


def gravity_aligned_iou_3d(
    center_a, sizes_a, R_a, center_b, sizes_b, R_b, T_gravity, dtype=torch.float64
) -> torch.Tensor:
    """Pairwise exact 3D IoU (N_a x N_b) between gravity-aligned boxes of one frame."""
    Na, Nb = len(center_a), len(center_b)
    dev = center_a.device
    if Na == 0 or Nb == 0:
        return torch.zeros((Na, Nb), dtype=dtype, device=dev)
    ca, aa, ha, ya0, ya1, _ = to_gravity_bev(center_a.to(dtype), sizes_a.to(dtype), R_a.to(dtype), T_gravity.to(dtype))
    cb, ab, hb, yb0, yb1, _ = to_gravity_bev(center_b.to(dtype), sizes_b.to(dtype), R_b.to(dtype), T_gravity.to(dtype))
    ia, ib = torch.meshgrid(torch.arange(Na, device=dev), torch.arange(Nb, device=dev), indexing="ij")
    ia, ib = ia.reshape(-1), ib.reshape(-1)
    inter_bev = rotated_rect_intersection_area(ca[ia], aa[ia], ha[ia], cb[ib], ab[ib], hb[ib])
    y_overlap = (torch.minimum(ya1[ia], yb1[ib]) - torch.maximum(ya0[ia], yb0[ib])).clamp_min(0)
    inter = inter_bev * y_overlap
    vol_a = sizes_a.to(dtype).prod(dim=-1)
    vol_b = sizes_b.to(dtype).prod(dim=-1)
    union = vol_a[ia] + vol_b[ib] - inter
    iou = inter / union.clamp_min(1e-12)
    return iou.reshape(Na, Nb)


def iou_2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between xyxy boxes (Na,4) x (Nb,4)."""
    if len(a) == 0 or len(b) == 0:
        return a.new_zeros((len(a), len(b)))
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp_min(1e-12)
