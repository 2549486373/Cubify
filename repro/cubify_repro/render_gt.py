"""Re-implementation of the CA-1M per-frame ground-truth generation (paper Sec. 3.2 / Supp. 7.2).

Paper steps -> implementation:
  1. world -> camera with the registered pose RT (camera-to-laser-scanner).
     + every box is made gravity-aligned (minimal enclosing box whose vertical axis is gravity,
       taken from T_gravity) -- "we find the gravity-aligned 7-DOF box which best encloses them".
  2. frustum culling                       -> boxes whose rays hit no pixel are dropped.
  3. render each box independently        -> exact per-pixel ray/box slab test (no rasteriser needed;
                                             released 2D boxes live on the native 1920x1440 grid).
  4. cut each box to the frustum          -> AABB (in the box's own frame) of the back-projected
                                             ray segments inside the box.
  5./6. visibility + cut to the scene     -> pixels whose box entry depth is in front of the FARO
                                             depth (+tol) are visible; the box is re-cut to the
                                             visible ray segments [t_enter, min(t_exit, depth+tol)].
  7. remove boxes cut too much            -> thresholds on the visible fraction (fit on held-out
                                             captures; the paper gives no values).
Unknown details (tolerances, thresholds, distortion handling) are parameters.
"""
from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

NATIVE_W, NATIVE_H = 1920, 1440


# ----------------------------------------------------------------------------- data
def load_capture(path, every_nth=1, offset=0):
    """Read one CA-1M tar: world instances + per-frame (RT, K, T_gravity, FARO depth, released labels)."""
    want = {"wide/instances.json", "gt/RT.json", "wide/T_gravity.json", "gt/image/K.json", "gt/depth/K.json", "gt/depth.png",
            "_wide/image/size"}
    world = None
    with tarfile.open(path) as tf:
        members = {}
        for m in tf.getmembers():
            if not m.isfile():
                continue
            key, rest = m.name.split(".", 1)
            ts = key.split("/")[1]
            if ts == "world":
                world = json.loads(tf.extractfile(m).read())
            elif rest in want:
                members.setdefault(ts, {})[rest] = m
        # Decode only the selected frames.
        keys = sorted(members, key=int)[offset::every_nth]
        frames = {}
        for ts in keys:
            fr = {}
            for rest, m in members[ts].items():
                raw = tf.extractfile(m).read()
                if rest.endswith(".png"):
                    fr[rest] = np.array(Image.open(io.BytesIO(raw))).astype(np.float32) / 1000.0
                elif rest == "_wide/image/size":
                    fr[rest] = tuple(int(x) for x in raw.decode().strip("[]").split(","))  # (w, h), oriented
                else:
                    fr[rest] = json.loads(raw)
            frames[ts] = fr
    return frames, world


def labeled_ids_in_capture(path):
    """Ids present in the released labels of ANY frame of the capture (the capture's annotation set)."""
    ids = set()
    with tarfile.open(path) as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".wide/instances.json"):
                ids.update(b["id"] for b in json.loads(tf.extractfile(m).read()))
    return ids


def native_canvas(fr, long_side=NATIVE_W, margin=0.0):
    """Render canvas for a frame in its own orientation (frames are pre-rotated upright, so a
    capture can be landscape 1024x768, portrait 768x1024, or switch). Returns (W, H, K, mw, mh):
    the canvas size incl. a margin on each side, intrinsics for it, and the margin in pixels."""
    w, h = fr["_wide/image/size"]
    f = long_side / max(w, h)
    bw, bh = int(round(w * f)), int(round(h * f))
    mw, mh = int(round(margin * bw)), int(round(margin * bh))
    K = torch.tensor(fr["gt/image/K.json"], dtype=torch.float32)
    K[:2] *= f
    K[0, 2] += mw
    K[1, 2] += mh
    return bw + 2 * mw, bh + 2 * mh, K, mw, mh


# ----------------------------------------------------------------------------- geometry
def box_corners(c, s, R):
    signs = torch.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=c.dtype, device=c.device)
    return c[:, None, :] + torch.einsum("nij,nkj->nki", R, signs[None] * s[:, None, :] / 2)


def gravity_enclose(c, s, R, T_gravity):
    """Minimal-volume enclosing boxes whose local axis 1 is the gravity direction.

    Exact: the min-area BEV rectangle has a side collinear with a convex-hull edge, and every hull
    edge direction is among the pairwise corner directions, all of which are tried."""
    Tg = T_gravity.to(c)
    P = box_corners(c, s, R) @ Tg            # corners in gravity frame (row-vector form of Tg^T p)
    y0, y1 = P[..., 1].min(-1).values, P[..., 1].max(-1).values
    bev = P[..., [0, 2]]                      # (N, 8, 2)
    i, j = torch.triu_indices(8, 8, offset=1)
    d = bev[:, j] - bev[:, i]                 # (N, 28, 2)
    theta = torch.atan2(d[..., 1], d[..., 0])
    cos, sin = torch.cos(theta), torch.sin(theta)
    # coordinates of the 8 corners along (cos, sin) and the perpendicular, per candidate.
    a = bev[:, None, :, 0] * cos[..., None] + bev[:, None, :, 1] * sin[..., None]   # (N, 28, 8)
    b = -bev[:, None, :, 0] * sin[..., None] + bev[:, None, :, 1] * cos[..., None]
    area = (a.max(-1).values - a.min(-1).values) * (b.max(-1).values - b.min(-1).values)
    area = torch.where(d.norm(dim=-1) > 1e-9, area, torch.full_like(area, float("inf")))
    k = area.argmin(-1)
    n = torch.arange(len(c), device=c.device)
    th = theta[n, k]
    a_k, b_k = a[n, k], b[n, k]
    a0, a1 = a_k.min(-1).values, a_k.max(-1).values
    b0, b1 = b_k.min(-1).values, b_k.max(-1).values
    ca, cb = (a0 + a1) / 2, (b0 + b1) / 2
    cth, sth = torch.cos(th), torch.sin(th)
    # Gravity-frame axes: u = (cos, 0, sin) (the a-axis), vertical e_y, and w = u x e_y = (-sin, 0, cos),
    # which is exactly the b-axis; [u, e_y, w] is a proper rotation (det +1).
    u = torch.stack([cth, torch.zeros_like(cth), sth], -1)
    ey = torch.tensor([0.0, 1.0, 0.0], dtype=c.dtype, device=c.device).expand_as(u)
    w = torch.linalg.cross(u, ey)
    center_g = torch.stack([ca * cth - cb * sth, (y0 + y1) / 2, ca * sth + cb * cth], -1)
    R_g = torch.stack([u, ey, w], dim=-1)
    sizes = torch.stack([a1 - a0, y1 - y0, b1 - b0], -1)
    c_cam = center_g @ Tg.T
    R_cam = Tg[None] @ R_g
    return c_cam, sizes, R_cam


# ----------------------------------------------------------------------------- rendering
@dataclass
class RenderParams:
    width: int = NATIVE_W
    height: int = NATIVE_H
    depth_tol: float = 0.05          # metres; occlusion tolerance against FARO depth
    invalid_depth_visible: bool = True  # pixels with no FARO depth (0) count as visible
    near: float = 1e-3
    chunk: int = 4


def pixel_rays(K, W, H, device):
    u = torch.arange(W, device=device, dtype=torch.float32) + 0.5
    v = torch.arange(H, device=device, dtype=torch.float32) + 0.5
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    x = (uu - K[0, 2]) / K[0, 0]
    y = (vv - K[1, 2]) / K[1, 1]
    return torch.stack([x, y, torch.ones_like(x)], -1).reshape(-1, 3)   # z = 1 -> t is z-depth


def resample_depth(depth, K_depth, K_target, W, H):
    """Nearest-neighbour FARO depth on the target pixel grid (same pose, different intrinsics)."""
    dev = depth.device
    u = torch.arange(W, device=dev, dtype=torch.float32) + 0.5
    v = torch.arange(H, device=dev, dtype=torch.float32) + 0.5
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    x = (uu - K_target[0, 2]) / K_target[0, 0]
    y = (vv - K_target[1, 2]) / K_target[1, 1]
    su = torch.floor(x * K_depth[0, 0] + K_depth[0, 2]).long()
    sv = torch.floor(y * K_depth[1, 1] + K_depth[1, 2]).long()
    h, w = depth.shape
    ok = (su >= 0) & (su < w) & (sv >= 0) & (sv < h)
    out = torch.zeros((H, W), device=dev, dtype=depth.dtype)
    out[ok] = depth[sv[ok], su[ok]]
    return out


def render_boxes(c, s, R, K, scene_depth, p: RenderParams):
    """Per box: hit/visible pixel counts, frustum-cut and scene-cut local extents, 2D boxes.

    Returns dict of tensors with leading dim N. Extents are (N, 3) lo/hi in the box frame;
    NaN when no pixel qualifies."""
    dev = c.device
    rays = pixel_rays(K, p.width, p.height, dev)                       # (P, 3)
    D = scene_depth.reshape(-1) if scene_depth is not None else None
    N = len(c)
    out = {k: torch.full((N, 3), float("nan"), device=dev) for k in ("f_lo", "f_hi", "v_lo", "v_hi")}
    out.update({k: torch.zeros(N, device=dev) for k in ("n_hit", "n_vis")})
    out.update({k: torch.full((N, 4), float("nan"), device=dev) for k in ("bbox_hit", "bbox_vis")})
    W = p.width
    pix = torch.arange(rays.shape[0], device=dev)
    pu, pv = (pix % W).float(), (pix // W).float()
    for st in range(0, N, p.chunk):
        sl = slice(st, min(N, st + p.chunk))
        Rt = R[sl].transpose(1, 2)                                     # (B,3,3)
        dl = torch.einsum("bij,pj->bpi", Rt, rays)                     # local directions (B,P,3)
        ol = -(Rt @ c[sl, :, None])[..., 0]                            # local origin (B,3)
        half = s[sl] / 2
        inv = 1.0 / torch.where(dl.abs() < 1e-12, torch.full_like(dl, 1e-12), dl)
        t1 = (-half[:, None, :] - ol[:, None, :]) * inv
        t2 = (half[:, None, :] - ol[:, None, :]) * inv
        tmin = torch.minimum(t1, t2).max(-1).values
        tmax = torch.maximum(t1, t2).min(-1).values
        t_in = tmin.clamp_min(p.near)
        hit = tmax > t_in
        if D is not None:
            Db = D[None].expand_as(t_in)
            valid = Db > 0
            vis = hit & torch.where(valid, t_in <= Db + p.depth_tol, torch.full_like(hit, p.invalid_depth_visible))
            t_out_v = torch.where(valid, torch.minimum(tmax, Db + p.depth_tol), tmax)
        else:
            vis, t_out_v = hit, tmax
        for b in range(t_in.shape[0]):
            n = st + b
            h = hit[b]
            out["n_hit"][n] = h.sum()
            if h.any():
                pts = torch.cat([ol[b] + t_in[b, h, None] * dl[b, h], ol[b] + tmax[b, h, None] * dl[b, h]])
                out["f_lo"][n], out["f_hi"][n] = pts.min(0).values, pts.max(0).values
                out["bbox_hit"][n] = torch.stack([pu[h].min(), pv[h].min(), pu[h].max() + 1, pv[h].max() + 1])
            v = vis[b]
            out["n_vis"][n] = v.sum()
            if v.any():
                pts = torch.cat([ol[b] + t_in[b, v, None] * dl[b, v], ol[b] + t_out_v[b, v, None] * dl[b, v]])
                out["v_lo"][n], out["v_hi"][n] = pts.min(0).values, pts.max(0).values
                out["bbox_vis"][n] = torch.stack([pu[v].min(), pv[v].min(), pu[v].max() + 1, pv[v].max() + 1])
    return out


def cut_box(c, s, R, lo, hi):
    """Sub-box of (c, s, R) spanning local [lo, hi] (clamped to the box)."""
    lo = torch.maximum(lo, -s / 2)
    hi = torch.minimum(hi, s / 2)
    mid = (lo + hi) / 2
    return c + (R @ mid[..., None])[..., 0], (hi - lo).clamp_min(0), R


BORDER_PX = 4  # released box_2d_rend never extends past 4 native pixels from the image border


@dataclass
class LabelConfig:
    """Unspecified parts of the paper's pipeline, fit against released labels (fit_label_pipeline.py)."""
    margin: float = 0.0                   # frustum enlarged by this fraction of the image size per side
    depth_tol: float = 0.05               # occlusion tolerance (m) against FARO depth
    min_frustum_vol_frac: float = 0.0     # drop boxes whose in-frustum volume fraction is below this
    min_visible_pixel_frac: float = 0.0   # drop boxes whose visible/rendered pixel fraction is below this
    cut: str = "frustum+occl"             # "uncut" | "frustum" | "frustum+occl"


def generate_frame_labels(fr, world, world_t, cfg: LabelConfig, long_side=NATIVE_W, device="cuda"):
    """Per-frame labels for one frame from world boxes + registered pose + FARO depth.

    Args:
        fr: one frame from load_capture().
        world: world instance dicts; world_t: (positions, scales, rotations) tensors on `device`.
    Returns:
        dict(ids, center, sizes, R (camera frame, gravity-aligned, axis 1 vertical),
             box_2d_rend (xyxy at 1024-long-side resolution), Tg).
    """
    dev = torch.device(device)
    cw, sw, Rw = world_t
    RT = torch.tensor(fr["gt/RT.json"], dtype=torch.float32, device=dev)
    Rwc, t = RT[:3, :3], RT[:3, 3]
    Tg = torch.tensor(fr["wide/T_gravity.json"], dtype=torch.float32, device=dev)
    c, s, R = gravity_enclose((cw - t) @ Rwc, sw, Rwc.T[None] @ Rw, Tg)            # step 1 (+ gravity enclose)
    W, H, K, mw, mh = native_canvas(fr, long_side=long_side, margin=cfg.margin)
    K = K.to(dev)
    depth = resample_depth(torch.tensor(fr["gt/depth.png"], device=dev),
                           torch.tensor(fr["gt/depth/K.json"], dtype=torch.float32, device=dev), K, W, H)
    front = (box_corners(c, s, R)[..., 2] > 1e-3).any(-1)                            # step 2 (pre-cull)
    idx = torch.where(front)[0]
    r = render_boxes(c[idx], s[idx], R[idx], K, depth, RenderParams(width=W, height=H, depth_tol=cfg.depth_tol, chunk=4))
    hit = r["n_hit"] > 0                                                             # step 2/3
    sel, h = idx[hit], torch.where(hit)[0]
    vol = s[sel].prod(-1).clamp_min(1e-12)
    cf, sf, Rf = cut_box(c[sel], s[sel], R[sel], r["f_lo"][h], r["f_hi"][h])         # step 4
    cv, sv, Rv = cut_box(c[sel], s[sel], R[sel], r["v_lo"][h], r["v_hi"][h])         # steps 5/6
    keep = ((sf.prod(-1) / vol >= cfg.min_frustum_vol_frac)                         # step 7
            & (r["n_vis"][h] / r["n_hit"][h] >= cfg.min_visible_pixel_frac) & (r["n_vis"][h] > 0))
    box = {"uncut": (c[sel], s[sel], R[sel]), "frustum": (cf, sf, Rf), "frustum+occl": (cv, sv, Rv)}[cfg.cut]
    k = torch.where(keep)[0]
    # 2D box of the visible mask inside the real image (margin removed, 4 px border), at 1024 long side.
    bw, bh = W - 2 * mw, H - 2 * mh
    border = BORDER_PX * long_side / NATIVE_W
    bb = r["bbox_vis"][h][k].clone()
    bb[:, [0, 2]] -= mw
    bb[:, [1, 3]] -= mh
    bb[:, [0, 1]] = bb[:, [0, 1]].clamp_min(border)
    bb[:, 2] = bb[:, 2].clamp_max(bw - border)
    bb[:, 3] = bb[:, 3].clamp_max(bh - border)
    n_hit = r["n_hit"][h][k]
    return dict(ids=[world[i]["id"] for i in sel[k].tolist()], center=box[0][k], sizes=box[1][k], R=box[2][k],
                box_2d_rend=bb * 1024.0 / long_side, Tg=Tg,
                # selection features of the returned boxes (pixel counts at native 1920 long side)
                f_frac=(sf.prod(-1) / vol)[k], v_frac=torch.nan_to_num(sv.prod(-1) / vol, nan=0.0)[k],
                pix_vis=r["n_vis"][h][k] / n_hit, n_hit=n_hit * (NATIVE_W / long_side) ** 2)
