"""Run a released CuTR checkpoint on arbitrary photos and draw the predicted 3D boxes.

Qualitative demo only: there is no ground truth, and two inputs the model needs are not in an ordinary
photo, so they are assumed:
  * Intrinsics: pinhole, principal point at the image center, focal length from the 35 mm-equivalent
    focal length (credits.json: EXIF FocalLengthIn35mmFilm, or EXIF FocalLength x sensor crop factor);
    --default-f35 when unknown. The focal length sets the metric scale of the 3D boxes; their overlay on
    the image is consistent with any choice, since the same K is used to project them back.
  * Gravity: level by default. Optional line fitting or GeoCalib estimates camera tilt.
    --geocalib also replaces the EXIF focal length with a pinhole estimate.

Input is resized to a 1024 px long side, as the upstream streaming demo does for RGB-only models.
Each output figure shows the photo with projected 3D boxes and a top-down view in metres.

  python -I repro/scripts/predict_images.py data/online_images --model models/cutr_rgb.pth --out runs/online_demo
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

REPO = Path(__file__).resolve().parents[2] / "ml-cubifyanything"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cubifyanything.cubify_transformer import make_cubify_transformer  # noqa: E402
from cubifyanything.measurement import ImageMeasurementInfo, DepthMeasurementInfo  # noqa: E402
from cubifyanything.preprocessor import Augmentor, Preprocessor  # noqa: E402
from cubifyanything.sensor import PosedSensorInfo, SensorArrayInfo  # noqa: E402
from run_inference import move_input_to_device, set_precision  # noqa: E402

LONG_SIDE = 1024
DIAG_35MM = float(np.hypot(36.0, 24.0))  # 43.27 mm
# corner order of GeneralInstance3DBoxes.corners: 0-3 one face (x -/+, y -/+), 4-7 the opposite face
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
NEAR = 0.05


def palette(n):
    cmap = plt.get_cmap("tab10")
    return [tuple(int(255 * c) for c in cmap(i % 10)[:3]) for i in range(n)]


def make_sample(img: Image.Image, f35: float):
    w, h = img.size
    f = f35 * float(np.hypot(w, h)) / DIAG_35MM
    K = torch.tensor([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])
    wide = PosedSensorInfo()
    wide.image = ImageMeasurementInfo(size=(w, h), K=K[None])
    wide.RT = torch.eye(4)[None]
    wide.T_gravity = torch.eye(3)[None]  # level camera
    info = SensorArrayInfo()
    info.wide = wide
    image = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)[None]
    return dict(wide=dict(image=image), sensor_info=info, meta=dict(video_id=0, timestamp=0.0)), K.numpy()


def geocalib_camera(result, size):
    """Convert GeoCalib's camera-frame up vector to CuTR's level-to-camera rotation."""
    up = result["gravity"].vec3d.detach().cpu().numpy().astype(float).reshape(3)
    focal = result["camera"].f.detach().cpu().numpy().reshape(2)
    if not np.isfinite(focal).all() or min(focal) <= 0 or not np.isfinite(up).all():
        raise ValueError("Invalid GeoCalib calibration")
    down = -up
    right = np.cross(down, [0., 0., 1.])
    if np.linalg.norm(right) < 1e-6:
        raise ValueError("Gravity parallel to optical axis")
    right /= np.linalg.norm(right)
    down /= np.linalg.norm(down)
    rotation = np.column_stack((right, down, np.cross(right, down)))
    pitch = np.arctan2(down[2], np.hypot(*down[:2]))
    roll = np.arctan2(-down[0], down[1])
    f35 = float(focal.mean()) * DIAG_35MM / np.hypot(*size)
    return f35, rotation, dict(method="geocalib", fallback=False,
                               pitch_deg=np.degrees(pitch), roll_deg=np.degrees(roll))


def clip_project(p, q, K):
    """Project the 3D segment p-q, clipped to z >= NEAR. Returns two pixel points or None."""
    if p[2] < NEAR and q[2] < NEAR:
        return None
    if p[2] < NEAR or q[2] < NEAR:
        t = (NEAR - p[2]) / (q[2] - p[2])
        r = p + t * (q - p)
        p, q = (r, q) if p[2] < NEAR else (p, r)
    uv = []
    for x in (p, q):
        y = K @ x
        uv.append((y[0] / y[2], y[1] / y[2]))
    return uv


def draw(img, K, corners, scores, colors, out_path, title, rotation):
    w, h = img.size
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw=dict(width_ratios=[w / h * 1.0, 1.0]))
    a0.imshow(img)
    order = np.argsort(-corners[:, :, 2].mean(1))  # far boxes first
    for i in order:
        c = np.array(colors[i]) / 255
        for e in EDGES:
            seg = clip_project(corners[i, e[0]], corners[i, e[1]], K)
            if seg:
                a0.plot([seg[0][0], seg[1][0]], [seg[0][1], seg[1][1]], color=c, lw=2.2)
        top = corners[i, :, 1].argmin()
        uv = K @ corners[i, top]
        if uv[2] > NEAR:  # label at the box's top corner, kept inside the photo
            u = min(max(uv[0] / uv[2], 0), w - 30)
            v = min(max(uv[1] / uv[2], 12), h - 4)
            a0.text(u, v, f"{scores[i]:.2f}", color="white", fontsize=8, clip_on=True,
                    bbox=dict(facecolor=c, edgecolor="none", pad=1.0, alpha=0.85))
    a0.set_xlim(0, w); a0.set_ylim(h, 0); a0.axis("off")
    a0.set_title(title, fontsize=11)

    # Rotate camera coordinates back into the level frame for the footprint.
    corners = corners @ rotation
    zmax = max(4.0, float(np.ceil(corners[:, :, 2].max() + 0.5))) if len(corners) else 6.0
    half_fov = np.arctan(w / 2 / K[0, 0])
    a1.plot([0, -np.tan(half_fov) * zmax], [0, zmax], color="0.6", lw=1, ls="--")
    a1.plot([0, np.tan(half_fov) * zmax], [0, zmax], color="0.6", lw=1, ls="--")
    for i in order:
        fp = corners[i][[0, 1, 5, 4]][:, [0, 2]]
        a1.fill(fp[:, 0], fp[:, 1], color=np.array(colors[i]) / 255, alpha=0.45, lw=1.5, ec=np.array(colors[i]) / 255)
    a1.plot(0, 0, marker="^", ms=12, color="k")
    a1.set_aspect("equal")
    a1.set_xlim(-np.tan(half_fov) * zmax - 0.5, np.tan(half_fov) * zmax + 0.5)
    a1.set_ylim(-0.5, zmax)
    a1.set_xlabel("x (m)"); a1.set_ylabel("distance from camera z (m)")
    a1.grid(True, color="0.85")
    a1.set_title("top-down view (camera at ▲)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image_dir")
    ap.add_argument("--model", default="models/cutr_rgb.pth")
    ap.add_argument("--out")
    ap.add_argument("--score-thresh", type=float, default=0.3)
    ap.add_argument("--long-side", type=int, default=LONG_SIDE, help="Resized longest edge in pixels")
    ap.add_argument("--min-area", type=float, default=0.0,
                    help="Minimum fraction of the photo covered by the predicted 2D rectangle")
    ap.add_argument("--default-f35", type=float, default=26.0, help="35 mm-equivalent focal length when unknown")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vertical-gravity", action="store_true", help="Estimate tilt from vertical lines (OpenCV)")
    ap.add_argument("--adaptive-gravity", action="store_true", help="Estimate tilt and retry weak vertical fits")
    ap.add_argument("--geocalib", nargs="?", const="pinhole", metavar="WEIGHTS",
                    help="Estimate focal length and gravity using GeoCalib (optional local checkpoint)")
    ap.add_argument("--reuse-geocalib", type=Path, help="Reuse GeoCalib predictions.json for the same photos")
    ap.add_argument("--keep-focal", action="store_true", help="Use GeoCalib tilt with EXIF/default focal length")
    ap.add_argument("--depth-dir", type=Path, help="Aligned metric z-depth maps, <photo stem>.npy in metres")
    ap.add_argument("--depth-ratio",type=int,choices=(1,2,4),default=4)
    ap.add_argument("--depth-prefilter",type=int,default=1,choices=(1,2,4))
    ap.add_argument("--no-plots",action="store_true")
    args = ap.parse_args()
    if args.depth_dir and not args.out:
        args.out = "runs/online_rgbd"
    if args.keep_focal and not (args.geocalib or args.reuse_geocalib):
        ap.error("--keep-focal requires GeoCalib")
    if args.keep_focal and not args.out:
        args.out = "runs/geocalib_tilt"
    args.vertical_gravity |= args.adaptive_gravity
    if args.reuse_geocalib:
        if args.geocalib or args.vertical_gravity:
            ap.error("Choose one calibration source")
        saved = {r["file"]: r for r in json.loads(args.reuse_geocalib.read_text(encoding="utf-8"))}
        args.out = args.out or "runs/geocalib_replay"
        if (Path(args.out) / "predictions.json").resolve() == args.reuse_geocalib.resolve():
            ap.error("Choose an output directory separate from the calibration source")
    if args.geocalib and args.vertical_gravity:
        ap.error("Use either GeoCalib or vertical lines")
    if args.out is None:
        args.out = "runs/geocalib" if args.geocalib else "runs/online_demo"
    preprocessor = Preprocessor()
    max_side = max(preprocessor.square_pad)
    if not 1 <= args.long_side <= max_side or not 0 <= args.score_thresh <= 1:
        ap.error(f"Expected --long-side in [1, {max_side}] and --score-thresh in [0, 1]")
    if not 0 <= args.min_area <= 1:
        ap.error("Expected --min-area in [0, 1]")
    set_precision("fp32")
    if args.geocalib:
        try:
            from geocalib import GeoCalib
        except ImportError as exc:
            ap.error(f"GeoCalib unavailable ({exc}). Install https://github.com/cvg/GeoCalib")
        calibrator = GeoCalib(weights=args.geocalib).eval().to(args.device)
    src, out = Path(args.image_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    credits = {c["file"]: c for c in json.loads((src / "credits.json").read_text(encoding="utf-8"))}

    ckpt = torch.load(args.model, map_location="cpu")["model"]
    dim = ckpt["backbone.0.patch_embed.proj.weight"].shape[0]
    is_depth = any(k.startswith("backbone.0.patch_embed_depth.") for k in ckpt)
    if is_depth != bool(args.depth_dir):
        ap.error("RGB-D checkpoints require --depth-dir and RGB checkpoints cannot use it")
    model = make_cubify_transformer(dimension=dim, depth_model=is_depth).eval()
    model.load_state_dict(ckpt)
    model = model.to(args.device)
    keys = ["image", "depth"] if is_depth else ["image"]
    augmentor = Augmentor(tuple(os.path.join("wide", key) for key in keys))
    summary = []
    for path in sorted(src.glob("*.jpg")):
        cr = credits.get(path.name, {})
        f35 = cr.get("focal_35mm_used") or cr.get("focal_35mm")
        f35 = float(Fraction(str(f35))) if f35 else args.default_f35  # EXIF may be "24" or "24/1"
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        s = args.long_side / max(img.size)
        img = img.resize((round(img.size[0] * s), round(img.size[1] * s)), Image.LANCZOS)
        original_f35 = f35
        rotation, stats = np.eye(3), {}
        if args.geocalib:
            pixels = torch.from_numpy(np.array(img)).permute(2, 0, 1).to(args.device).float() / 255.
            f35, rotation, stats = geocalib_camera(calibrator.calibrate(pixels), img.size)
        if args.reuse_geocalib:
            from scipy.spatial.transform import Rotation
            row = saved[path.name]
            f35, stats = row["f35"], row["gravity"]
            if stats.get("method") != "geocalib" or list(img.size) != row["image_size"]:
                ap.error(f"Calibration source or image size mismatch for {path.name}")
            rotation = Rotation.from_euler("xz", [stats["pitch_deg"], stats["roll_deg"]], degrees=True).as_matrix()
        if args.keep_focal:
            stats = dict(stats, method="geocalib_tilt", estimated_f35=f35)
            f35 = original_f35
        sample, K = make_sample(img, f35)
        if is_depth:
            z = np.load(args.depth_dir / (path.stem + ".npy"), allow_pickle=False)
            if z.shape != (img.height, img.width) or not np.isfinite(z).all() or z.min() <= 0:
                raise ValueError(f"{path.name}: expected a positive, aligned {img.height} x {img.width} depth map")
            dw, dh = max(1, round(img.width/args.depth_ratio)), max(1, round(img.height/args.depth_ratio))
            raw = torch.from_numpy(z).float()[None,None]
            if args.depth_prefilter > 1:
                raw = torch.nn.functional.interpolate(raw,(dh//args.depth_prefilter,dw//args.depth_prefilter),mode="area")
            sample["wide"]["depth"] = torch.nn.functional.interpolate(
                raw, (dh, dw), mode="area")[0]
            kd = torch.tensor(K)
            kd[0] *= dw / img.width
            kd[1] *= dh / img.height
            sample["sensor_info"].wide.depth = DepthMeasurementInfo(size=(dw, dh), K=kd[None])
        if args.vertical_gravity:
            from vertical_gravity import estimate
            rotation, stats = estimate(img, K, adaptive=args.adaptive_gravity)
        if stats:
            sample["sensor_info"].wide.T_gravity = torch.tensor(rotation, dtype=torch.float32)[None]
            print(stats)
        batched = preprocessor.preprocess([move_input_to_device(augmentor.package(sample), args.device)])
        with torch.no_grad():
            pred = model(batched)[0]
        keep = pred.scores >= args.score_thresh
        if args.min_area:
            wh = (pred.pred_boxes[:, 2:] - pred.pred_boxes[:, :2]).clamp_min(0)
            keep &= wh.prod(dim=1) >= args.min_area * img.width * img.height
        p = pred[keep]
        scores = p.scores.cpu().numpy()
        corners = p.pred_boxes_3d.corners.cpu().numpy() if len(p) else np.zeros((0, 8, 3))
        b = p.pred_boxes_3d.tensor.cpu().numpy() if len(p) else np.zeros((0, 6))
        colors = palette(len(scores))
        title = f"{cr.get('room', path.stem)}: {len(scores)} boxes (score ≥ {args.score_thresh}), f35 = {f35:g} mm"
        if args.min_area:
            title += f", area ≥ {args.min_area:.1%}"
        if stats:
            title += " (level fallback)" if stats["fallback"] else f" (pitch {stats['pitch_deg']:.1f}°, roll {stats['roll_deg']:.1f}°)"
        if not args.no_plots:
            draw(img, K, corners, scores, colors, out / path.name.replace(".jpg", "_pred.jpg"), title, rotation)
        summary.append(dict(file=path.name, f35=f35, n_boxes=int(len(scores)),
                            depth_dir=str(args.depth_dir) if is_depth else None,
                            depth_size=[dw,dh] if is_depth else None, depth_prefilter=args.depth_prefilter,
                            gravity=stats, corners_m=corners.tolist(), boxes_xyxy=p.pred_boxes.cpu().tolist(),
                            K=K.tolist(), image_size=img.size,
                            long_side=args.long_side, score_thresh=args.score_thresh, min_area=args.min_area,
                            all_scores_top10=[round(float(x), 3) for x in pred.scores[:10].cpu()],
                            boxes=[dict(score=round(float(sc), 3), cutr_class_id=cid,
                                        center_m=[round(float(v), 2) for v in bb[:3]],
                                        size_m=[round(float(v), 2) for v in bb[3:6]])
                                   for sc, bb, cid in zip(scores, b, p.pred_classes.cpu().tolist(), strict=True)]))
        print(f"{path.name}: {len(scores)} boxes >= {args.score_thresh}; top scores {summary[-1]['all_scores_top10'][:5]}", flush=True)
    (out / "predictions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
