"""Run a released CuTR checkpoint over CA-1M tars and dump raw predictions + GT per capture.

Evaluation is done separately (scripts/evaluate.py) so protocol choices never require
re-running the model.

Examples:
  python -I repro/scripts/run_inference.py --model models/cutr_rgbd.pth --out runs/rgbd_arkit
  python -I repro/scripts/run_inference.py --model models/cutr_rgb.pth  --out runs/rgb
  python -I repro/scripts/run_inference.py --model models/cutr_rgbd.pth --depth-source gt --out runs/rgbd_faro
  python -I repro/scripts/run_inference.py --model models/cutr_rgbd.pth --rgb-scale 0.5 --out runs/rgbd_rgb512
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

REPO = Path(__file__).resolve().parents[2] / "ml-cubifyanything"
sys.path.insert(0, str(REPO))

from cubifyanything.cubify_transformer import make_cubify_transformer  # noqa: E402
from cubifyanything.dataset import CubifyAnythingDataset  # noqa: E402
from cubifyanything.measurement import DepthMeasurementInfo  # noqa: E402
from cubifyanything.preprocessor import Augmentor, Preprocessor  # noqa: E402


def set_precision(precision: str):
    """fp32: exact IEEE fp32 matmuls. tf32: tensor-core matmuls with fp32 accumulate (validated
    against fp32 on a subset, see README). bf16: autocast."""
    allow = precision in ("tf32", "bf16")
    torch.backends.cuda.matmul.allow_tf32 = allow
    torch.backends.cudnn.allow_tf32 = allow


class RawCA1M(CubifyAnythingDataset):
    """Official reader + raw per-frame instance JSON (box_2d_rend etc.) in meta.

    Frames with zero GT instances are skipped (the paper's frame definition requires >= 1 GT;
    the official reader also cannot parse empty frames)."""

    def _map_sample(self, sample):
        if sample["__key__"].endswith("/world"):
            return super()._map_sample(sample)
        raw = json.loads(sample["wide/instances"].decode("utf-8"))
        if len(raw) == 0:
            return None
        result = super()._map_sample(sample)
        result["meta"]["instances_raw"] = raw
        return result

    def _map_samples(self, samples):
        for sample in samples:
            if sample["__key__"].endswith("/world"):
                continue
            out = self._map_sample(sample)
            if out is not None:
                yield out


def resample_gt_depth_to_wide(gt_depth, K_gt, K_target, target_size):
    """Nearest-neighbour resample of FARO GT depth (rendered with gt intrinsics) onto a grid
    with the RGB ('wide') intrinsics. Same pose -> z-depth values carry over unchanged."""
    w, h = target_size
    v, u = torch.meshgrid(torch.arange(h, dtype=torch.float64), torch.arange(w, dtype=torch.float64), indexing="ij")
    pix = torch.stack([u, v, torch.ones_like(u)], dim=-1).reshape(-1, 3).T
    src = (K_gt.double() @ torch.linalg.inv(K_target.double()) @ pix).T
    su = src[:, 0].round().long()
    sv = src[:, 1].round().long()
    H, W = gt_depth.shape
    ok = (su >= 0) & (su < W) & (sv >= 0) & (sv < H)
    out = torch.zeros(h * w, dtype=gt_depth.dtype)
    out[ok] = gt_depth[sv[ok], su[ok]]
    return out.reshape(h, w)


class FrameStream(IterableDataset):
    def __init__(self, tar_paths, is_depth_model, depth_source, rgb_scale, gt_depth_scale, every_nth, gt_depth_fill="none"):
        self.tar_paths = list(tar_paths)
        self.is_depth_model = is_depth_model
        self.depth_source = depth_source
        # Scales (not sizes): frames are pre-rotated upright, so captures may be portrait (768x1024),
        # landscape (1024x768) or switch mid-capture.
        self.rgb_scale = rgb_scale
        self.gt_depth_scale = gt_depth_scale
        self.gt_depth_fill = gt_depth_fill  # "arkit": fill unregistered (0) FARO pixels with ARKit depth
        self.every_nth = every_nth
        keys = ("wide/image", "wide/depth") if is_depth_model else ("wide/image",)
        # Upstream Augmentor matches os.path.join(sensor, measurement): use the native separator (Windows).
        self.augmentor = Augmentor(tuple(os.path.join(*k.split("/")) for k in keys))

    def _modify(self, sample):
        info = sample["sensor_info"]
        if self.rgb_scale != 1.0:
            w, h = info.wide.image.size
            new_size = (int(round(w * self.rgb_scale)), int(round(h * self.rgb_scale)))
            img = sample["wide"]["image"].float()
            img = F.interpolate(img, size=(new_size[1], new_size[0]), mode="bilinear", antialias=True, align_corners=False)
            sample["wide"]["image"] = img.round().clamp(0, 255).to(torch.uint8)
            info.wide.image = info.wide.image.resize(new_size)
        if self.is_depth_model and self.depth_source == "gt":
            nw, nh = info.gt.depth.size  # native FARO depth size, already in the frame's orientation
            gw, gh = int(round(nw * self.gt_depth_scale)), int(round(nh * self.gt_depth_scale))
            # wide K expressed at the target depth resolution (same convention as ImageMeasurementInfo.rescale).
            K_t = info.wide.image.K[-1].clone()
            scale = gw / info.wide.image.size[0]
            assert abs(gh / info.wide.image.size[1] - scale) < 1e-3, "depth/image aspect mismatch"
            K_t[:2, :] *= scale
            depth = resample_gt_depth_to_wide(sample["gt"]["depth"][-1], info.gt.depth.K[-1], K_t, (gw, gh))
            if self.gt_depth_fill == "arkit":  # diagnostic: ARKit depth (same wide camera) upsampled into the holes
                ak = F.interpolate(sample["wide"]["depth"][-1].float()[None, None], size=(gh, gw), mode="nearest")[0, 0]
                hole = depth <= 0
                depth[hole] = ak[hole].to(depth.dtype)
            sample["wide"]["depth"] = depth[None]
            info.wide.depth = DepthMeasurementInfo(size=(gw, gh), K=K_t[None])
        return sample

    def __iter__(self):
        wi = get_worker_info()
        paths = self.tar_paths[wi.id::wi.num_workers] if wi is not None else self.tar_paths
        for path in paths:
            video_id = int(Path(path).stem.split("-")[-1])
            ds = RawCA1M([os.path.relpath(path).replace(os.sep, "/")], load_arkit_depth=(self.is_depth_model and self.depth_source == "arkit") or (self.depth_source == "gt"))
            n = 0
            for i, sample in enumerate(ds):
                if i % self.every_nth:
                    continue
                raw = sample["meta"].pop("instances_raw")
                info = sample["sensor_info"]
                gt = dict(
                    position=np.array([b["position"] for b in raw], dtype=np.float32),
                    scale=np.array([b["scale"] for b in raw], dtype=np.float32),
                    R=np.array([b["R"] for b in raw], dtype=np.float32),
                    box_2d_rend=np.array([b["box_2d_rend"] for b in raw], dtype=np.float32),
                    box_2d_proj=np.array([b["box_2d_proj"] for b in raw], dtype=np.float32),
                    ids=np.array([b["id"] for b in raw]),
                    T_gravity=info.wide.T_gravity[-1].numpy().astype(np.float32),
                    K_image=info.wide.image.K[-1].numpy().astype(np.float32),
                    K_gt=info.gt.depth.K[-1].numpy().astype(np.float32) if info.has("gt") else np.eye(3, dtype=np.float32),
                    image_size=np.array(info.wide.image.size),
                )
                sample = self._modify(sample)
                packaged = self.augmentor.package(sample)
                yield dict(kind="frame", video_id=video_id, timestamp=sample["meta"]["timestamp"],
                           packaged=packaged, gt=gt, model_image_size=np.array(info.wide.image.size))
                n += 1
            yield dict(kind="end", video_id=video_id, num_frames=n)


def move_input_to_device(batched_input, device):
    def mv(x):
        try:
            return x.to(device)
        except Exception:
            return x
    return {name: {name_: mv(m) for name_, m in s.items()} for name, s in batched_input.items()}


def stack_frames(frames):
    """List of per-frame dicts -> flat arrays + offsets (ragged)."""
    out = {}
    out["timestamps"] = np.array([f["timestamp"] for f in frames], dtype=np.float64)
    for prefix, key_list in [("pred", ["scores", "classes", "boxes_2d", "center", "sizes", "R"]),
                             ("gt", ["position", "scale", "R", "box_2d_rend", "box_2d_proj", "ids"])]:
        counts = np.array([len(f[prefix]["scores" if prefix == "pred" else "position"]) for f in frames], dtype=np.int64)
        out[f"{prefix}_offsets"] = np.concatenate([[0], np.cumsum(counts)])
        for k in key_list:
            out[f"{prefix}_{k}"] = np.concatenate([f[prefix][k] for f in frames], axis=0)
    for k in ["T_gravity", "K_image", "K_gt", "image_size", "model_image_size"]:
        out[k] = np.stack([f["meta"][k] for f in frames])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/ca1m/val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth-source", default="arkit", choices=["arkit", "gt"])
    ap.add_argument("--rgb-scale", type=float, default=1.0, help="RGB input scale (0.5 -> 512x384 / 384x512)")
    ap.add_argument("--gt-depth-scale", type=float, default=1.0, help="scale of the native 512x384 FARO depth fed to the model")
    ap.add_argument("--gt-depth-fill", default="none", choices=["none", "arkit"],
                    help="diagnostic: fill unregistered FARO pixels with ARKit depth instead of the upstream mean fill")
    ap.add_argument("--every-nth", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-videos", type=int, default=None)
    ap.add_argument("--video-ids", nargs="+", default=None)
    ap.add_argument("--max-frames", type=int, default=None, help="debug: stop after N frames")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "tf32", "bf16"])
    args = ap.parse_args()
    set_precision(args.precision)

    out_dir = Path(args.out)
    (out_dir / "preds").mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.model, map_location="cpu")["model"]
    dim = ckpt["backbone.0.patch_embed.proj.weight"].shape[0]
    is_depth_model = any(k.startswith("backbone.0.patch_embed_depth.") for k in ckpt)
    model = make_cubify_transformer(dimension=dim, depth_model=is_depth_model).eval()
    model.load_state_dict(ckpt)
    model = model.to(args.device)

    tars = sorted(glob.glob(os.path.join(args.data, "ca1m-*.tar")))
    if args.video_ids:
        tars = [t for t in tars if Path(t).stem.split("-")[-1] in set(args.video_ids)]
    if args.limit_videos:
        tars = tars[: args.limit_videos]
    todo = [t for t in tars if not (out_dir / "preds" / f"{Path(t).stem.split('-')[-1]}.npz").exists()]

    config = dict(vars(args), is_depth_model=is_depth_model, backbone_dim=int(dim), num_tars=len(tars),
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"model dim={dim} depth={is_depth_model}; {len(todo)}/{len(tars)} captures to process", flush=True)
    if not todo:
        return

    stream = FrameStream(todo, is_depth_model, args.depth_source,
                         args.rgb_scale, args.gt_depth_scale, args.every_nth, args.gt_depth_fill)
    loader = DataLoader(stream, batch_size=None, num_workers=min(args.workers, len(todo)),
                        prefetch_factor=4 if args.workers else None, persistent_workers=False)
    preprocessor = Preprocessor()

    buffers, done_videos, total_frames = {}, 0, 0
    t0 = time.time()
    for item in loader:
        if item["kind"] == "end":
            frames = buffers.pop(item["video_id"], [])
            if frames:
                np.savez_compressed(out_dir / "preds" / f"{item['video_id']}.npz", **stack_frames(frames))
            done_videos += 1
            el = time.time() - t0
            print(f"[{done_videos}/{len(todo)}] video {item['video_id']}: {len(frames)} frames | "
                  f"total {total_frames} frames, {total_frames / el:.2f} fps, elapsed {el / 60:.1f} min", flush=True)
            continue

        packaged = move_input_to_device(item["packaged"], args.device)
        batched = preprocessor.preprocess([packaged])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            pred = model(batched)[0]
        b3d = pred.pred_boxes_3d
        frame = dict(
            timestamp=item["timestamp"],
            pred=dict(
                scores=pred.scores.float().cpu().numpy(),
                classes=pred.pred_classes.cpu().numpy().astype(np.int8),
                boxes_2d=pred.pred_boxes.float().cpu().numpy(),
                center=b3d.tensor[:, :3].float().cpu().numpy(),
                sizes=b3d.tensor[:, 3:6].float().cpu().numpy(),
                R=b3d.R.float().cpu().numpy()),
            gt={k: item["gt"][k] for k in ["position", "scale", "R", "box_2d_rend", "box_2d_proj", "ids"]},
            meta=dict(T_gravity=item["gt"]["T_gravity"], K_image=item["gt"]["K_image"], K_gt=item["gt"]["K_gt"],
                      image_size=item["gt"]["image_size"], model_image_size=item["model_image_size"]))
        buffers.setdefault(item["video_id"], []).append(frame)
        total_frames += 1
        if args.max_frames and total_frames >= args.max_frames:
            el = time.time() - t0
            print(f"stopping after {total_frames} frames: {total_frames / el:.2f} fps", flush=True)
            for vid, frames in buffers.items():
                np.savez_compressed(out_dir / "preds" / f"{vid}_partial.npz", **stack_frames(frames))
            return

    el = time.time() - t0
    print(f"DONE {total_frames} frames in {el / 60:.1f} min ({total_frames / max(el, 1e-9):.2f} fps)", flush=True)


if __name__ == "__main__":
    main()
