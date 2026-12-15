"""Run the 10-photo metric-depth experiment, preserving the original RGB results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen
import shutil

ROOT = Path(__file__).resolve().parents[2]
MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
WEIGHTS = ROOT / "models" / MODEL.split("/")[-1]
OUT = ROOT / "runs/metric_rgbd"
DEPTH = OUT / "depth"
DEPS = ROOT / "repro/.deps/depth_deps"


def prepare():
    WEIGHTS.mkdir(exist_ok=True)
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        dest = WEIGHTS / name
        if dest.is_file() and dest.stat().st_size:
            continue
        print(f"Downloading {MODEL}/{name}", flush=True)
        tmp = dest.with_suffix(".part")
        with urlopen(f"https://huggingface.co/{MODEL}/resolve/main/{name}", timeout=120) as r:
            if r.headers.get_content_type() == "text/html":
                raise ValueError(f"Unexpected HTML for {name}")
            with tmp.open("wb") as stream:
                shutil.copyfileobj(r, stream)
            size = r.headers.get("Content-Length")
            if size and int(size) != tmp.stat().st_size:
                raise ValueError(f"Incomplete download of {name}")
        if name.endswith(".json"):
            json.loads(tmp.read_text(encoding="utf8"))
        else:
            from safetensors import safe_open
            with safe_open(str(tmp), framework="pt") as f:
                assert f.keys()
        tmp.replace(dest)
    if not (DEPS / "transformers/__init__.py").exists():
        subprocess.run([sys.executable, "-I", "-m", "pip", "install", "--target", str(DEPS),
                        "transformers==4.57.3", "numpy==2.4.6"], check=True)


def estimate():
    sys.path.insert(0, str(DEPS))
    import torch
    import numpy as np
    from PIL import Image, ImageOps
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    from matplotlib import colormaps
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(str(WEIGHTS), local_files_only=True, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(str(WEIGHTS), local_files_only=True,
                                                         use_safetensors=True).eval().to(device)
    if model.config.depth_estimation_type != "metric":
        raise ValueError("A metric checkpoint is required")
    DEPTH.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path("data/online_images").glob("*.jpg")):
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        scale = 1024 / max(img.size)
        img = img.resize(tuple(round(x*scale) for x in img.size), Image.LANCZOS)
        with torch.inference_mode():
            batch = processor(images=img, return_tensors="pt").to(device)
            raw = model(**batch).predicted_depth
            z = torch.nn.functional.interpolate(raw[:, None], img.size[::-1], mode="bilinear",
                                                 align_corners=False)[0, 0].cpu().numpy()
        if not np.isfinite(z).all() or z.min() <= 0:
            raise ValueError(f"Invalid depth for {p.name}")
        np.save(DEPTH / (p.stem+".npy"), z)
        lo, hi = np.percentile(z, [1, 99])
        viz = colormaps["inferno_r"]((z-lo)/max(hi-lo, 1e-6), bytes=True)
        Image.fromarray(viz).save(DEPTH / (p.stem+".png"))
        print(f"{p.name}: depth P01-P99 = {lo:.2f}-{hi:.2f} m", flush=True)


def compare(base=Path("runs/geocalib_tilt"), prefix="", labels=("RGB", "RGB-D")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import numpy as np
    from compare_gravity import overlaps
    def read(path):
        return json.loads((path / "predictions.json").read_text(encoding="utf8"))
    pairs = list(zip(read(base), read(OUT), strict=True))
    def plot(rows, name):
        fig, axes = plt.subplots(len(rows), 2, figsize=(15, 3.45*len(rows)), layout="constrained")
        for axrow, pair in zip(axes, rows):
            for ax, folder, label, row in zip(axrow, (base, OUT), labels, pair):
                if row["score_thresh"] == .45:
                    folder = folder / "bedroom45"
                ax.imshow(Image.open(folder / (Path(row["file"]).stem+"_pred.jpg")))
                ax.set_title(label + " | " + row["file"])
                ax.axis("off")
        fig.savefig(OUT / (prefix+name), dpi=130)
        plt.close(fig)
    a_name,b_name = (s.lower().replace("-", "") for s in labels)
    lines = [f"file,{a_name}_count,{b_name}_count,{a_name}_projection_iou,{b_name}_projection_iou"]
    for a, b in pairs:
        for key in ("file", "K", "image_size", "score_thresh", "min_area"):
            assert a[key] == b[key], key
        for key in ("pitch_deg","roll_deg"):
            assert a["gravity"][key] == b["gravity"][key]
        values = [np.nanmean(overlaps(x)) if x["n_boxes"] else float("nan") for x in (a,b)]
        lines.append(f"{a['file']},{a['n_boxes']},{b['n_boxes']},{values[0]:.4f},{values[1]:.4f}")
    (OUT/(prefix+"comparison.csv")).write_text("\n".join(lines)+"\n",encoding="utf8")
    plot(pairs, "compare.jpg")
    plot([pairs[9], (read(base/"bedroom45")[0],read(OUT/"bedroom45")[0])], "focus.jpg")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("small", "base", "large"), default="small")
    size = parser.parse_args().size
    if size != "small":
        MODEL = f"depth-anything/Depth-Anything-V2-Metric-Indoor-{size.title()}-hf"
        WEIGHTS = ROOT / "models" / MODEL.split("/")[-1]
        OUT = ROOT / "runs" / f"metric_rgbd_{size}"
        DEPTH = OUT / "depth"
    os.chdir(ROOT)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        prepare()
    except OSError as e:
        sys.exit(f"Depth model setup failed: {e}")
    estimate()
    for src, out, threshold in [("data/online_images", OUT, ".5"), ("runs/bedroom/input", OUT/"bedroom45", ".45")]:
        subprocess.run([sys.executable, "-I", "repro/scripts/predict_images.py", src, "--out", str(out),
                        "--model", "models/cutr_rgbd.pth", "--depth-dir", str(DEPTH),
                        "--reuse-geocalib", "runs/geocalib/predictions.json", "--keep-focal",
                        "--score-thresh", threshold], check=True)
    compare()
    small = Path("runs/metric_rgbd")
    if size != "small" and (small/"bedroom45/predictions.json").exists():
        compare(small, "vs_small_", ("Small", size.title()))
