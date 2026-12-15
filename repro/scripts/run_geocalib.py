"""Download official GeoCalib assets, install project-local dependencies and run CuTR."""
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/cvg/GeoCalib"


def fetch(url, dest):
    if dest.is_file() and dest.stat().st_size:
        return
    print(f"Downloading {url}", flush=True)
    with urlopen(url, timeout=90) as response, tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        partial = Path(tmp) / dest.name
        with partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        size = response.headers.get("Content-Length")
        if not partial.stat().st_size or (size and partial.stat().st_size != int(size)):
            raise OSError(f"Incomplete download of {dest}")
        if response.headers.get_content_type() == "text/html" or (
            dest.suffix == ".zip" and not zipfile.is_zipfile(partial)
        ):
            raise ValueError(f"Unexpected download format for {dest}")
        partial.replace(dest)


def main():
    os.chdir(ROOT)
    weights = Path("models/geocalib-pinhole.tar")
    source = Path("models/GeoCalib-main.zip")
    deps = ROOT / "repro/.deps/geocalib_deps"
    fetch(f"{REPO}/releases/download/v1.0/geocalib-pinhole.tar", weights)
    fetch(f"{REPO}/archive/refs/heads/main.zip", source)
    sys.path.append(str(deps))
    if not (deps / "geocalib/__init__.py").exists():
        # Reuse CuTR's existing torch, torchvision, numpy and matplotlib.
        subprocess.run([sys.executable, "-I", "-m", "pip", "install", "--target", str(deps),
                        "--no-deps", str(source), "opencv-python", "kornia", "kornia-rs"], check=True)
    script = ROOT / "repro/scripts/predict_images.py"
    sys.argv = [str(script), "data/online_images", "--score-thresh", "0.5",
                "--geocalib", str(weights), "--out", "runs/geocalib"]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    try:
        main()
    except OSError as exc:
        sys.exit(f"GeoCalib setup or execution failed: {exc}")
