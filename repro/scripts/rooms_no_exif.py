"""Run CuTR RGB with pinhole GeoCalib from image pixels alone."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indoor100_infer as infer
from predict_images import geocalib_camera, DIAG_35MM

src = infer.root / "runs/rooms100"
out = src / "no_exif"

@torch.no_grad()
def calibrate():
    cache = infer.root / "repro/.deps"
    sys.path.insert(0, str(cache / "lib/GeoCalib-main"))
    sys.path.append(str(Path.home() / "miniconda3/envs/media_agent/Lib/site-packages"))
    from geocalib import GeoCalib
    weights = cache / "geocalib-pinhole.tar"
    if not weights.exists():
        weights = infer.root / "models" / weights.name
    model = GeoCalib(weights=str(weights)).eval().cuda()
    rows, angles = [], {}
    (out/"images").mkdir(parents=True, exist_ok=True)
    for path in sorted((src/"images").glob("*.png")):
        img = Image.open(path).convert("RGB")
        img.info.clear()
        img.save(out/"images"/path.name)
        pixels = torch.from_numpy(np.array(img)).permute(2,0,1).cuda().float()/255.
        f35, R, stats = geocalib_camera(model.calibrate(pixels),img.size)
        w,h = img.size
        f = f35 * np.hypot(w,h) / DIAG_35MM
        K = [[f,0,w/2],[0,f,h/2],[0,0,1]]
        angles[path.stem] = dict(R=R.tolist(),**stats)
        rows.append(dict(name=path.stem,size=img.size,K=K,f35=f35))
        if len(rows)%10 == 0:
            print("GeoCalib",len(rows),flush=True)
    assert len(rows)==100
    (out/"angles.json").write_text(json.dumps(angles,indent=2))
    (out/"sources.json").write_text(json.dumps(rows,indent=2))
    for r in rows:
        (out/"rgb"/(r["name"]+".npz")).unlink(missing_ok=True)

def run():
    infer.set_precision("fp32")
    calibrate()
    torch.cuda.empty_cache()
    infer.work = out
    infer.run(False)

if __name__ == "__main__":
    run()
