"""Isolate focal length with fixed RGB, principal point and cached GeoCalib gravity."""
import csv
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indoor100_infer as infer
import indoor100_eval as ev
from predict_images import DIAG_35MM

src = infer.root / "runs/sun_examples"
out = src / "focal"
cache = infer.root / "repro/.deps"

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

@torch.no_grad()
def estimate(rows):
    sys.path.insert(0, str(cache / "lib/GeoCalib-main"))
    sys.path.append(str(Path.home() / "miniconda3/envs/media_agent/Lib/site-packages"))
    from geocalib import GeoCalib
    weights = cache / "geocalib-pinhole.tar"
    if not weights.exists():
        weights = infer.root / "models" / weights.name
    model = GeoCalib(weights=str(weights)).eval().cuda()
    result = {}
    for row in rows:
        name = row["name"]
        image = Image.open(src / "images" / (name+".png")).convert("RGB")
        inp = torch.from_numpy(np.array(image)).permute(2,0,1).cuda().float()/255.
        f = model.calibrate(inp)["camera"].f.mean().item()
        assert np.isfinite(f) and f > 0
        result[name] = f
        print(name, round(f,1), flush=True)
    return result

def gallery():
    from rooms_review import jpeg
    ev.work = out
    angles = read(out/"angles.json")
    items = []
    with (out/"focal.csv").open() as file:
        values = {row[0]: list(map(float,row[1:4])) for row in list(csv.reader(file))[1:]}
    for row in read(out/"sources.json"):
        name = row["name"]
        angle = angles[name]
        item = dict(name=name, K=row["K"], url=row["url"], origin=row["source"]["scene"],
                    credit="Princeton SUN RGB-D", focal="Kinect v2", focals=values[name],
                    pitch=round(angle["pitch_deg"],1), roll=round(angle["roll_deg"],1),
                    img=jpeg(Image.open(out/"images"/(name+".png"))),
                    gt=dict(v=ev.corners(*ev.gt(row)).round(5).tolist()))
        for key, folder in zip("ABC", ["../rgb","geocalib/rgb","default26/rgb"]):
            s, a, R = ev.load(row, folder, np.array(angle["R"]))
            item[key] = dict(v=ev.corners(a,R).round(5).tolist(), s=s.astype(float).round(7).tolist())
        items.append(item)
    page = Path(__file__).with_name("rooms_template.html").read_text(encoding="utf8")
    (out/"compare.html").write_text(page.replace("RECORDS_HERE",json.dumps(items)),encoding="utf8")

def main():
    out.mkdir(exist_ok=True)
    rows = read(src / "sources.json")
    infer.set_precision("fp32")
    focal = estimate(rows)
    torch.cuda.empty_cache()
    stats = []
    for folder in ("images","gt"):
        shutil.copytree(src/folder, out/folder, dirs_exist_ok=True)
    for file in ("angles.json","sources.json"):
        shutil.copyfile(src/file, out/file)
    for r in rows:
        f = np.diag(r["K"])[:2].mean()
        g = focal[r["name"]]
        default = 26*np.hypot(*r["size"])/DIAG_35MM
        stats.append([r["name"],f,g,default,100*(g/f-1)])
    with (out/"focal.csv").open("w",newline="") as file:
        w = csv.writer(file)
        w.writerow(["name","reference_px","geocalib_px","default_px","geo_error_pct"])
        w.writerows(stats)
    ev.work = out
    ev.configs = [("reference","../rgb",True)]
    for label,index in [("geocalib",2),("default26",3)]:
        run = out/label
        run.mkdir(exist_ok=True)
        variants = read(src/"sources.json")
        for r, values in zip(variants,stats):
            r["K"][0][0] = r["K"][1][1] = float(values[index])
            (run/"rgb"/(r["name"]+".npz")).unlink(missing_ok=True)
        (run/"sources.json").write_text(json.dumps(variants,indent=2))
        shutil.copytree(out/"images",run/"images",dirs_exist_ok=True)
        infer.work = run
        infer.run(False)
        ev.configs.append((label,label+"/rgb",True))
    ev.main()
    gallery()

if __name__ == "__main__":
    gallery() if "--gallery-only" in sys.argv else main()
