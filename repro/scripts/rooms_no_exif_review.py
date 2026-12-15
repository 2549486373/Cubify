"""Build paired results only after the RGB-only run is complete."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rooms_review import read, jpeg, ev, overlaps
from rooms_no_exif import src, out, DIAG_35MM

def compare():
    baseline = {r["name"]:r for r in read(src/"sources.json")}
    angles = [read(p/"angles.json") for p in (out,src)]
    gallery, stats = [], []
    for row in read(out/"sources.json"):
        name = row["name"]
        old = baseline[name]
        meta = old["source"]
        a = angles[0][name]
        assert not a["fallback"]
        with Image.open(out/"images"/(name+".png")) as im:
            assert np.array_equal(np.asarray(im),np.asarray(Image.open(src/"images"/(name+".png")).convert("RGB")))
            item = dict(name=name,noExif=True,img=jpeg(im),url=old["url"],origin=meta["title"][5:],
                        credit=meta["author"]+" · "+meta["license"],license=meta.get("license_url"),
                        focal="RGB",pitch=round(a["pitch_deg"],2),roll=round(a["roll_deg"],2))
        info = [name,"EXIF" if meta["focal_35mm"] else "default"]
        for key,p,r,ang in zip("AB",(out,src),(row,old),angles):
            ev.work = p
            s,b,R = ev.load(r,"rgb",np.array(ang[name]["R"]))
            v = ev.corners(b,R)
            assert len(s)==100 and np.isfinite(v).all() and np.isfinite(s).all()
            mask = s>=.5
            valid = mask & (v[:,:,2].min(1)>.05)
            f = r["K"][0][0]*DIAG_35MM/np.hypot(*r["size"])
            caption = (("EXIF " if meta["focal_35mm"] else "默认 ") if key=="B" else "")+f"{f:.1f} mm"
            item[key] = dict(K=r["K"],caption=caption,v=v.round(5).tolist(),s=s.astype(float).tolist())
            with np.load(p/"rgb"/(name+".npz")) as pred:
                iou = overlaps(dict(corners_m=v[valid],K=r["K"],boxes_xyxy=pred["xyxy"][valid],image_size=r["size"])) if valid.any() else []
            info.extend([f,int(mask.sum()),np.mean(iou) if len(iou) else np.nan])
        gallery.append(item)
        stats.append(info)
    assert len(stats)==100
    with (out/"comparison.csv").open("w",newline="") as file:
        w=csv.writer(file)
        w.writerow(["name","original_source","geo_mm","geo_count","geo_projection_iou","original_mm","original_count","original_projection_iou"])
        w.writerows(stats)
    page=Path(__file__).with_name("rooms_template.html").read_text(encoding="utf8")
    (out/"compare.html").write_text(page.replace("RECORDS_HERE",json.dumps(gallery).replace("</","<\\/")),encoding="utf8")
    x=np.array([r[2:] for r in stats])
    print("boxes",x[:,[1,4]].sum(0),"empty",(x[:,[1,4]]==0).sum(0))
    print("range",np.percentile(x[:,0],[0,50,100]))
    y=x[:,[2,5]]
    common=np.isfinite(y).all(1)
    print("paired",common.sum(),y[common].mean(0))
    print("largest changes",sorted(stats,key=lambda r:abs(r[3]-r[6]),reverse=True)[:5])
    print("classroom",stats[39:45])

if __name__=="__main__":
    compare()
