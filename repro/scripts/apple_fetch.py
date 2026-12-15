"""Paired indoor frames from Apple's ARKitScenes Validation, independent of the local CA-1M lists."""
from pathlib import Path
import csv, io, json, urllib.request, zipfile, zlib, struct, hashlib, random, time, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

root = Path(__file__).resolve().parents[2]
p = root/"runs/apple_pair"
base = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"
def get(url, span=None):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"Range":"bytes="+span} if span else {})
            with urllib.request.urlopen(req,timeout=25) as f:
                if span:
                    assert f.status==206 and f.headers["Content-Range"].startswith("bytes ")
                    offset=int(f.headers["Content-Range"].split()[1].split("-")[0])
                    return offset,f.read()
                return f.read()
        except Exception:
            if attempt==2: raise
            time.sleep(1+attempt)

class Remote:
    def __init__(self,url):
        self.url=url
        for n in (140000,1000000,3000000):
            off,d=get(url,f"-{n}")
            try:
                z=zipfile.ZipFile(io.BytesIO(d))
                self.members={m.filename.split("_")[-1][:-4]:(m.header_offset+off,m) for m in z.infolist() if m.filename.endswith(".png")}
                break
            except zipfile.BadZipFile:
                if n==3000000: raise
    def read(self,key):
        start,m=self.members[key]
        off,data=get(self.url,f"{start}-{start+m.compress_size+512}")
        assert off==start and data[:4]==b"PK\x03\x04"
        a=30+sum(struct.unpack_from("<HH",data,26))
        b=data[a:a+m.compress_size]
        if m.compress_type==8: b=zlib.decompress(b,-15)
        assert zlib.crc32(b)==m.CRC
        return b

def videos():
    p.mkdir(parents=True,exist_ok=True)
    if not (p/"metadata.csv").exists():(p/"metadata.csv").write_bytes(get(base+"/metadata.csv"))
    with (p/"metadata.csv").open() as f: meta=list(csv.DictReader(f))
    ban={s.split("-")[-1].split(".")[0] for f in ["train","val"] for s in (root/f"ml-cubifyanything/data/{f}.txt").read_text().splitlines()}
    excluded={m["visit_id"] for m in meta if m["video_id"] in ban}
    pool=[m for m in meta if m["video_id"] not in ban and m["visit_id"] not in excluded|{"NA"} and m["fold"]=="Validation" and m["is_in_threedod"]=="True" and m["is_in_upsampling"]=="True"]
    random.Random(528).shuffle(pool)
    unique={}
    for m in pool:unique.setdefault(m["visit_id"],m)
    return list(unique.values())

def fetch(m):
    vid=m["video_id"]
    folder=p/"raw"/vid
    folder.mkdir(parents=True,exist_ok=True)
    url=base+"/Validation/"+vid+"/"
    try:
        def file(name):
            path=folder/name
            if not path.exists():path.write_bytes(get(url+name))
            return path
        traj=np.loadtxt(file("lowres_wide.traj"))
        gt=json.loads(file(vid+"_3dod_annotation.json").read_bytes())
        if gt["skipped"] or not gt["data"]:raise ValueError("no annotation")
        intrin=zipfile.ZipFile(file("wide_intrinsics.zip"))
        imgs=Remote(url+"wide.zip")
        keys={n.split("_")[-1][:-7]:n for n in intrin.namelist() if n.endswith(".pincam")}
        centers=np.array([b["segments"]["obbAligned"]["centroid"] for b in gt["data"]])
        candidates=[]
        rotations=Rotation.from_rotvec(traj[:,1:4])
        interp=Slerp(traj[:,0],rotations)
        origins=rotations.inv().apply(-traj[:,4:])
        for key in sorted(set(keys)&set(imgs.members),key=float):
            t=float(key)
            j=np.searchsorted(traj[:,0],t)
            if j==0 or j==len(traj) or traj[j,0]-traj[j-1,0]>.12:continue
            a=(t-traj[j-1,0])/(traj[j,0]-traj[j-1,0])
            rot=interp(t)
            pose=np.r_[t,rot.as_rotvec(),-rot.apply((1-a)*origins[j-1]+a*origins[j])]
            w,h,fx,fy,cx,cy=np.fromstring(intrin.read(keys[key]).decode(),sep=" ")
            assert w==1920 and h==1440
            R=Rotation.from_rotvec(pose[1:4]).as_matrix()
            if abs(R[2,2])>0.82:continue
            cc=centers@R.T+pose[4:]
            z=cc[:,2]
            visible=(z>.4)&(z<6)&(abs(cc[:,0]*fx/z+cx-w/2)<w*.49)&(abs(cc[:,1]*fy/z+cy-h/2)<h*.49)
            if not visible.any():continue
            candidates.append(dict(key=key,K=[[fx,0,cx],[0,fy,cy],[0,0,1]],pose=pose.tolist(),bracket=traj[j-1:j+1,0].tolist(),targets=int(visible.sum())))
        # Spread across the capture, favour frames containing more annotated furniture.
        if len(candidates)<4:raise ValueError(f"only {len(candidates)} eligible of {len(keys)}")
        selected=[]
        for part in np.array_split(np.arange(len(candidates)),4):
            best=max(part,key=lambda i:(candidates[i]["targets"],-abs(i-part.mean())))
            selected.append(candidates[best])
        for s in selected:
            key=s["key"]
            path=folder/(key+".png")
            if not path.exists():path.write_bytes(imgs.read(key))
            with Image.open(path) as im:
                assert im.size==(1920,1440)
                im.verify()
            s.update(video=vid,visit=m["visit_id"],url=url,sha=hashlib.sha256(path.read_bytes()).hexdigest())
        print("ok",vid,len(candidates),[s['targets'] for s in selected],flush=True)
        (folder/"selection.json").write_text(json.dumps(selected,indent=2))
        return selected
    except Exception as exc:
        print("skip",vid,repr(exc),flush=True)
        return []

if __name__=="__main__":
    pool=videos()
    print("eligible visits",len(pool),flush=True)
    rows=[]
    with ThreadPoolExecutor(5) as exe:
        for i in range(0,len(pool),5):
            for group in exe.map(fetch,pool[i:i+5]):rows.extend(group)
            if len(rows)>=100:break
    print("frames",len(rows),flush=True)
    (p/"selection.json").write_text(json.dumps(rows[:100],indent=2))
