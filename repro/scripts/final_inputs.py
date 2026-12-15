"""Pin 100 paired ARKitScenes inputs, retaining no predictions in the input directory."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys, json, io, shutil, hashlib
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
from apple_fetch import p as old, root, Remote

data=root/'data/arkitscenes100'
def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def pin():
    rows=read(old/'arkit/sources.json')
    poses=read(old/'arkit/angles.json')
    sel=read(old/'selection.json')
    assert len(rows)==len(sel)==100 and len(set(r['visit'] for r in rows))==25
    for dr in ['images','gt']:(data/dr).mkdir(exist_ok=True,parents=True)
    for r,s in zip(rows,sel):
        assert r['key']==s['key'] and r['sha']==s['sha']
        r['camera']=poses[r['name']]
        r['url']=s['url']
        r['bracket']=s['bracket']
        fname=r['name']+'.png'
        src=old/'arkit/images'/fname
        assert src.read_bytes()==(old/'geo/images'/fname).read_bytes()
        r['input_sha']=hashlib.sha256(src.read_bytes()).hexdigest()
        shutil.copyfile(src,data/'images'/fname)
        file=r['name']+'.json'
        shutil.copyfile(old/'gt'/file,data/'gt'/file)
    (data/'sources.json').write_text(json.dumps(rows,indent=2))
    shutil.copyfile(old/'selection.json',data/'selection.json')

def fetch_video(rows):
    folder=data/'lidar'
    arc=None
    result=[]
    for r in rows:
        dst=folder/(r['name']+'.png')
        if not dst.exists():
            if arc is None:arc=Remote(r['url']+'lowres_depth.zip')
            key=min(arc.members,key=lambda k:abs(float(k)-float(r['key'])))
            gap=abs(float(key)-float(r['key']))
            if gap>.018:raise ValueError((r['video'],r['key'],key))
            raw=arc.read(key)
            depth=np.asarray(Image.open(io.BytesIO(raw)))
            assert depth.shape==(192,256) and depth.dtype.itemsize>=2
            depth=np.rot90(depth,-r['clockwise']//90)
            assert depth.shape==tuple(i//4 for i in reversed(r['size'])) and np.any(depth>0)
            Image.fromarray(depth.astype('uint16')).save(dst)
            (folder/(r['name']+'.txt')).write_text(key)
        key=dst.with_suffix('.txt').read_text()
        result.append((r['name'],key))
    print(rows[0]['video'],[round((float(k)-float(r['key']))*1000,2) for (_,k),r in zip(result,rows)],flush=True)
    return result

def lidar():
    (data/'lidar').mkdir(exist_ok=True)
    rows=read(data/'sources.json')
    videos=sorted({r['video'] for r in rows})
    with ThreadPoolExecutor(5) as pool:
        groups=list(pool.map(fetch_video,[[r for r in rows if r['video']==v] for v in videos]))
    keys=dict(item for group in groups for item in group)
    print('Depth frames',len(keys),'exact time',sum(keys[r['name']]==r['key'] for r in rows))

if __name__=='__main__':
    if not (data/'sources.json').is_file():pin()
    if '--lidar' in sys.argv:lidar()
