"""Sample one frame per CA-1M val capture, estimate Large depth and GeoCalib rotation offline."""
import sys,random,json,tarfile,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2]
work=root/'runs/indoor100'
sys.path[:0]=[str(root/'repro/.deps/lib'),str(Path(__file__).parent)]
from PIL import Image
import numpy as np
import torch

def sample():
    work.mkdir(exist_ok=True)
    urls=(root/'ml-cubifyanything/data/val.txt').read_text().splitlines()
    rng=random.Random(20261214)
    rng.shuffle(urls)
    rows=[]
    for url in urls:
        path=root/'data/ca1m/val'/url.split('/')[-1]
        if not path.is_file():continue
        with tarfile.open(path) as tar:
            keys=[m.name.split('.')[0] for m in tar if m.name.endswith('.wide/image.png')]
            if not keys:continue
            key=rng.choice(keys)
            def fetch(suffix):
                return tar.extractfile(key+'.wide/'+suffix).read()
            data=fetch('image.png')
            sha=hashlib.sha256(data).hexdigest()
            if any(r['sha']==sha for r in rows):continue
            name=f'{len(rows):03d}_{key.replace("/","_")}'
            (work/'images').mkdir(exist_ok=True)
            (work/'images'/(name+'.png')).write_bytes(data)
            row=dict(name=name,url=url,key=key,sha=sha,K=json.loads(fetch('image/K.json')),size=Image.open(work/'images'/(name+'.png')).size)
            rows.append(row)
            (work/'gt').mkdir(exist_ok=True)
            (work/'gt'/(name+'.json')).write_bytes(fetch('instances.json'))
            if len(rows)%10==0:print(len(rows),flush=True)
            if len(rows)==100:break
    assert len(rows)==100
    (work/'sources.json').write_text(json.dumps(rows,indent=2))

def estimate(rows):
    from transformers import AutoImageProcessor,AutoModelForDepthEstimation
    path=root/'models/Depth-Anything-V2-Metric-Indoor-Large-hf'
    proc=AutoImageProcessor.from_pretrained(str(path),local_files_only=True,use_fast=False)
    model=AutoModelForDepthEstimation.from_pretrained(str(path),local_files_only=True,use_safetensors=True).eval().cuda()
    assert model.config.depth_estimation_type=='metric'
    (work/'depth').mkdir(exist_ok=True)
    for i,r in enumerate(rows):
        p=work/'depth'/(r['name']+'.npy')
        if p.exists():continue
        img=Image.open(work/'images'/(r['name']+'.png')).convert('RGB')
        with torch.inference_mode():
            z=model(**proc(images=img,return_tensors='pt').to('cuda')).predicted_depth
            z=torch.nn.functional.interpolate(z[:,None],img.size[::-1],mode='bilinear',align_corners=False)[0,0].cpu().numpy()
        assert np.isfinite(z).all() and z.min()>0
        np.save(p,z)
        if i%10==9:print(i+1,flush=True)

def calibrate(rows):
    import zipfile
    cache=root/'repro/.deps'
    geo=cache if (cache/'geocalib-pinhole.tar').exists() else root/'models'
    with zipfile.ZipFile(geo/'GeoCalib-main.zip') as z:
        for n in z.namelist():
            if '/geocalib/' in n and n.endswith('.py'):z.extract(n,cache/'lib')
    sys.path.insert(0,str(cache/'lib/GeoCalib-main'))
    sys.path.append(str(Path.home()/'miniconda3/envs/media_agent/Lib/site-packages'))
    from geocalib import GeoCalib
    from predict_images import geocalib_camera
    model=GeoCalib(weights=str(geo/'geocalib-pinhole.tar')).eval().cuda()
    res={}
    for r in rows:
        img=Image.open(work/'images'/(r['name']+'.png')).convert('RGB')
        inp=torch.from_numpy(np.array(img)).permute(2,0,1).cuda().float()/255.
        f,R,stats=geocalib_camera(model.calibrate(inp),img.size)
        res[r['name']]=dict(R=R.tolist(),**stats)
    (work/'angles.json').write_text(json.dumps(res,indent=2))

if __name__=='__main__':
    if 'sample' in sys.argv:sample()
    rows=json.loads((work/'sources.json').read_text())
    if 'depth' in sys.argv:estimate(rows)
    if 'geo' in sys.argv:calibrate(rows)
