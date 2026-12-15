"""Run all five CuTR configurations on one pinned ARKitScenes set."""
import argparse
import hashlib
import sys
import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from final_inputs import root, data, read
from apple_run import calibrate, dump, infer
from predict_images import DIAG_35MM
import indoor100

stage=root/'runs/final_work'
output=root/'runs/final_comparison.html'

def prepare(original):
    rows=read(data/'sources.json')
    assert len(rows)==len({r['input_sha'] for r in rows})==100
    for name in ['original','arkit','geo']:
        (stage/name/'images').mkdir(parents=True,exist_ok=True)
    orig=[]
    for r in rows:
        src=data/'images'/(r['name']+'.png')
        assert hashlib.sha256(src.read_bytes()).hexdigest()==r['input_sha']
        for nm in ['original','arkit','geo']:
            dst=stage/nm/'images'/src.name
            if not dst.exists(): os.link(src,dst)
            assert dst.samefile(src)
        w,h=r['size']
        f=float(26*np.hypot(w,h)/DIAG_35MM)
        K=r['K'] if original=='apple' else [[f,0,w/2],[0,f,h/2],[0,0,1]]
        orig.append(dict(name=r['name'],size=r['size'],K=K))
    dump(stage/'original/sources.json',orig)
    dump(stage/'original/angles.json',{r['name']:dict(R=np.eye(3).tolist(),pitch_deg=0,roll_deg=0) for r in rows})
    dump(stage/'arkit/sources.json',rows)
    dump(stage/'arkit/angles.json',{r['name']:r['camera'] for r in rows})
    return rows

def measurements(rows):
    folder=stage/'lidar'
    folder.mkdir(exist_ok=True)
    for r in rows:
        file=data/'lidar'/(r['name']+'.png')
        assert r['key']==file.with_suffix('.txt').read_text()
        z=np.asarray(Image.open(file),dtype=np.float32)/1000.
        assert z.shape==tuple(n//4 for n in reversed(r['size'])) and np.isfinite(z).all() and (z>0).any()
        np.save(folder/(r['name']+'.npy'),z)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--original',choices=['26mm','apple'],default='26mm')
    parser.add_argument('--depth',choices=['lidar','split','large'],default='lidar')
    args=parser.parse_args()
    infer.set_precision('fp32')
    rows=prepare(args.original)
    dump(stage/'config.json',vars(args))
    if args.depth!='large':measurements(rows)
    def run(folder,source=None):
        print('CuTR',folder,source or 'rgb',flush=True)
        infer.work=stage/folder
        target=infer.work/('rgb' if source is None else 'rgbd')
        for r in rows:(target/(r['name']+'.npz')).unlink(missing_ok=True)
        infer.run(source is not None,depth_dir=stage/source if source else None)
        torch.cuda.empty_cache()
    run('original')
    run('arkit')
    if args.depth!='lidar':
        indoor100.work=stage
        (stage/'images').mkdir(exist_ok=True)
        for src in (data/'images').glob('*.png'):
            dest=stage/'images'/src.name
            if not dest.exists():os.link(src,dest)
        indoor100.estimate(rows)
        torch.cuda.empty_cache()
    run('arkit','depth' if args.depth=='large' else 'lidar')
    calibrate(stage)
    torch.cuda.empty_cache()
    run('geo')
    run('geo','lidar' if args.depth=='lidar' else 'depth')
    print('All five configurations complete.',flush=True)
if __name__=='__main__':main()
