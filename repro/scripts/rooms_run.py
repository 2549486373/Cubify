import sys,json,hashlib
from fractions import Fraction
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from PIL import Image
import numpy as np
import torch
import indoor100 as prep
import indoor100_infer as infer
from predict_images import set_precision
picks={'rooms100':'0 5 6 9 10 11 13 15 16 17 18 19 20 21 22 23 25 26 27 28 29 31 32 35 36 38 39 42 46 47 50 54 61 62 64 65 67 68 69 70 71 72 75 77 79 82 83 85 87 88 89 90 92 93 95 96 97 98 103 104 106 109 110 111 116 117 118 119 124 125 126 127 128 129 134 135 138 139 140 141 144 146 161 162 165 166 170 173 174 175 176 177 183 185 186 188 190 192 193 196','sun_examples':'1 4 5 7 8 10 13 18 19 23 25 26 27 28 29 32 34 38 41 42'}
def prepare(p, with_depth=False):
    ref=p/'pool'
    (p/'images').mkdir(exist_ok=True)
    order=json.loads((p/'order.json').read_text())
    rows=[]
    for idx in picks[p.name].split():
        key=order[int(idx)]
        src=json.loads((ref/(key+'.json')).read_text(encoding='utf8'))
        img=Image.open(ref/(key+'.jpg')).convert('RGB')
        name=f'{len(rows):03d}_{key}'
        w,h=img.size
        H=round(h*1024/w)
        if p.name=='rooms100':
            f35=float(Fraction(str(src['focal_35mm'] or 26)))
            f=f35*np.hypot(1024,H)/np.hypot(36,24)
            K=[[f,0,512],[0,f,H/2],[0,0,1]]
            url=src['page']
        else:
            url=src['url']
            K=(np.diag([1024/w,H/h,1.])@np.array(src['K'])).tolist()
        if with_depth and p.name=='sun_examples':
            z=np.load(ref/(key+'.npy'))
            raw=torch.tensor(z)[None,None]
            def avg(x):return torch.nn.functional.interpolate(x,(H//4,256),mode='area')
            depth=avg(raw)/avg((raw>0).float()).clamp_min(1.e-6)
            (p/'measured').mkdir(exist_ok=True)
            np.save(p/'measured'/(name+'.npy'),depth[0,0].numpy())
        img=img.resize((1024,H),Image.LANCZOS)
        img.save(p/'images'/(name+'.png'))
        rows.append(dict(name=name,url=url,K=K,size=img.size,source=src,sha=hashlib.sha256(img.tobytes()).hexdigest()))
    assert len(set(r['sha'] for r in rows))==len(rows)
    (p/'sources.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    return rows
if __name__=='__main__':
    import argparse
    from rooms_review import review, sun_gt
    parser=argparse.ArgumentParser(description='Run RGB CuTR with GeoCalib tilt and original intrinsics.')
    parser.add_argument('--with-depth',action='store_true',help='Also reproduce the previous depth experiments')
    args=parser.parse_args()
    set_precision('fp32')
    sys.path.insert(0,str(prep.root/'repro/.deps/lib/GeoCalib-main'))
    for folder in ['rooms100','sun_examples']:
        p=prep.root/'runs'/folder
        prep.work=infer.work=p
        rows=prepare(p,args.with_depth)
        print(folder,len(rows),flush=True)
        if not (p/'angles.json').exists():prep.calibrate(rows)
        print('calibrated',flush=True)
        infer.run(False)
        if args.with_depth:
            prep.estimate(rows)
            infer.run(True)
            if folder=='sun_examples':infer.run(True,'measured')
        if folder=='sun_examples':sun_gt(p,args.with_depth)
        review(p,args.with_depth)
