"""Embed all 100 frames, 50,000 cuboids and precomputed 3D matches in one offline file."""
from pathlib import Path
import sys, json
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from final_inputs import read,data,root
from rooms_review import ev,jpeg
from cubify_repro.metrics import match_frame

stage=root/'runs/final_work'
output=root/'runs/final_comparison.html'
groups=[('original','rgb'),('arkit','rgb'),('arkit','rgbd'),('geo','rgb'),('geo','rgbd')]

def attach_categories(item,source):
    labels=read(data/'gt'/(source['name']+'.json'))
    item['categories']=[x['category'] for x in labels]
    assert len(labels)==len(item['gt']) and all(item['categories'])

def attach_matches(g,mat):
    # The evaluator always chooses the highest-IoU GT before thresholding.
    g['matches']={str(i):int(mat[i].argmax()) for i in sorted(set(g['a']+g['b']))}

def from_html():
    """Enrich an archived report even after the temporary NPZ files were removed."""
    html=output.read_text(encoding='utf8')
    payload,_=json.JSONDecoder().raw_decode(html.split('const {rows,config,totals}=',1)[1])
    ev.work=data
    for item,source in zip(payload['rows'],read(data/'sources.json'),strict=True):
        b,rb=ev.gt(source)
        assert item['video']==source['video'] and item['t']==source['key']
        assert np.array_equal(ev.corners(b,rb).round(5),item['gt'])
        attach_categories(item,source)
        for g in item['pred']:
            v=np.asarray(g['v'])
            axes=v[:,[1,3,4]]-v[:,[0]]
            dims=np.linalg.norm(axes,axis=2)
            # Recover orthonormal axes from the stored, rounded cuboid corners.
            u,_,vh=np.linalg.svd((axes/dims[:,:,None]).transpose(0,2,1))
            mat=ev.iou(np.c_[v.mean(1),dims],u@vh,b,rb)
            for key,t in [('a',.25),('b',.5)]:
                hit=match_frame(np.array(g['s']),mat,t)[0]
                if np.flatnonzero(hit).tolist()!=g[key]:
                    raise ValueError(f"Cannot reproduce matches for {source['name']}")
            attach_matches(g,mat)
    return json.dumps(payload,allow_nan=False,separators=(',',':'))

def build():
    cfg=read(stage/'config.json')
    cameras={k:read(stage/k/'sources.json') for k in ['original','arkit','geo']}
    angles={k:read(stage/k/'angles.json') for k in cameras}
    ev.work=data
    rows=[]
    totals=np.zeros((5,5),dtype=int)
    source=read(data/'sources.json')
    for index,r in enumerate(source):
        n=r['name']
        assert all(c[index]['name']==n for c in cameras.values())
        b,rb=ev.gt(r)
        im=Image.open(data/'images'/(n+'.png'))
        item=dict(id=n[:3],video=r['video'],visit=r['visit'],t=r['key'],img=jpeg(im),
                  gt=ev.corners(b,rb).round(5).tolist(),cam=[],pred=[])
        attach_categories(item,r)
        for key in cameras:
            a=angles[key][n]
            item['cam'].append(dict(K=cameras[key][index]['K'],p=a['pitch_deg'],r=a['roll_deg']))
        for j,(cam,model) in enumerate(groups):
            rot=np.array(angles[cam][n]['R'])
            assert np.allclose(rot.T@rot,np.eye(3),atol=1e-5)
            with np.load(stage/cam/model/(n+'.npz')) as pred:
                s=pred['scores'].astype(float)
                a=pred['xyzlhw'].astype(float)
                R=rot@pred['R'].astype(float)
            assert len(s)==100 and np.isfinite(s).all() and np.isfinite(a).all() and np.isfinite(R).all()
            assert np.all(a[:,3:]>0) and np.all((s>=0)&(s<=1))
            mat=ev.iou(a,R,b,rb)
            hits=[match_frame(s,mat,t)[0] for t in [.25,.5]]
            mask=s>=.5
            totals[j]+=np.array([mask.sum(),*(x[mask].sum() for x in hits),*(x.sum() for x in hits)])
            item['pred'].append(dict(s=s.tolist(),v=ev.corners(a,R).round(5).tolist(),
                                      a=np.flatnonzero(hits[0]).tolist(),b=np.flatnonzero(hits[1]).tolist()))
            attach_matches(item['pred'][-1],mat)
        rows.append(item)
    assert len(rows)==100 and sum(len(r['gt']) for r in rows)==250
    print('Score .50 boxes, TP25, TP50, top100 TP25, TP50')
    print(totals)
    payload=json.dumps(dict(rows=rows,config=cfg,totals=totals.tolist()),allow_nan=False,separators=(',',':'))
    (stage/'payload.json').write_text(payload,encoding='utf8')
    return payload

if __name__=='__main__':
    if '--from-html' in sys.argv:
        payload=from_html()
    elif '--render-only' in sys.argv:
        payload=(stage/'payload.json').read_text(encoding='utf8')
    else:
        payload=build()
    if '--data-only' not in sys.argv:
        template=Path(__file__).with_name('final_template.html').read_text(encoding='utf-8-sig')
        assert template.count('__PAYLOAD__')==1
        tmp=output.with_suffix('.html.tmp')
        tmp.write_text(template.replace('__PAYLOAD__',payload),encoding='utf8')
        tmp.replace(output)
        print(output,output.stat().st_size)
