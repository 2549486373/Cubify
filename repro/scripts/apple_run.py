"""Paired RGB-only experiment. ARKitScenes wide camera vs. single-image GeoCalib."""
import sys, json, os, hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from apple_fetch import p, root, videos
import indoor100_infer as infer
from predict_images import geocalib_camera

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')

def camera(up):
    down=-up/np.linalg.norm(up)
    right=np.cross(down,[0.,0.,1.])
    right/=np.linalg.norm(right)
    T=np.column_stack((right,down,np.cross(right,down)))
    return dict(R=T.tolist(),pitch_deg=np.degrees(np.arcsin(down[2])),roll_deg=np.degrees(np.arctan2(-down[0],down[1])))

def prepare():
    rows=read(p/'selection.json')
    assert len(rows)==len({r['sha'] for r in rows})==100 and len({r['visit'] for r in rows})==25
    assert {r['video'] for r in rows} <= {m['video_id'] for m in videos()}
    for path in [p/'gt',p/'arkit/images',p/'geo/images']:path.mkdir(exist_ok=True,parents=True)
    angles,records={},[]
    for i,r in enumerate(rows):
        folder=p/'raw'/r['video']
        file=folder/(r['key']+'.png')
        assert hashlib.sha256(file.read_bytes()).hexdigest()==r['sha']
        img=Image.open(file).convert('RGB')
        name=f"{i:03d}_{r['video']}_{r['key']}"
        pose=np.array(r['pose'])
        R=Rotation.from_rotvec(pose[1:4]).as_matrix()
        # Like the iOS demo, apply only a whole quarter-turn to orient the shared RGB input.
        turns=np.rint(Rotation.from_euler('z',[[0],[90],[180],[270]],degrees=True).as_matrix())
        q=int(np.argmin((turns@R[:,2])[:,1]))
        Q=turns[q]
        w,h=img.size
        if q:img=img.transpose([None,Image.Transpose.ROTATE_270,Image.Transpose.ROTATE_180,Image.Transpose.ROTATE_90][q])
        W,H=img.size
        f=1024/max(W,H)
        img=img.resize((round(W*f),round(H*f)),Image.Resampling.LANCZOS)
        img.info.clear()
        K=np.array(r['K'])
        assert K[0,0]==K[1,1]
        K[:2,2]=Q[:2,:2]@(K[:2,2]-[w/2,h/2])+[W/2,H/2]
        K[:2]*=f
        R,t=Q@R,Q@pose[4:]
        angles[name]=camera(R[:,2])
        dest=p/'arkit/images'/(name+'.png')
        img.save(dest)
        other=p/'geo/images'/dest.name
        if not other.exists():os.link(dest,other)
        assert other.read_bytes()==dest.read_bytes()
        items=read(folder/(r['video']+'_3dod_annotation.json'))['data']
        gt=[]
        for item in items:
            b=item['segments']['obbAligned']
            center=R@b['centroid']+t
            z=center[2]
            if not .4<z<6:continue
            uv=(K@center)[:2]/z
            if not np.all(abs(uv-np.array(img.size)/2)<.49*np.array(img.size)):continue
            gt.append(dict(category=item['label'],uid=item['uid'],position=center.tolist(),scale=b['axesLengths'],
                           R=(R@np.array(b['normalizedAxes']).reshape(3,3).T).tolist()))
        assert len(gt)==r['targets']
        dump(p/'gt'/(name+'.json'),gt)
        records.append(dict(name=name,K=K.tolist(),size=img.size,video=r['video'],visit=r['visit'],key=r['key'],clockwise=q*90,sha=r['sha']))
    dump(p/'arkit/sources.json',records)
    dump(p/'arkit/angles.json',angles)
    print('Prepared',len(records),flush=True)

@torch.no_grad()
def calibrate(p=p):
    cache=root/'repro/.deps'
    sys.path.insert(0,str(cache/'lib/GeoCalib-main'))
    sys.path.append(str(Path.home()/'miniconda3/envs/media_agent/Lib/site-packages'))
    from geocalib import GeoCalib
    weights=cache/'geocalib-pinhole.tar'
    if not weights.exists(): weights=root/'models/geocalib-pinhole.tar'
    model=GeoCalib(weights=str(weights)).eval().cuda()
    records,angles=[],{}
    for path in sorted((p/'geo/images').glob('*.png')):
        img=Image.open(path).convert('RGB')
        pixels=torch.from_numpy(np.array(img)).permute(2,0,1).cuda().float()/255.
        result=model.calibrate(pixels)
        _,rot,info=geocalib_camera(result,img.size)
        f=result['camera'].f.mean().item()
        w,h=img.size
        K=[[f,0,w/2],[0,f,h/2],[0,0,1]]
        assert np.allclose(rot,camera(result['gravity'].vec3d.cpu().numpy().reshape(3))['R'],atol=1e-6)
        angles[path.stem]=dict(R=rot.tolist(),**info)
        records.append(dict(name=path.stem,K=K,size=img.size))
        if len(records)%20==0:print('GeoCalib',len(records),flush=True)
    assert len(records)==100
    dump(p/'geo/sources.json',records)
    dump(p/'geo/angles.json',angles)

def run():
    infer.set_precision("fp32")
    prepare()
    calibrate()
    torch.cuda.empty_cache()
    for folder in ['arkit','geo']:
        infer.work=p/folder
        # Avoid reusing predictions after any calibration change.
        for r in read(infer.work/'sources.json'):
            (infer.work/'rgb'/(r['name']+'.npz')).unlink(missing_ok=True)
        print(folder,flush=True)
        infer.run(False)
        torch.cuda.empty_cache()
if __name__=='__main__':run()
