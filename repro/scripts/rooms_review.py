import json,sys,csv,io,base64
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import numpy as np
from scipy.io import loadmat
from PIL import Image
import indoor100_eval as ev
from compare_gravity import overlaps
from indoor100_eval import corners
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def sun_gt(p,with_depth=False):
    meta={x['sequenceName']:x for x in loadmat(p/'meta.mat',simplify_cells=True)['SUNRGBDMeta']}
    (p/'gt').mkdir(exist_ok=True)
    for s in read(p/'sources.json'):
        src=s['source']
        m=meta[src['key']]
        assert np.allclose(m['K'],src['K'])
        boxes=m['groundtruth3DBB']
        if isinstance(boxes,dict):boxes=[boxes]
        t=np.array([[1,0,0],[0,0,-1],[0,1,0]])@m['Rtilt'].T
        gt=[dict(position=(t@x['centroid']).tolist(),scale=(2*np.abs(x['coeffs'])).tolist(),R=(t@x['basis'].T).tolist(),category=x['classname']) for x in boxes]
        print(s['name'],src['scene'],len(gt))
        (p/'gt'/(s['name']+'.json')).write_text(json.dumps(gt),encoding='utf8')
    if not with_depth:
        return
    ev.work=p
    ev.configs=ev.configs[:3]+[('D','measured',True)]
    ev.main()

def jpeg(im):
    buf=io.BytesIO()
    im.convert('RGB').save(buf,'JPEG',quality=89)
    return base64.b64encode(buf.getvalue()).decode()
def review(p,with_depth=False):
    ev.work=p
    sun=p.name=='sun_examples'
    rows=read(p/'sources.json')
    angles=read(p/'angles.json')
    configs=ev.configs[:3]+([('D','measured',True)] if sun else [])
    if not with_depth:
        configs=configs[:1]
    gallery=[]
    stats=[]
    for r in rows:
        name=r['name'];src=r['source'];K=np.array(r['K'])
        img=Image.open(p/'images'/(name+'.png'))
        record=dict(name=name,img=jpeg(img),url=r['url'],K=r['K'],origin=src['scene'] if sun else src['title'][5:],credit=('Princeton SUN RGB-D · Kinect v2' if sun else src['author']+' · '+src['license']),license=src.get('license_url'),focal='Kinect v2' if sun else str(src['focal_35mm'] or '26*')+' mm')
        angle=angles[name]
        record['pitch']=round(angle['pitch_deg'],1)
        record['roll']=round(angle['roll_deg'],1)
        if sun:record['gt']=dict(v=corners(*ev.gt(r)).round(5).tolist())
        for label,folder,use in configs:
            s,a,R=ev.load(r,folder,np.array(angle['R']) if use else np.eye(3))
            assert len(s)==100 and np.isfinite(a).all() and np.isfinite(R).all()
            v=corners(a,R)
            record[label]=dict(v=v.round(5).tolist(),s=s.astype(float).round(7).tolist())
            pred=np.load(p/folder/(name+'.npz'))
            mask=s>=.5
            valid=mask&(v[:,:,2].min(1)>.05)
            val=overlaps(dict(corners_m=v[valid],K=K,boxes_xyxy=pred['xyxy'][valid],image_size=r['size'])) if valid.any() else []
            stats.append([name,label,mask.sum(),len(val),np.mean(val) if len(val) else np.nan])
        gallery.append(record)
    with open(p/('projections.csv' if with_depth else 'rgb_projections.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame','group','count','valid','projection_iou']);w.writerows(stats)
    data=np.array([r[2:] for r in stats]).reshape(len(rows),len(configs),3)
    mask=np.isfinite(data[:,:,2]).all(1)
    print(p.name,'count',data[:,:,0].sum(0),'empty',(data[:,:,0]==0).sum(0),'common',mask.sum(),'means',data[mask,:,2].mean(0))
    page=Path(__file__).with_name('rooms_template.html').read_text(encoding='utf8')
    (p/('compare.html' if with_depth else 'rgb.html')).write_text(page.replace('RECORDS_HERE',json.dumps(gallery,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')),encoding='utf8')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--with-depth',action='store_true')
    args=parser.parse_args()
    for folder in ['rooms100','sun_examples']:
        work=Path('runs')/folder
        if folder=='sun_examples':sun_gt(work,args.with_depth)
        review(work,args.with_depth)
