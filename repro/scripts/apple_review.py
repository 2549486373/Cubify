"""Paired recall on the annotated subset. ARKitScenes room annotations are not exhaustive per frame."""
import csv, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from apple_fetch import p
from rooms_review import jpeg, read, ev
from cubify_repro.metrics import match_frame

GROUPS={'AA':('arkit','arkit'),'GG':('geo','geo'),'AG':('arkit','geo'),'GA':('geo','arkit')}

def compare():
    ev.work=p
    cameras={k:read(p/k/'sources.json') for k in ['arkit','geo']}
    angles={k:read(p/k/'angles.json') for k in cameras}
    gallery,stats=[],[]
    for i,r in enumerate(cameras['arkit']):
        name=r['name']
        assert cameras['geo'][i]['name']==name
        b,rb=ev.gt(r)
        assert np.allclose(rb.transpose(0,2,1)@rb,np.eye(3),atol=1e-5)
        ang={k:angles[k][name] for k in cameras}
        grav={k:np.array(a['R'])[:,1] for k,a in ang.items()}
        angle=np.degrees(np.arccos(np.clip(grav['arkit']@grav['geo'],-1,1)))
        im=Image.open(p/'arkit/images'/(name+'.png'))
        item=dict(name=name,visit=r['visit'],img=jpeg(im),gt=ev.corners(b,rb).round(5).tolist(),angle=angle)
        info=dict(name=name,visit=r['visit'],video=r['video'],gt=len(b),gravity_deg=angle)
        for k in cameras:
            K=cameras[k][i]['K']
            item[k]=dict(K=K,pitch=ang[k]['pitch_deg'],roll=ang[k]['roll_deg'])
            info[k+'_f']=K[0][0]
            info[k+'_pitch']=item[k]['pitch']
            info[k+'_roll']=item[k]['roll']
        info['focal_abs_pct']=100*abs(info['geo_f']/info['arkit_f']-1)
        for key,(intr,tilt) in GROUPS.items():
            s,a,R=ev.load(r,intr+'/rgb',np.array(ang[tilt]['R']))
            assert len(s)==100 and np.isfinite(s).all() and np.isfinite(a).all() and np.isfinite(R).all()
            mat=ev.iou(a,R,b,rb)
            item[key]=dict(v=ev.corners(a,R).round(5).tolist(),scores=s.astype(float).tolist())
            info[key+'_boxes']=int((s>=.5).sum())
            for threshold in [25,50]:
                tp,ok=match_frame(s,mat,threshold/100)
                info[key+'_tp'+str(threshold)]=int(tp[s>=.5].sum())
                info[key+'_top100_'+str(threshold)]=int(ok.sum())
                item[key]['tp'+str(threshold)]=np.nonzero(tp)[0].tolist()
        gallery.append(item)
        stats.append(info)
    with (p/'per_frame.csv').open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
    def col(k):return np.array([r[k] for r in stats])
    gt=col('gt')
    summary={}
    for key in GROUPS:
        s={field:int(col(key+'_'+field).sum()) for field in ['boxes','tp25','tp50','top100_25','top100_50']}
        for field in ['tp25','tp50','top100_25','top100_50']:
            s[field+'_recall']=float(s[field]/gt.sum())
        summary[key]=s
    for k in ['gravity_deg','focal_abs_pct']:
        summary[k]=dict(median=np.median(col(k)),mean=np.mean(col(k)),p90=np.percentile(col(k),90))
    for axis in ['pitch','roll']:
        e=abs(col('arkit_'+axis)-col('geo_'+axis))
        summary[axis+'_mae']=np.mean(e)
    delta=col('AA_tp25')-col('GG_tp25')
    summary['frames']=len(stats)
    summary['gt']=int(gt.sum())
    summary['frame_wins_25']=[int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())]
    # Resample entire visits, not individual correlated frames.
    ids=np.unique(col('visit'))
    for k in ['25','50']:
        delta=col('AA_tp'+k)-col('GG_tp'+k)
        visit_totals=np.array([[x[col('visit')==i].sum() for x in (delta,gt)] for i in ids])
        boot=visit_totals[np.random.default_rng(712).integers(0,len(ids),(10000,len(ids)))].sum(1)
        summary['AA_minus_GG_paired_recall'+k+'_CI95']=np.percentile(boot[:,0]/boot[:,1],[2.5,97.5]).tolist()
    for label,mask in [('under30',abs(col('arkit_pitch'))<30),('atleast30',abs(col('arkit_pitch'))>=30)]:
        summary[label]=dict(n=int(mask.sum()),gt=int(gt[mask].sum()),median_gravity_error=np.median(col('gravity_deg')[mask]),**{g:int(col(g+'_tp25')[mask].sum()) for g in GROUPS})
    (p/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
    for j in np.r_[np.argsort(delta)[-5:],np.argsort(delta)[:4]]:
        print(j,[stats[j][k] for k in ['gt','AA_tp25','GG_tp25','gravity_deg','focal_abs_pct']])
    template=Path(__file__).with_name('apple_pair.html')
    if template.exists():
        page=template.read_text(encoding='utf-8-sig')
        payload=json.dumps(gallery,separators=(',',':'),allow_nan=False)
        (p/'compare.html').write_text(page.replace('DATA_HERE',payload),encoding='utf8')

if __name__=='__main__':compare()
