"""Evaluate all CA-1M frame boxes. Intersect arbitrarily tilted cuboids, not just upright boxes."""
from pathlib import Path
import sys,json,csv
import numpy as np
from scipy.spatial import ConvexHull,QhullError
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cubify_repro.metrics import APAccumulator,match_frame

work=Path(__file__).resolve().parents[2]/'runs/indoor100'
signs=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
edges=np.array([[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]])
def corners(boxes,R):
    return boxes[:,None,:3]+(signs*boxes[:,None,3:]/2)@R.transpose(0,2,1)

def clip(vertices,boxes,R):
    # Clip 12 edge segments against all six halfspaces of the other cuboid.
    local=(vertices-boxes[:,None,:3])@R
    orig=local[:,edges[:,0]]
    delta=local[:,edges[:,1]]-orig
    parallel=abs(delta)<1e-11
    half=boxes[:,None,3:]/2
    invalid=(parallel & (abs(orig)>half+1e-8)).any(-1)
    t0=(-half-orig)/np.where(parallel,1,delta)
    t1=(half-orig)/np.where(parallel,1,delta)
    lo=np.maximum(0,np.where(parallel,0,np.minimum(t0,t1)).max(-1))
    hi=np.minimum(1,np.where(parallel,1,np.maximum(t0,t1)).min(-1))
    a=vertices[:,edges[:,0]]
    d=vertices[:,edges[:,1]]-a
    return np.stack([a+lo[...,None]*d,a+hi[...,None]*d],axis=2),(lo<=hi)&~invalid

def iou(a,ra,b,rb):
    ca,cb=corners(a,ra),corners(b,rb)
    scores=np.zeros((len(a),len(b)))
    va,vb=a[:,3:].prod(1),b[:,3:].prod(1)
    dims=np.minimum(ca.max(1)[:,None],cb.max(1))-np.maximum(ca.min(1)[:,None],cb.min(1))
    upper=np.minimum(dims.clip(min=0).prod(2),np.minimum(va[:,None],vb))
    ii,jj=np.where(upper>(va[:,None]+vb)*.2)
    x,xok=clip(ca[ii],b[jj],rb[jj])
    y,yok=clip(cb[jj],a[ii],ra[ii])
    for k,(i,j) in enumerate(zip(ii,jj)):
        points=np.concatenate((x[k,xok[k]],y[k,yok[k]])).reshape(-1,3)
        if len(points)<4:continue
        try:vol=ConvexHull(points).volume
        except QhullError:continue
        scores[i,j]=vol/(va[i]+vb[j]-vol)
    return scores

def load(r,folder,rot):
    p=np.load(work/folder/(r['name']+'.npz'))
    return p['scores'],p['xyzlhw'].astype(float),rot@p['R'].astype(float)
def gt(r):
    items=json.loads((work/'gt'/(r['name']+'.json')).read_text())
    return np.array([i['position']+i['scale'] for i in items]),np.array([i['R'] for i in items])
configs=[('A','rgb',True),('B','rgbd',True),('C','rgbd',False)]
def main(extra=()):
    rows=json.loads((work/'sources.json').read_text())
    angles=json.loads((work/'angles.json').read_text())
    summary={}
    counts=[]
    for label,folder,geo in configs+[(d,d,True) for d in extra]:
        met=[APAccumulator(),APAccumulator()]
        for r in rows:
            b,rb=gt(r)
            rot=np.array(angles[r['name']]['R']) if geo else np.eye(3)
            s,a,ra=load(r,folder,rot)
            assert len(s)==100 and np.isfinite(a).all()
            mat=iou(a,ra,b,rb)
            for m,t in zip(met,[.25,.50]):
                tp,_=match_frame(s,mat,t)
                m.add(s,tp,len(b))
                if t==.25:
                    counts.append([label,r['name'],len(b),int((s>=.5).sum()),int(tp[s>=.5].sum()),int(tp.sum())])
        summary[label]={}
        for m,t in zip(met,[25,50]):
            use=np.concatenate(m.scores)>=.5
            tp=np.concatenate(m.tps)[use].sum()
            summary[label][t]=dict(**m.compute(),detections=int(use.sum()),tp=int(tp),precision=tp/use.sum(),recall=tp/m.num_gt)
        print(label,summary[label],flush=True)
    (work/'metrics.json').write_text(json.dumps(summary,indent=2))
    with (work/'per_frame.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['group','frame','gt','detections_at_0.5','tp25_at_0.5','tp25_top100']);w.writerows(counts)

if __name__=='__main__':main(sys.argv[1:])
