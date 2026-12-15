from pathlib import Path
import numpy as np
import json, csv
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare_gravity import overlaps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

out=Path('runs/metric_rgbd_large')
groups=[json.loads((Path('runs')/d/'predictions.json').read_text()) for d in ['geocalib_tilt','metric_rgbd','metric_rgbd_large']]
def match(a,b):
    if not a['n_boxes'] or not b['n_boxes']: return []
    x,y=np.split(np.array(a['boxes_xyxy'])[:,None],2,axis=-1)
    u,v=np.split(np.array(b['boxes_xyxy'])[None],2,axis=-1)
    inter=np.maximum(0,np.minimum(y,v)-np.maximum(x,u)).prod(-1)
    iou=inter/np.maximum(1,(y-x).prod(-1)+(v-u).prod(-1)-inter)
    return [(i,j,iou[i,j]) for i,j in zip(*linear_sum_assignment(-iou)) if iou[i,j]>=.5]

def angle(r,i):
    g=r['gravity']
    R=Rotation.from_euler('xz',[g['pitch_deg'],g['roll_deg']],degrees=True).as_matrix()
    c=np.array(r['corners_m'][i])@R
    vecs=c[[1,4]]-c[0]
    v=vecs[np.linalg.norm(vecs,axis=1).argmax()]
    return np.degrees(np.arctan2(v[2],v[0]))%180

means=[]; matched=[]
with (out/'matched.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow(['file','small_idx','large_idx','2d_box_iou','small_projection_iou','large_projection_iou','small_angle_deg','large_angle_deg'])
 for k,(rgb,a,b) in enumerate(zip(*groups,strict=True)):
    for field in ['file','image_size','K','gravity','score_thresh','min_area']:
        assert rgb[field]==a[field]==b[field],field
    pairs=match(a,b)
    if not pairs:continue
    x,y=overlaps(a),overlaps(b)
    means.append([overlaps(rgb).mean(),x.mean(),y.mean()])
    rows=[]
    for i,j,q in pairs:
        w.writerow([a['file'],i,j,q,x[i],y[j],angle(a,i),angle(b,j)])
        rows.append([x[i],y[j]])
        if k==9 or (k==2 and i==7):print(k,i,j,round(q,3),round(x[i],3),round(y[j],3),round(angle(a,i),2),round(angle(b,j),2))
    matched.append(np.mean(rows,0))
    print(k,len(rows),np.mean(rows,0).round(4))
print('macro',np.mean(means,0),'paired',np.mean(matched,0),'excluding kitchen',np.delete(matched,1,axis=0).mean(0))
fig,axes=plt.subplots(4,2,figsize=(12,17),layout='constrained')
for axes_row,k in zip(axes,[9,2,4,8]):
 for ax,group,label in zip(axes_row,groups[1:],['Small','Large']):
    row=group[k]
    ax.imshow(Image.open('data/online_images/'+row['file']).resize(tuple(row['image_size'])))
    for i in range(row['n_boxes']):
        if k in [2,9] and i!={2:{'Small':7,'Large':10},9:{'Small':1,'Large':1}}[k][label]:continue
        uv=np.array(row['corners_m'][i])@np.array(row['K']).T
        p=uv[:,:2]/uv[:,2:]
        for idx in [[0,1,2,3,0],[4,5,6,7,4],[0,4],[1,5],[2,6],[3,7]]:
            ax.plot(*p[idx].T,color='#03edff' if k in [2,9] else 'C'+str(i),lw=1.7)
    ax.set(xlim=(0,row['image_size'][0]),ylim=(row['image_size'][1],0))
    ax.set_title(f"{k:02}   {label}   |   "+('Matched box' if k in [2,9] else str(row['n_boxes'])+' boxes'))
    ax.axis('off')
fig.savefig(out/'vs_small_detail.jpg',dpi=110)
