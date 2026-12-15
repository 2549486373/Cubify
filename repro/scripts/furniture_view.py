"""Furniture-oriented view. Keep all cuboids in the RGB-D frame, use RGB for 2D corroboration."""
from pathlib import Path
import sys
import json
import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_images import draw, palette, EDGES, clip_project
import matplotlib.pyplot as plt


def read(folder):
    return json.loads(Path('runs', folder, 'predictions.json').read_text(encoding='utf8'))


def match(box, others):
    if not others:
        return 0.
    a,b = np.split(np.array(others),2,axis=1)
    area = np.maximum(0,np.minimum(b,box[2:])-np.maximum(a,box[:2])).prod(1)
    return float(np.max(area / np.maximum(1,(b-a).prod(1)+np.prod(box[2:]-box[:2])-area)))


def select(rgb, depth, rotation):
    keep, audit = [], []
    for i, (obj, rect, corners) in enumerate(zip(depth['boxes'],depth['boxes_xyxy'],depth['corners_m'],strict=True)):
        xy = np.array(rect)
        fraction = np.prod(xy[2:]-xy[:2])/np.prod(depth['image_size'])
        bottom = (np.array(corners) @ rotation)[:,1].max()
        support = match(xy,rgb['boxes_xyxy'])
        w,h,d = obj['size_m']
        if bottom < 0:
            why = 'entirely above camera'
        elif h < .16 or min(w,d) < .12:
            why = 'thin'
        elif fraction < .015:
            why = 'small in image'
        elif h > 2.4 and xy[1] < .03*depth['image_size'][1]:
            why = 'tall and touches top'
        elif obj['score'] >= .5:
            why = 'retained'
        elif obj['score'] >= .4 and support >= .5:
            why = 'recovered'
        else:
            why = 'insufficient support'
        if why in ('retained','recovered'):
            keep.append(i)
        audit.append(dict(index=i,score=obj['score'],rgb_iou=round(support,3),decision=why))
    result=dict(depth)
    for field in ['boxes','boxes_xyxy','corners_m']:
        result[field]=[depth[field][i] for i in keep]
    result.update(n_boxes=len(keep),selection=audit,selection_mode='furniture')
    return result


def main():
    out=Path('runs/furniture')
    out.mkdir(exist_ok=True)
    rows=[]
    for rgb, depth, base in zip(read('geocalib_tilt'),read('metric_rgbd_025'),read('metric_rgbd_verify'),strict=True):
        assert all(rgb[k]==depth[k]==base[k] for k in ['file','image_size','K'])
        g=depth['gravity']
        rot=Rotation.from_euler('xz',[g['pitch_deg'],g['roll_deg']],degrees=True).as_matrix()
        r=select(rgb,depth,rot)
        img=ImageOps.exif_transpose(Image.open(Path('data/online_images',r['file']))).convert('RGB').resize(tuple(r['image_size']),Image.LANCZOS)
        scores=np.array([b['score'] for b in r['boxes']])
        draw(img,np.array(r['K']),np.array(r['corners_m']).reshape(-1,8,3),scores,palette(len(scores)),
             out/r['file'].replace('.jpg','_pred.jpg'),f"{r['file']} | Furniture candidates: {len(scores)}",rot)
        print(r['file'],base['n_boxes'],len(scores),[(x['index'],x['score'],x['rgb_iou']) for x in r['selection'] if x['decision']=='recovered'])
        rows.append(r)
    (out/'predictions.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    base=read('metric_rgbd_verify')
    for ids,name,width in [(range(10),'all',12),([4,8,3],'focus',11),(range(10),'preview',6)]:
        fig,axes=plt.subplots(len(ids),2,figsize=(width,width*.36*len(ids)),layout='constrained')
        for i,pair in zip(ids,axes):
            for ax,r,label in zip(pair,(base[i],rows[i]),('RGB-D 0.50','Furniture candidates')):
                ax.imshow(Image.open(Path('data/online_images',r['file'])).resize(tuple(r['image_size'])))
                for j,c in enumerate(np.array(r['corners_m'])):
                    for u,v in EDGES:
                        seg=clip_project(c[u],c[v],np.array(r['K']))
                        if seg: ax.plot(*zip(*seg),color='C'+str(j%10),lw=1.3)
                ax.set(xlim=(0,r['image_size'][0]),ylim=(r['image_size'][1],0))
                ax.set_title(f"{i:02}  {label}  |  {r['n_boxes']} boxes",fontsize=10)
                ax.axis('off')
        fig.savefig(out/(name+'.jpg'),dpi=110)
        plt.close(fig)


if __name__=='__main__':
    main()
