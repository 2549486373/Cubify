import json,sys,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
sys.path.insert(0,'repro/scripts')
from compare_gravity import overlaps
out=Path('runs/metric_rgbd_orientation')
out.mkdir(exist_ok=True)
groups=[json.loads(Path('runs',d,'predictions.json').read_text()) for d in ('metric_rgbd_level','metric_rgbd_lines','metric_rgbd_verify')]
names=['Level','Vertical lines','GeoCalib']
rows=list(zip(*groups,strict=True))
lines=[]
for j,three in enumerate(rows):
    for key in ['file','boxes','boxes_xyxy','K','score_thresh','image_size','depth_dir']:
        assert three[0][key]==three[1][key]==three[2][key],key
    vals=[overlaps(r).mean() if r['n_boxes'] else np.nan for r in three]
    print(j,np.round(vals,4))
    lines.append([three[0]['file'],three[0]['n_boxes'],*vals])
print('mean',np.nanmean(np.array([s[2:] for s in lines]),axis=0))
with open(out/'iou.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['file','count',*names]);w.writerows(lines)
def draw(selection,focus):
    fig,axs=plt.subplots(len(selection),3,figsize=(16,4.15*len(selection)),layout='constrained')
    for j,axes in zip(selection,axs):
        for name,row,ax in zip(names,rows[j],axes):
            img=Image.open('data/online_images/'+row['file']).resize(tuple(row['image_size']))
            ax.imshow(img)
            g=row['gravity']
            ax.set_title(f"{j:02}   {name}   |   pitch {g.get('pitch_deg',0):.1f}°   roll {g.get('roll_deg',0):.1f}°",fontsize=11)
            if focus:
                idx=[{9:1,2:7}[j]]
                print(j,name,overlaps(row)[idx])
            else:
                idx=range(row['n_boxes'])
            for i in idx:
                q=np.array(row['corners_m'][i])@np.array(row['K']).T
                p=q[:,:2]/q[:,2:]
                for edge in [[0,1,2,3,0],[4,5,6,7,4],[0,4],[1,5],[2,6],[3,7]]:
                    ax.plot(*p[edge].T,color='#00edff' if focus else 'C'+str(i%10),lw=1.5 if focus else 1.1)
            ax.set(xlim=(0,img.width),ylim=(img.height,0));ax.axis('off')
    fig.savefig(out/('focus.jpg' if focus else 'all.jpg'),dpi=110)
    plt.close(fig)
draw([9,2],True)
draw(range(10),False)
