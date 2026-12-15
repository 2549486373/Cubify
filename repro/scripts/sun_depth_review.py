from pathlib import Path
import numpy as np,json,csv
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('runs/sun_examples')
rows=json.loads((p/'sources.json').read_text(encoding='utf8'))
cmap=plt.get_cmap('inferno_r').copy()
cmap.set_bad('#9CA6AE')
lines=[]
for start in range(0,len(rows),5):
    fig,ax=plt.subplots(5,3,figsize=(13.8,15.8),layout='constrained')
    for i,r in enumerate(rows[start:start+5]):
        name=r['name']
        d=np.load(p/'measured'/(name+'.npy'))
        est=np.array(Image.fromarray(np.load(p/'depth'/(name+'.npy'))).resize(d.shape[::-1],Image.Resampling.BOX))
        valid=d>0
        ratio=float(np.median(est[valid]/d[valid]))
        lines.append([name,r['source']['coverage'],np.median(d[valid]),np.median(est[valid]),ratio])
        ax[i,0].imshow(Image.open(p/'images'/(name+'.png')))
        ax[i,0].set_title(name+'   '+r['source']['scene'].replace('_',' '))
        for j,z in [(1,est),(2,np.ma.masked_equal(d,0))]:
            im=ax[i,j].imshow(z,cmap=cmap,vmin=0,vmax=7)
            ax[i,j].set_title('Large estimate' if j==1 else 'Kinect v2  /  gray = missing')
        for a in ax[i]:a.axis('off')
    fig.colorbar(im,ax=ax[:,-1],shrink=.48,label='Camera z (m) ? clipped at 7 m')
    fig.savefig(p/f'depth_{start:02}.jpg',dpi=110)
    plt.close(fig)
with (p/'depth_ratios.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['frame','sensor_coverage','sensor_median_m','large_median_m','median_pixel_ratio']);w.writerows(lines)
print(np.percentile([a[-1] for a in lines],[0,50,100]),sum(a[-1]>1 for a in lines))
