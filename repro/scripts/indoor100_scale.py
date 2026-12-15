from pathlib import Path
import tarfile,io,json,numpy as np,csv
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
work=Path('runs/indoor100')
(work/'arkit').mkdir(exist_ok=True)
def check(r):
    name=r['name']
    with tarfile.open(Path('data/ca1m/val')/r['url'].split('/')[-1]) as tf:
        for m in tf:
            if m.name==r['key']+'.wide/depth.png':
                z=np.asarray(Image.open(io.BytesIO(tf.extractfile(m).read())),float)/1000
                break
        else: raise ValueError(name)
    np.save(work/'arkit'/(name+'.npy'),z.astype('float32'))
    pred=np.load(work/'depth'/(name+'.npy')).reshape(z.shape[0],4,z.shape[1],4).mean((1,3))
    mask=(z>.1)&(z<10)
    ratio=pred[mask]/z[mask]
    return name,np.median(z[mask]),np.median(pred[mask]),np.median(ratio),np.mean(abs(ratio-1))
with ThreadPoolExecutor(6) as pool:
    res=list(pool.map(check,json.loads((work/'sources.json').read_text())))
with open(work/'scale.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['frame','measured','estimated','ratio','absrel']);w.writerows(res)
print(np.nanpercentile(np.array([r[1:] for r in res]),[10,50,90],axis=0))
