import sys,json,random,urllib.request,collections,time,io,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from fetch_online_images import candidates,UA
from PIL import Image
import numpy as np
from concurrent.futures import ThreadPoolExecutor
work=Path('runs/rooms100')
dst=work/'pool'
dst.mkdir(exist_ok=True)
queries=['living room interior','hotel bedroom interior','modern kitchen interior','dining room interior','office interior desks','conference room interior','classroom interior desks','hotel suite interior','library reading room interior','living room sofa interior','bedroom interior furniture','modern dining room interior','hotel lobby interior sofas','restaurant interior tables','home office interior','apartment kitchen interior','hotel room bed interior','interior furniture sitting room','hotel breakfast room interior','meeting room interior chairs']
seen={r['title'] for r in json.load(open('data/online_images/credits.json'))}
authors=collections.Counter()
rng=random.Random(149)
def download(c):
    p=dst/(hashlib.sha1(c['title'].encode()).hexdigest()[:12]+'.jpg')
    try:
        if not p.exists():
            with urllib.request.urlopen(urllib.request.Request(c['thumb'],headers={'User-Agent':UA}),timeout=25) as r:
                data=r.read()
            im=Image.open(io.BytesIO(data)).convert('RGB')
            if im.width<1150:return
            x=np.asarray(im.resize((640,400)).convert('L'),float)
            if x.std()<24 or x.mean()<48 or x.mean()>222 or np.mean(abs(np.diff(x,axis=1)))<3:return
            p.write_bytes(data)
        c['local']=p.name
        p.with_suffix('.json').write_text(json.dumps(c,ensure_ascii=False),encoding='utf8')
        return 1
    except Exception as e:print(str(e)[:60],flush=True)
    finally:time.sleep(.65)
with ThreadPoolExecutor(3) as pool:
 for q in queries:
    try:items=candidates(q)
    except Exception as e:print(q,e,flush=True);continue
    rng.shuffle(items);items.sort(key=lambda x:not x['focal_35mm'])
    selected=[]
    for c in items:
        if c['title'] in seen or c['width']<1800 or not 1.15<=c['width']/c['height']<=1.89 or not c['license'] or authors[c['author']]>=10:continue
        if not c['thumb'] or any(x in c['title'].lower() for x in ['collage','360°','panorama','rendering']):continue
        c['query']=q;selected.append(c);authors[c['author']]+=1;seen.add(c['title'])
        if len(selected)>=12:break
    print(q,sum(x or 0 for x in pool.map(download,selected)),len(list(dst.glob('*.jpg'))),flush=True)
    time.sleep(.5)
