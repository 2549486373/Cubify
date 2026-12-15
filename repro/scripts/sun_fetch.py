from pathlib import Path
import struct,random,urllib.request,zlib,json,collections,io
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
work=Path('runs/sun_examples')
url='https://rgbd.cs.princeton.edu/data/SUNRGBD.zip'
D=json.loads((work/'index.json').read_text())
group=collections.defaultdict(dict)
for k,v in D.items():
    if not k.startswith('SUNRGBD/kv2/kinect2data/'):continue
    r,part=k.rsplit('/',1)
    if part in ('intrinsics.txt','scene.txt'): group[r][part]=k
    elif r.split('/')[-1] in ['image','depth']:group[r.rsplit('/',1)[0]][r.split('/')[-1]]=k
items=sorted(group)
random.Random(25).shuffle(items)
def one(pair):
    i,r=pair
    g=group[r]
    if len(g)!=4:return
    lo=min(D[k][0] for k in g.values());hi=max(D[k][0]+D[k][1]+500 for k in g.values())
    if hi-lo>6000000:return
    try:
        req=urllib.request.Request(url,headers={'Range':f'bytes={lo}-{hi}'})
        with urllib.request.urlopen(req,timeout=35) as resp:
            assert resp.status==206
            data=resp.read()
        def get(key):
            j,n,crc=D[g[key]]
            j-=lo
            assert data[j:j+4]==b'PK\x03\x04'
            start=j+30+sum(struct.unpack_from('<HH',data,j+26))
            buf=data[start:start+n]
            if data[j+8]==8:buf=zlib.decompress(buf,-15)
            assert zlib.crc32(buf)==crc
            return buf
        img=get('image');dep=get('depth')
        K=np.fromstring(get('intrinsics.txt').decode(),sep=' ').reshape(3,3)
        im=Image.open(io.BytesIO(img));d=np.asarray(Image.open(io.BytesIO(dep)),dtype=np.uint16)
        assert d.shape==im.size[::-1]
        z=((d>>3)|(d<<13)).astype('float32')/1000
        p=work/'pool';p.mkdir(exist_ok=True)
        name=f'{i:03d}'
        (p/(name+'.jpg')).write_bytes(img)
        (p/(name+'.png')).write_bytes(dep)
        np.save(p/(name+'.npy'),z)
        info=dict(key=r,files=g,url=url,scene=get('scene.txt').decode().strip(),K=K.tolist(),size=im.size,coverage=float((z>0).mean()))
        (p/(name+'.json')).write_text(json.dumps(info))
        print(name,info['scene'],im.size,round(info['coverage'],2),np.median(z),flush=True)
    except Exception as e:print(i,repr(e),flush=True)
with ThreadPoolExecutor(4) as pool:list(pool.map(one,enumerate(items[:48])))
