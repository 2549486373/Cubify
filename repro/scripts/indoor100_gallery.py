"""Standalone HTML comparison, with the three original methods and reference annotations."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from indoor100_eval import work, corners, configs, load, gt
from PIL import Image
import io,base64
rows=json.loads((work/'sources.json').read_text())
angles=json.loads((work/'angles.json').read_text())
metrics=json.loads((work/'metrics.json').read_text())
def pack(c,s=None):
    return {'v':c.round(5).tolist(),'s':None if s is None else s.round(5).astype(float).round(5).tolist()}
payload=[]
for r in rows:
    buf=io.BytesIO()
    Image.open(work/'images'/(r['name']+'.png')).convert('RGB').save(buf,'JPEG',quality=87)
    rec=dict(id=r['name'],img=base64.b64encode(buf.getvalue()).decode(),K=r['K'],url=r['url'])
    rec['gt']=pack(corners(*gt(r)))
    for label,folder,use in configs:
        s,a,R=load(r,folder,np.array(angles[r['name']]['R']) if use else np.eye(3))
        rec[label]=pack(corners(a,R),s)
    payload.append(rec)
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CuTR · CA-1M 100</title>
<style>
*{box-sizing:border-box} body{margin:2.5vw;background:#101922;color:#f4f6f7;font:16px system-ui}h1{font-size:25px;margin:0} header,nav,.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
p,small,a{color:#b8cbd6}nav{margin:22px 0}button,select{background:#253846;color:white;padding:9px;border-radius:6px;border:1px solid #48616e}button{cursor:pointer}label{display:flex;gap:6px;align-items:center}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));gap:14px}article{background:#192734;padding:12px;border-radius:10px}canvas{width:100%;display:block;margin-top:12px}b{font-size:16px}em{font-style:normal;color:#56e2cc}input{accent-color:#56e2cc}footer{margin-top:16px;font-size:14px;color:#b8cbd6}
</style>
<header><h1>CuTR · 100 张室内图</h1><a id="url">Apple CA-1M 原始采集包（TAR）</a></header>
<p>同一帧、同一内参。青色为预测，黄色虚线为数据集标注。点击图片可放大。</p>
<nav><button id="prev">← 上一张</button><select id="pick"></select><button id="next">下一张 →</button>
<label>置信度 <input id="thr" type="range" min="0" max="1" value=".50" step=".01"><span id="score"></span></label>
<label><input id="ref" type="checkbox">叠加真实框</label><label><input id="show" type="checkbox" checked>显示预测</label></nav>
<main></main><footer id="foot"></footer>
<script>
const rows=DATASET, labels=['A · RGB + GeoCalib','B · RGB + GeoCalib + Large 深度','C · RGB + Large 深度（假设水平）'];
const el=id=>document.getElementById(id), pick=el('pick'),t=el('thr'),img=new Image();
rows.forEach((r,i)=>pick.add(new Option(r.id,i)));
const cards=labels.map(name=>{let a=document.createElement('article');a.innerHTML='<b>'+name+'</b><p></p><canvas></canvas>';document.querySelector('main').append(a);a.lastChild.onclick=()=>document.fullscreenElement?document.exitFullscreen():a.lastChild.requestFullscreen();return a});
const edges=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
function draw(){let r=rows[pick.selectedIndex],K=r.K;el('score').textContent=(+t.value).toFixed(2);
cards.forEach((card,i)=>{let c=card.lastChild;c.width=img.width;c.height=img.height;let ctx=c.getContext('2d');ctx.drawImage(img,0,0);
function group(g,gt){let count=0;ctx.strokeStyle=gt?'#ffdc59':'#00f6e6';ctx.lineWidth=gt?3:2.5;ctx.setLineDash(gt?[9,6]:[]);
g.v.forEach((box,j)=>{if(!gt&&g.s[j]<+t.value)return;count++;if(!gt&&!el('show').checked)return;
const uv=p=>[K[0][0]*p[0]/p[2]+K[0][2],K[1][1]*p[1]/p[2]+K[1][2]];
ctx.beginPath();for(let [a,b] of edges){let p=box[a],q=box[b];if(p[2]<.05&&q[2]<.05)continue;
const clip=(x,y)=>x.map((v,k)=>v+(.05-x[2])/(y[2]-x[2])*(y[k]-v));
if(p[2]<.05)p=clip(p,q);if(q[2]<.05)q=clip(q,p);ctx.moveTo(...uv(p));ctx.lineTo(...uv(q))}ctx.stroke()});return count}
let n=group(r['ABC'[i]],false);if(el('ref').checked)group(r.gt,true);
card.children[1].textContent='预测 '+n+' 个 · 标注 '+r.gt.v.length+' 个'})}
function load(){let r=rows[pick.selectedIndex];el('url').href=r.url;el('foot').textContent=r.id+'  ·  RGB 长边 1024 px，深度长边 256 px。方向键切换图片。';img.onload=draw;img.src='data:image/jpeg;base64,'+r.img}
function step(n){pick.selectedIndex=(pick.selectedIndex+n+rows.length)%rows.length;load()}
el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);pick.onchange=load;
for(let id of ['thr','ref','show'])el(id).oninput=draw;
document.onkeydown=e=>{if(['SELECT','INPUT'].includes(e.target.tagName))return;if(e.key==='ArrowLeft')step(-1);if(e.key==='ArrowRight')step(1)};load();
</script></html>"""
(work/'compare.html').write_text(page.replace('DATASET',json.dumps(payload,separators=(',',':'))),encoding='utf8')
