"""Save raw CuTR predictions. Gravity only rotates the decoded poses in released CuTR."""
from pathlib import Path
import os,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from indoor100 import work, root
from predict_images import (make_sample, ImageMeasurementInfo, DepthMeasurementInfo, Preprocessor,
    Augmentor, make_cubify_transformer, move_input_to_device, set_precision)
from PIL import Image
import torch
import numpy as np

@torch.no_grad()
def run(use_depth,mode='rgbd',*,depth_dir=None):
    folder=work/(mode if use_depth else 'rgb')
    folder.mkdir(exist_ok=True)
    ckpt=torch.load(root/'models'/('cutr_rgbd.pth' if use_depth else 'cutr_rgb.pth'),map_location='cpu',weights_only=True)['model']
    model=make_cubify_transformer(dimension=ckpt['backbone.0.patch_embed.proj.weight'].shape[0],depth_model=use_depth)
    model.load_state_dict(ckpt)
    model.eval().cuda()
    del ckpt
    aug=Augmentor(tuple(os.path.join('wide',k) for k in (['image','depth'] if use_depth else ['image'])))
    prep=Preprocessor()
    if mode=='scaled':
        import csv
        with open(work/'scale.csv') as f:
            ratios=np.array([float(row['ratio']) for row in csv.DictReader(f)])
        assert len(ratios)==100
    for i,r in enumerate(json.loads((work/'sources.json').read_text())):
        dst=folder/(r['name']+'.npz')
        if dst.exists():continue
        img=Image.open(work/'images'/(r['name']+'.png')).convert('RGB')
        sample,_=make_sample(img,26.)
        K=torch.tensor(r['K'],dtype=torch.float32)
        assert max(img.size)==1024
        wide=sample['sensor_info'].wide
        wide.image=ImageMeasurementInfo(size=img.size,K=K[None])
        if use_depth:
            z=np.load((depth_dir if depth_dir is not None else work/'depth')/(r['name']+'.npy'))
            if mode=='scaled':
                # Cross-fit on the other four folds, without using this frame's measured depth.
                z=z/np.float32(np.median(ratios[np.arange(len(ratios))%5 != i%5]))
            assert z.shape==img.size[::-1] or (depth_dir is not None and z.shape==(img.height//4,img.width//4))
            ratio={'512':2,'1024':1}.get(mode,4)
            dw,dh=img.width//ratio,img.height//ratio
            if mode=='arkit':
                z=np.load(work/'arkit'/(r['name']+'.npy'))
            if mode=='measured':
                z=np.load(work/'measured'/(r['name']+'.npy'))
            raw=torch.from_numpy(z)[None,None]
            if mode=='128':
                raw=torch.nn.functional.interpolate(raw,(dh//2,dw//2),mode='area')
            sample['wide']['depth']=torch.nn.functional.interpolate(raw,(dh,dw),mode='area')[0]
            kd=K.clone()
            kd[0]*=dw/img.width
            kd[1]*=dh/img.height
            wide.depth=DepthMeasurementInfo(size=(dw,dh),K=kd[None])
        batch=prep.preprocess([move_input_to_device(aug.package(sample),'cuda')])
        pred=model(batch)[0]
        np.savez(dst,scores=pred.scores.cpu().numpy(),xyzlhw=pred.pred_boxes_3d.tensor.cpu().numpy(),
                 R=pred.pred_boxes_3d.R.cpu().numpy(),xyxy=pred.pred_boxes.cpu().numpy())
        if i%20==19:print(folder.name,i+1,flush=True)

if __name__=='__main__':
    set_precision('fp32')
    if len(sys.argv)==1:
        run(False)
        run(True)
    for mode in sys.argv[1:]:
        assert mode in ('128','512','1024','arkit','scaled')
        run(True,mode)
