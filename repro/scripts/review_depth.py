"""Render saved metric estimates and CuTR depth inputs with per-scene scales."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

root = Path(__file__).resolve().parents[2]
files = sorted((root/"runs/metric_rgbd/depth").glob("*.npy"))
out = root/"runs/metric_rgbd/depth_review"
out.mkdir(exist_ok=True)

def render(ids, name, show_input=False):
    cols = 3 if show_input else 2
    fig, axes = plt.subplots(len(ids), cols, figsize=(5*cols+.6,3.85*len(ids)), layout="constrained")
    for ax, i in zip(axes, ids):
        path = files[i]
        z = np.load(path)
        h,w = z.shape
        rgb = ImageOps.exif_transpose(Image.open(root/"data/online_images"/(path.stem+".jpg"))).convert("RGB").resize((w,h),Image.LANCZOS)
        ax[0].imshow(rgb)
        ax[0].set_title(path.stem.replace("_","  ",1).replace("_"," ").title(),loc="left",weight="bold")
        im = ax[1].imshow(z,cmap="inferno_r",interpolation="nearest")
        ax[1].set_title(f"Estimated depth   |   {w} × {h}")
        if show_input:
            small = torch.nn.functional.interpolate(torch.from_numpy(z)[None,None],(round(h/4),round(w/4)),mode="area")[0,0].numpy()
            ax[2].imshow(small,cmap=im.cmap,norm=im.norm,interpolation="nearest")
            ax[2].set_title(f"CuTR input before normalization   |   {small.shape[1]} × {small.shape[0]}",fontsize=11)
        for a in ax: a.axis("off")
        bar=fig.colorbar(im,ax=ax[-1],shrink=.8,pad=.02)
        bar.ax.set_title("m",fontsize=10)
        bar.ax.invert_yaxis()
    fig.savefig(out/name,dpi=115)
    plt.close(fig)

render(range(len(files)),"all.jpg")
render([9,2,4],"focus.jpg")
render([9,2,4],"input.jpg",True)
