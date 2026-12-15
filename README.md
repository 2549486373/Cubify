# Cubify · 室内 3D 检测对比

**[打开交互式对比页面](https://2549486373.github.io/Cubify/)**　·　[下载离线 HTML](https://github.com/2549486373/Cubify/raw/refs/heads/main/runs/final_comparison.html)

在同一批 100 帧室内图上对比 5 组 CuTR 预测，涵盖 25 个场地、16 类标注。可直接在线浏览，也可以下载约 25 MB 的 HTML 离线打开。无需安装 Python 或下载模型。

[![同一帧的 3D 标注及五组 CuTR 预测，青色框与标注匹配，黄色虚线为标注](docs/preview.jpg)](https://2549486373.github.io/Cubify/)

用方向键切换画面，点击图片放大。选择「双图对比」可任意搭配两组配置。「实验汇总」会按当前阈值更新召回率、各类别结果和逐帧 CSV。

## 同一批图片，五组输入

| 配置 | 预测框 | Recall @ 0.25 | Recall @ 0.50 |
|---|---:|---:|---:|
| Original | 604 | 44.4% | 14.4% |
| Original + ARKit | 599 | 48.0% | 28.0% |
| Original + ARKit + Depth | 539 | 49.6% | 37.6% |
| Original + GeoCalib | 601 | 46.4% | 22.4% |
| Original + GeoCalib + Depth | 537 | 46.8% | 30.4% |

Original 使用 26 mm 等效焦距、居中主点和水平相机假设。ARKit 使用 Apple 提供的逐帧内参和由相机轨迹插值得到的重力方向。GeoCalib 从同一张转正的 RGB 图估计焦距与倾角。两组 Depth 都使用 CuTR RGB-D 和与 RGB 时间戳一致的 Apple LiDAR 深度。

分数至少为 0.50，按分数降序匹配 3D IoU 严格大于相应阈值的标注。250 个逐帧标注来自场景级 3D 框，同一物体可能重复出现，遮挡未逐帧核实。CuTR 做类别无关的定位，类别来自匹配的 GT。浅灰色框可能对应未标注的物体。

## 复现

输入在 [data/arkitscenes100](data/arkitscenes100)。重建页面时可以沿用 HTML 中已保存的预测，不需要 GPU。

```bash
python -m pip install numpy scipy Pillow
python -X utf8 -I repro/scripts/final_review.py --from-html
```

重新推理使用 Python 3.11 和支持 CUDA 的 PyTorch 与 torchvision。在安装这两项后，从项目根目录运行以下命令。

```bash
git submodule update --init
python -m pip install numpy scipy Pillow matplotlib timm tifffile webdataset==0.2.86 https://github.com/cvg/GeoCalib/archive/refs/heads/main.zip
mkdir -p models
curl -fL https://ml-site.cdn-apple.com/models/cutr/cutr_rgb.pth -o models/cutr_rgb.pth
curl -fL https://ml-site.cdn-apple.com/models/cutr/cutr_rgbd.pth -o models/cutr_rgbd.pth
curl -fL https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar -o models/geocalib-pinhole.tar
python -X utf8 -I repro/scripts/final_run.py
python -X utf8 -I repro/scripts/final_review.py
```

## 来源

- [Apple ARKitScenes](https://github.com/apple/ARKitScenes) 提供验证集图像、相机参数、深度和标注。参阅[许可](data/arkitscenes100/LICENSE)和[致谢](data/arkitscenes100/ACKNOWLEDGEMENTS.txt)。
- [Apple Cubify Anything](https://github.com/apple/ml-cubifyanything) 提供 CuTR 的实现与[模型使用条款](https://github.com/apple/ml-cubifyanything/blob/main/LICENSE_MODEL)。仓库以子模块固定源码版本。
- [GeoCalib](https://github.com/cvg/GeoCalib) 提供单张 RGB 标定模型。
- [复现实验记录](repro/README.md) 涵盖另行开展的 CA-1M 实验。早期演示照片的来源见 [Wikimedia Commons 署名清单](data/online_images/credits.json)。
