from pathlib import Path
import json,csv,collections
import numpy as np
work=Path(__file__).resolve().parents[2]/'runs/indoor100'
metrics=json.loads((work/'metrics.json').read_text())
names={'A':'RGB + GeoCalib','B':'RGB + GeoCalib + Large 256','C':'RGB + Large 256（水平）','128':'B · 128 回采至 256','512':'B · 512','1024':'B · 1024','scaled':'B · 五折尺度校正','arkit':'RGB + GeoCalib + ARKit 实测深度'}
frames=list(csv.DictReader((work/'per_frame.csv').open()))
lines=['# CuTR 室内三维框对照实验','','[逐图对比](compare.html) · [原图与来源](sources.json) · [每张图的统计](per_frame.csv) · [尺度偏差](scale.csv)','','在没有设备深度的三组主实验里，RGB + GeoCalib 的 3D AP25 最高。改变深度图分辨率的影响较小。Large 估计的绝对距离偏大，校正平均尺度能挽回部分损失。','','## 主实验与诊断对照','','前三行是主实验。后五行用来检验分辨率、尺度和深度来源的影响。','','|设置|AP25 (%)|AP50 (%)|AR25 (%)|预测框数|正确框数|精确率 (%)|召回率 (%)|空图数|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for k,name in names.items():
 r=metrics[k]['25']
 s=metrics[k]['50']
 n=sum(row['group']==k and int(row['detections_at_0.5'])==0 for row in frames)
 lines.append(f"|{name}|{100*r['AP']:.2f}|{100*s['AP']:.2f}|{100*r['AR']:.2f}|{r['detections']}|{r['tp']}|{100*r['precision']:.2f}|{100*r['recall']:.2f}|{n}|")
lines+=['','AP 和 AR 使用每图分数最高的 100 个框。后五列的检测置信度阈值为 0.5，正确框要求 3D IoU 大于 0.25 且同一标注只能匹配一次。空图指没有框达到阈值的图。所有指标均在相机坐标系中计算。','','## 样本与控制变量','','- 从 [Apple CA-1M 官方验证集清单](https://github.com/apple/ml-cubifyanything/blob/main/data/val.txt) 的本地缓存抽样，种子 20261214。100 段不同采集各随机选一帧，SHA-256 去重。69 张横图、31 张竖图。未按场景或识别结果挑选，不能视作 100 间不同的房间。','- 使用全部 1,202 个逐帧真值框，不限距离和类别，不做人为语义标注。包含近景和非家具物体，不能直接外推到房产网站的室内全景照。','- 三组共享原始 RGB 和记录的相机内参。A 使用 CuTR RGB，B、C 使用 CuTR RGB-D。B、C 输入相同的 Depth Anything V2 Metric Indoor Large 深度，B 使用 GeoCalib 的重力旋转，C 假设相机水平。官方推理仅在解码最后将旋转左乘到框上，所以 B、C 共用原始输出，中心、尺寸、分数相同。','- 采用任意倾角长方体的边与面裁剪及交集凸包体积计算 3D IoU。低于评估阈值的候选对允许提前淘汰。以整组分数排序，按仓库复现代码的一对一匹配和 VOC 积分计算 AP。','','## 深度诊断','','- RGB 长边 1024。米制深度先对齐到 RGB 尺寸，再用区域平均缩小。默认长边 256。CuTR 接口仅支持 1、2、4 倍比例，所以 128 实验先降采样再恢复至 256。1024 代表输入栅格大小，不代表模型原生预测的细节分辨率。','- 以每张图 ARKit 深度 0.1 至 10 米之间的像素为参照，先求每张图的估计深度与设备深度之比的中位数，再跨图汇总。100 张中 98 张大于 1，跨图中位数 1.291，10% 至 90% 分位为 1.102 至 1.788。ARKit 本身也存在噪声。','- 尺度实验按帧序号模 5 分组，使用其余四组比值的中位数作除数，在独立一组上预测。该诊断需要同域实测样本，不能把 1.29 当作任意照片通用常数。','- ARKit 对照只替换深度来源，保持同一 GeoCalib 和内参。该对照使用设备深度，不能用于只有 RGB 的场景。','','## 复现','','在仓库根目录用已安装 GeoCalib 和 Transformers 的 cubify 环境运行。保留现有文件时脚本会复用深度和推理缓存，修改输入时请使用独立输出目录。','','```powershell','$py = "$HOME/miniconda3/envs/cubify/python.exe"','& $py -I repro/scripts/indoor100.py sample depth geo','& $py -I repro/scripts/indoor100_scale.py','& $py -I repro/scripts/indoor100_infer.py','& $py -I repro/scripts/indoor100_infer.py 128 512 1024 arkit scaled','& $py -I repro/scripts/indoor100_eval.py 128 512 1024 arkit scaled','& $py -I repro/scripts/indoor100_gallery.py','& $py -I repro/scripts/indoor100_report.py','```']
(work/'report.md').write_text('\n'.join(lines),encoding='utf8')
