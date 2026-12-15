# Reproducing *Cubify Anything: Scaling Indoor 3D Object Detection* (arXiv 2412.04458, CVPR 2025)

This folder reproduces what the public release makes reproducible on one workstation (RTX 5070 12 GB, Windows 11):

| Paper item | Status here | How |
|---|---|---|
| Table 2: CuTR (RGB-D) and CuTR (RGB only) on CA-1M | **Reproduced** (with GT beyond 5 m ignored; inferred protocol) | Released checkpoints on all 75,453 released val frames |
| Table 3: CuTR (RGB-D) with FARO (laser) depth | **Partly reproduced**: FARO helps, but by ~60 % of the paper's gain | Same RGB-D checkpoint, FARO depth resampled into the RGB camera |
| Table 9: RGB resolution ablation (2D AR50/75, 3D AR25/50) | **Reproduced except 2D AR at 256×192** (test-time) | Same RGB-D checkpoint fed 512×384 / 256×192 RGB (see note) |
| Table 10: 3D AR25 by distance | **Reproduced** | Same runs as Table 9 |
| Sec. 3.2 / Supp. 7.2: per-frame GT generation | **Re-implemented and checked** | Released world boxes + poses + FARO depth → per-frame labels, compared with released labels |
| CuTR training, Tables 4, 5, 7, 8 (pre-training, backbone size/init) | Not reproduced | No training code released; needs 32×V100-scale compute and the 1.6 TiB train split |
| Point-based / Cube R-CNN baselines (Tables 2, 3, 6) | Not reproduced | Each needs full training on CA-1M (MMDetection3D + MinkowskiEngine, Linux) |
| SUN RGB-D / Omni3D / ScanNet++ columns, Table 6 | Not reproduced | Need training; ScanNet++ also needs a data-access agreement |

Results: see [RESULTS.md](RESULTS.md).

## Setup

```bash
conda create -n cubify python=3.11 -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # Blackwell (sm_120) needs cu128+
pip install scipy tifffile timm "webdataset==0.2.86" Pillow numpy shapely scikit-learn   # sklearn: label analysis only
# upstream code: github.com/apple/ml-cubifyanything (cloned to ../ml-cubifyanything). Its setup.py imports
# pkg_resources (gone from recent setuptools), so it is put on sys.path instead of `pip install -e`.
```

Data (CC BY-NC-ND 4.0) and weights (Apple ML Research Model Terms; both non-commercial): `data/ca1m/download_val.sh`
downloads the 107 val captures (59.9 GiB, sizes verified against the CDN); weights come from
`https://ml-site.cdn-apple.com/models/cutr/cutr_{rgbd,rgb}.pth` into `models/`.

## Commands from the project root with the cubify environment active

```bash
PY="python -I"
$PY repro/tests/test_geometry.py && $PY repro/tests/test_metrics.py && $PY repro/tests/test_render_gt.py

# inference (raw predictions + GT dumped per capture; resumable)
$PY repro/scripts/run_inference.py --model models/cutr_rgbd.pth --out runs/rgbd_arkit
bash repro/scripts/run_queue.sh            # rgb, rgbd_faro, rgbd_rgb512, rgbd_rgb256

# evaluation + tables (CPU; ~15 min per full run)
bash repro/scripts/evaluate_all.sh         # = the commands below for every finished run, then make_tables
$PY repro/scripts/evaluate.py runs/rgbd_arkit --bootstrap 200
$PY repro/scripts/evaluate.py runs/rgbd_arkit --every-nth 2 --tag every2   # same frames as the ablation runs
$PY repro/scripts/make_tables.py           # also paired-bootstrap CIs of the ablation differences
$PY repro/scripts/protocol_sensitivity.py runs/rgbd_arkit runs/rgb --every-nth 1   # which range rule fits the paper
# Table 3 diagnostics (every 10th frame): FARO at 256x192, FARO holes filled with ARKit depth
$PY repro/scripts/run_inference.py --model models/cutr_rgbd.pth --depth-source gt --gt-depth-scale 0.5 --every-nth 10 --out runs/rgbd_faro256_n10
$PY repro/scripts/run_inference.py --model models/cutr_rgbd.pth --depth-source gt --gt-depth-fill arkit --every-nth 10 --out runs/rgbd_faro_fill_n10

# qualitative demo: RGB-only CuTR on 10 random Wikimedia Commons indoor photos (assumes level camera, EXIF focal)
$PY repro/scripts/fetch_online_images.py data/online_images --seed 0      # then --seed 1 --redo 2 5 8 (see script)
$PY repro/scripts/predict_images.py data/online_images --model models/cutr_rgb.pth --out runs/online_demo
# Emphasize larger objects. The 2D area cutoff also removes small and distant objects.
$PY repro/scripts/predict_images.py data/online_images --long-side 1024 --score-thresh 0.5 --min-area 0.015 --out runs/online_tuned

# per-frame GT pipeline
$PY repro/scripts/fit_label_pipeline.py --calib <6 tars> --val <6 tars> --out runs/labels/fit_v1.json
$PY repro/scripts/regen_labels_eval.py --config runs/labels/fit_v1.json --run runs/rgbd_arkit --tars <held-out tars> --every-nth 5 --out runs/labels/regen_eval_v2.json
$PY repro/scripts/analyze_selection.py dump --tars <12 tars> --long-side 960 --out runs/labels/sel_feats_960.npz
$PY repro/scripts/analyze_selection.py fit --feats runs/labels/sel_feats_960.npz --out runs/labels/sel_fit_960.json
```

## Evaluation protocol (and what the paper leaves unspecified)

* **Frames.** Every frame of the released val split that has ≥1 GT box (75,453 frames, 107 captures, 932,915 boxes).
  The release is a ~10 fps subsample; the paper's "over 1.8M validation frames" refers to the full-rate video.
  The paper does not say which frames it evaluated.
* **Inputs.** Exactly the upstream preprocessing (`Augmentor`/`Preprocessor`): RGB 1024×768 (or 768×1024), ARKit
  depth 256×192, `T_gravity` from the data. Full FP32 (TF32 disabled). TF32 changes metrics by <0.5 points, but
  BF16 autocast costs about 3.6 points of AP25, so FP32 is used throughout.
* **Detections.** The model's own top-100 per image, no score threshold, no NMS (CuTR uses none). All top-100
  entries carry the supervised foreground label, so no query is counted twice.
* **3D IoU.** Exact IoU for gravity-aligned boxes: rotated-rectangle intersection in the gravity frame × vertical
  overlap. Every released GT box and every prediction is gravity-aligned (checked: max deviation 5e-7). Validated
  against Shapely (max error 3e-15) and Monte-Carlo sampling (`tests/test_geometry.py`).
* **AP/AR.** MMDetection3D `indoor_eval` protocol (used by the point-based baselines the paper compares with),
  class-agnostic: per frame, greedy matching in score order to the max-IoU GT (strict `>` threshold, duplicates =
  FP), detections pooled over all frames, VOC all-point AP, AR = final recall. The paper names no toolkit.
* **2D AR50/AR75 (Tables 8/9).** Predicted 2D boxes vs the released `box_2d_rend` (2D box of the rendered visible
  mask), same matching, with and without the range cap below. The alternative `box_2d_proj` (2D box of the
  projected 3D box) gives far lower recall (AR50 58.5 vs 78.2) and is reported only in the metrics JSON.
* **Distance buckets (Table 10).** The paper says "near (0–2 m), medium (2–4 m), far (4–5 m)" but not how distance is
  measured. Primary: GT box-center camera depth z; Euclidean distance is reported alongside. 7.6 % of released val
  boxes lie 5 m or more away in depth (9.6 % by Euclidean distance; up to about 10 m). The paper's buckets do not
  cover them, so they get a separate "beyond 5 m" bucket.
* **Range cap (GT ≤ 5 m).** Every metric is reported twice: against all released boxes, and with boxes whose
  center is ≥ 5 m from the camera (depth z) treated as ignore regions. Detections matched to an ignored box are
  dropped, and ignored boxes do not count toward recall. The paper does not state its protocol. Its Table 2
  numbers for both CuTR models match the capped variant within 0.43 points on all eight metrics (e.g. RGB-D
  40.9/62.3/12.7/29.1 vs 41.0/62.2/12.7/29.5), while the all-GT variant is up to 4.4 points lower. Cutoffs of 4–7 m,
  a Euclidean cutoff, and deleting rather than ignoring distant boxes all fit worse or no better
  (`protocol_sensitivity.py`, RESULTS.md). The capped variant is therefore the primary comparison; the all-GT
  numbers are shown alongside.
* **Table 9 resolution.** The paper's wording ("we purposefully decrease the RGB resolution given to CuTR") suggests
  one model evaluated at several resolutions; here the released model gets antialiased bilinear-downscaled RGB
  with intrinsics scaled to match, and depth stays at 256×192. The paper's training augmentation (Supp. 8.1) samples
  image sizes of 0.25–1.25 × 1024 and RGB:depth ratios of 1, 2 and 4, so these inputs lie within the released
  model's training distribution.
* **Table 3 FARO depth.** The 512×384 FARO depth is rendered with the registered (`gt`) intrinsics, which differ from
  the RGB (`wide`) intrinsics by ~1 %. It is resampled (nearest) onto the RGB camera's grid at 512×384
  (RGB:depth ratio 2, one of the ratios used in training). Unregistered (0) pixels go through the upstream depth
  standardisation, which fills them with the mean.
* **Ablation frames.** Table 3/9/10 runs use every 2nd frame (37.7k frames) to save GPU time. Their 1024×768/ARKit
  reference is the full run scored on exactly the same frames (`--every-nth 2`).
* **Uncertainty.** 95 % confidence intervals from a capture-level bootstrap (200 resamples of the 107 captures),
  computed exactly by re-weighting one global score ordering (`PooledDetections`, unit-tested against explicit
  resampling).
  Ablation differences (FARO vs ARKit, RGB resolution) use a paired bootstrap over captures on identical frames,
  which is much tighter than comparing two marginal intervals.

## Issues found in the public release (worked around without modifying upstream)

1. `Augmentor.package` matches keys built with `os.path.join`, so on Windows (`wide\image`) every measurement is
   silently dropped and the model crashes with `KeyError: 'wide'`. Fix: pass keys with the native separator.
2. WebDataset 0.2.86 cannot open `file:///C:/...` URIs on Windows; relative paths work.
3. `dataset.read_instances` references an undefined `box_type` for frames with zero instances. No released val frame
   is empty, and those frames are skipped (the paper only counts frames with ≥1 box).
4. `setup.py` imports `pkg_resources`, which recent setuptools no longer ships.
5. Captures are pre-rotated upright: 54 are landscape, 29 portrait and 24 switch orientation mid-capture. Any
   fixed-size resizing must be orientation-aware.
6. 0.74 % of released per-frame boxes (27/107 captures) have ids that are absent from the capture's
   `world.gt/instances.json`, so no reconstruction from world boxes can produce them.

## Layout

```
repro/cubify_repro/geometry.py    exact gravity-aligned 3D IoU, 2D IoU
repro/cubify_repro/metrics.py     VOC/MMDet3D-style matching, AP/AR
repro/cubify_repro/render_gt.py   per-frame GT generation (ray-cast rendering, frustum/occlusion cuts)
repro/cubify_repro/compare.py     paired capture-bootstrap of metric differences between two runs
repro/scripts/run_inference.py    released CuTR → raw predictions + GT per capture (runs/<name>/preds/*.npz)
repro/scripts/evaluate.py         metrics (+ bootstrap CIs) → runs/<name>/metrics*.json, per_capture*.npz
repro/scripts/evaluate_all.sh     score every finished run, rebuild tables
repro/scripts/make_tables.py      paper-vs-reproduced tables
repro/scripts/protocol_sensitivity.py  re-score runs under alternative far-GT rules (range-cap check)
repro/scripts/fetch_online_images.py / predict_images.py    qualitative demo on internet photos (runs/online_demo)
repro/scripts/fit_label_pipeline.py / regen_labels_eval.py   GT pipeline fit + held-out check
repro/scripts/analyze_selection.py                          which keep/drop rule explains the released labels
repro/scripts/inspect_gt.py, explore_world_vs_frame.py       data exploration used to design the above
repro/tests/                      unit tests (geometry, metrics, renderer)
```
# Indoor photo runs

From the workspace root, run `python -X utf8 -I repro/scripts/rooms_run.py` in the cubify environment with the downloaded image pools. The default uses CuTR RGB and only the GeoCalib rotation. It reuses cached RGB predictions and writes `runs/rooms100/rgb.html` and `runs/sun_examples/rgb.html`. The Commons set uses EXIF equivalent focal length or 26 mm when missing. SUN RGB-D uses its recorded K scaled to the image size. Add `--with-depth` to reproduce the historical depth comparisons.

