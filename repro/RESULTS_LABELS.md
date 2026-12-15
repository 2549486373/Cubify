## Per-frame ground-truth pipeline (paper Sec. 3.2 / Supp. 7.2)

**What the paper specifies.** World-space boxes are transformed into each registered frame, culled, rendered
"at a suitable resolution (e.g., 320x240)", cut to the frustum by back-projecting the mask, cut to the scene using
rendered depth (occlusion), and boxes "which have had too significant of a cut relative to the original box" are
removed. It gives no tolerances or thresholds, and the label-generation code is not released.

**What was built** (`cubify_repro/render_gt.py`):
- world → camera via the released pose;
- minimal gravity-aligned enclosing box for tilted boxes;
- exact per-pixel ray–box rendering;
- frustum cut = box-frame extent of the ray segments inside the box;
- occlusion cut against the released FARO depth (+5 cm);
- keep a box if ≥ 40 % of its volume is inside the frustum and ≥ 40 % of its rendered pixels are unoccluded.

The tolerance, margin and thresholds were fit on 6 calibration captures and scored on 6 different held-out
captures (`runs/labels/splits.txt`).

### Agreement with the released labels (6 held-out captures, every 5th frame: 1,020 frames, 11,285 released boxes)

| Measure | Value |
|---|---|
| Boxes kept by both: 3D IoU with the released box | median 0.975, mean 0.881; 69 % above 0.9 |
| Boxes kept by both: IoU of the visible-mask 2D box | median 0.919, mean 0.863 |
| Keep/drop vs released ids | precision 0.740, recall 0.837 |
| Released boxes with no counterpart (id absent from the world file, or no visible pixel in our render) | 2.0 % |

### Does it matter for the benchmark? Same CuTR (RGB-D) predictions scored against four label sets

All GT, no range cap; every 5th frame of the 6 held-out captures.

| Labels | GT boxes | AP25 | AR25 | AP50 | AR50 |
|---|---|---|---|---|---|
| Released (Apple) | 11,285 | 36.8 | 57.5 | 12.5 | 28.8 |
| Rebuilt (our keep/drop rule) | 12,769 | 33.7 | 51.6 | 11.7 | 26.1 |
| Rebuilt, only ids Apple labels in *some* frame of the capture | 11,112 | 34.7 | 54.5 | 12.3 | 27.9 |
| Rebuilt boxes, kept exactly where Apple kept them | 11,059 | 38.5 | 60.3 | 13.3 | 30.8 |

The keep/drop decision, not box geometry, accounts for most of the gap. With Apple's per-frame selection, the
rebuilt boxes score slightly *higher* than the released ones. This is partly because the 2 % of released boxes we
cannot reconstruct are missing from that row.

### Which keep/drop rule explains the released labels?

`analyze_selection.py`; 18.6k candidate boxes (every world box that projects into a frame) from the 12 captures.
Each rule was fit on the calibration captures and scored by F1 on the held-out captures.

| Rule | All candidates | Only ids labeled somewhere in the capture |
|---|---|---|
| cut volume / original volume ≥ t (the paper's wording) | 0.740 | 0.819 |
| in-frustum volume ≥ t₁ and unoccluded pixel fraction ≥ t₂ (used) | 0.796 | 0.869 |
| gradient-boosted classifier on all 8 features (upper bound for these features) | 0.801 | 0.872 |
| same rule, rendered at the paper's 320×240 instead of 960×720 | 0.796 | 0.869 |

Findings:
1. **A quarter of the candidates are never labeled in any frame of their capture.** These are world-file boxes
   that project into the image, and they make up 44 % of Apple's drops. The world files therefore hold more
   objects than the per-frame labels of a given capture use. Most of these objects are poorly visible: they are
   only 7 % of fully visible candidates.
2. **Given the capture's label set, the simple two-threshold rule reaches the ceiling of what our geometry
   explains** (F1 0.869 vs 0.872 for a learned classifier). Render resolution does not matter.
   - The remaining disagreement therefore comes from how Apple measures visibility, which we cannot observe.
     Per the paper, they use mesh-rendered depth, "coarse visibility from the subset of the mask closest to the
     camera", and lens distortion.
   - Example: Apple drops 16 % of objects in the label set that our render shows as fully inside the frustum
     and > 90 % unoccluded.
3. **Cut volume alone, as the paper words it, is a weaker predictor** (0.74) than combining it with the
   fraction of unoccluded pixels.
4. 0.74 % of released per-frame boxes (27 of 107 captures) carry ids absent from the capture's world file, so no
   reconstruction from the released world boxes can produce them.

**Bottom line.** The released per-frame labels can be regenerated with box geometry that matches closely (median
3D IoU 0.975). The keep/drop step cannot be matched exactly from the released data, and that alone moves
AP25 by about 3 to 5 points on the same predictions. Anyone regenerating CA-1M labels from the world boxes, for
example at the full 1.8M-frame rate, should expect metrics that are not directly comparable to the released-label
numbers.
