Cells are `paper / **reproduced** [95 % CI, capture bootstrap]`. Reproduced numbers come from the released checkpoints on every released CA-1M val frame unless a row says otherwise (protocol: README). **GT ≤ 5 m**: boxes whose center is 5 m or more from the camera (7.6 % of released val boxes, by camera depth) are ignore regions. This is the variant the paper's numbers match; the paper does not state it. **all GT**: every released box.

### Table 2: CA-1M columns, CuTR rows (3D, class-agnostic, ≤100 detections)

| Model | AP25 | AR25 | AP50 | AR50 |
|---|---|---|---|---|
| CuTR (RGB-D), GT ≤ 5 m | 40.9 / **41.0** [38.6, 43.0] | 62.3 / **62.2** [60.0, 64.1] | 12.7 / **12.7** [11.5, 13.8] | 29.1 / **29.5** [27.7, 31.1] |
| CuTR (RGB-D), all GT | 40.9 / **38.1** [35.6, 40.6] | 62.3 / **57.9** [55.1, 61.0] | 12.7 / **11.8** [10.6, 13.0] | 29.1 / **27.4** [25.6, 29.1] |
| CuTR (RGB only), GT ≤ 5 m | 13.5 / **13.2** [11.8, 15.0] | 35.4 / **35.4** [33.5, 37.5] | 2.4 / **2.4** [1.9, 2.8] | 12.9 / **13.2** [12.1, 14.4] |
| CuTR (RGB only), all GT | 13.5 / **12.2** [10.8, 13.9] | 35.4 / **32.7** [30.5, 35.1] | 2.4 / **2.2** [1.8, 2.7] | 12.9 / **12.2** [11.1, 13.5] |

CuTR (RGB-D): 75,453 frames, 107 captures, 932,915 GT boxes (861,846 within 5 m).

CuTR (RGB only): 75,453 frames, 107 captures, 932,915 GT boxes (861,846 within 5 m).

### Table 3: CA-1M with FARO (laser) depth instead of ARKit LiDAR depth

| Model | AP25 | AR25 | AP50 | AR50 |
|---|---|---|---|---|
| CuTR (RGB-D), FARO depth, GT ≤ 5 m | 46.7 / **44.5** [42.3, 46.8] | 67.2 / **65.1** [63.1, 67.0] | 15.6 / **14.4** [13.1, 15.7] | 33.1 / **31.4** [29.6, 33.1] |
| CuTR (RGB-D), FARO depth, all GT | 46.7 / **41.8** [39.5, 44.6] | 67.2 / **61.2** [58.7, 63.9] | 15.6 / **13.5** [12.3, 14.8] | 33.1 / **29.4** [27.7, 31.3] |
| ↳ same frames, ARKit depth, GT ≤ 5 m | 40.9 / **41.1** [38.6, 43.0] | 62.3 / **62.2** [60.1, 64.1] | 12.7 / **12.7** [11.5, 13.8] | 29.1 / **29.5** [27.8, 31.1] |
| ↳ same frames, ARKit depth, all GT | 40.9 / **38.1** [35.5, 40.6] | 62.3 / **57.9** [55.1, 61.0] | 12.7 / **11.8** [10.6, 13.0] | 29.1 / **27.4** [25.6, 29.1] |

Run on every 2nd frame (37,755 frames); the ARKit rows are the full run scored on the same frames.

### Paired differences on identical frames (3D)

Cells are `paper Δ / **reproduced Δ** [95 % CI, paired capture bootstrap]`. The paper reports no AP for the resolution ablation.

| Comparison | ΔAP25 | ΔAR25 | ΔAP50 | ΔAR50 |
|---|---|---|---|---|
| FARO − ARKit depth, GT ≤ 5 m | +5.8 / **+3.5** [+2.9, +4.0] | +4.9 / **+2.8** [+2.5, +3.3] | +2.9 / **+1.7** [+1.4, +2.0] | +4.0 / **+1.9** [+1.6, +2.2] |
| FARO − ARKit depth, all GT | +5.8 / **+3.7** [+3.1, +4.5] | +4.9 / **+3.3** [+2.8, +3.9] | +2.9 / **+1.7** [+1.4, +2.0] | +4.0 / **+2.0** [+1.7, +2.3] |
| RGB 512×384 − 1024×768, GT ≤ 5 m | — / **-3.0** [-3.5, -2.6] | -3.0 / **-3.2** [-3.6, -2.9] | — / **-1.8** [-2.1, -1.5] | -3.1 / **-3.0** [-3.3, -2.8] |
| RGB 512×384 − 1024×768, all GT | — / **-2.8** [-3.2, -2.5] | -3.0 / **-3.0** [-3.3, -2.7] | — / **-1.7** [-1.9, -1.4] | -3.1 / **-2.8** [-3.0, -2.6] |
| RGB 256×192 − 1024×768, GT ≤ 5 m | — / **-11.3** [-12.0, -10.7] | -11.6 / **-11.8** [-12.4, -11.1] | — / **-5.1** [-5.7, -4.7] | -9.6 / **-9.4** [-9.9, -8.9] |
| RGB 256×192 − 1024×768, all GT | — / **-10.6** [-11.2, -10.0] | -11.6 / **-11.1** [-11.7, -10.5] | — / **-4.8** [-5.3, -4.3] | -9.6 / **-8.7** [-9.3, -8.3] |

### Table 9: RGB input resolution (depth fixed at 256×192)

| RGB | 2D AR50 | 2D AR75 | 3D AR25 | 3D AR50 |
|---|---|---|---|---|
| 1024x768, GT ≤ 5 m | 83.6 / **82.3** [80.3, 84.1] | 55.2 / **54.9** [52.1, 57.0] | 62.3 / **62.2** [60.1, 64.1] | 29.1 / **29.5** [27.8, 31.1] |
| 1024x768, all GT | 83.6 / **78.2** [75.3, 81.2] | 55.2 / **51.6** [48.6, 54.5] | 62.3 / **57.9** [55.1, 61.0] | 29.1 / **27.4** [25.6, 29.1] |
| 512x384, GT ≤ 5 m | 81.7 / **80.3** [78.1, 82.2] | 52.2 / **51.9** [49.3, 54.2] | 59.3 / **59.1** [56.6, 61.0] | 26.0 / **26.5** [24.7, 28.0] |
| 512x384, all GT | 81.7 / **76.1** [72.8, 79.1] | 52.2 / **48.7** [45.8, 51.5] | 59.3 / **54.9** [51.8, 57.9] | 26.0 / **24.6** [22.8, 26.3] |
| 256x192, GT ≤ 5 m | 81.1 / **71.2** [68.6, 73.5] | 51.9 / **42.4** [39.7, 44.8] | 50.7 / **50.5** [48.0, 52.7] | 19.5 / **20.1** [18.6, 21.4] |
| 256x192, all GT | 81.1 / **67.0** [63.5, 70.4] | 51.9 / **39.5** [36.6, 42.5] | 50.7 / **46.9** [43.9, 49.8] | 19.5 / **18.6** [17.1, 20.2] |

2D GT is the released `box_2d_rend` (box of the visible mask). Scored against `box_2d_proj` (box of the projected 3D box) instead, 2D AR is much lower (see metrics JSON, `2d_proj`).

### Table 10: 3D AR25 by distance (GT box-center camera depth z; Euclidean distance in parentheses)

| RGB | near 0–2 m | medium 2–4 m | far 4–5 m | beyond 5 m (not in paper) |
|---|---|---|---|---|
| 1024x768 | 68.4 / **68.6** (69.7) | 58.8 / **57.7** (59.1) | 40.0 / **39.2** (43.8) | — / **5.5** (9.8) |
| 512x384 | 66.4 / **66.6** (67.9) | 54.5 / **53.0** (54.6) | 35.4 / **34.1** (38.8) | — / **4.7** (8.4) |
| 256x192 | 59.1 / **59.3** (60.7) | 44.5 / **43.0** (44.7) | 24.8 / **24.0** (27.7) | — / **2.9** (5.6) |

Resolution runs use every 2nd frame (37,755 frames); the 1024×768 row is the full run scored on the same frames.
