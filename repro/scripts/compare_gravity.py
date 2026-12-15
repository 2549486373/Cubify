"""Compare projected cuboids to CuTR's own 2D boxes. No ground truth involved."""
import json
from pathlib import Path
import numpy as np


def overlaps(row):
    corners = np.array(row["corners_m"])
    uv = corners @ np.array(row["K"]).T
    xy = np.clip(uv[:, :, :2] / uv[:, :, 2:], 0, row["image_size"])
    lo, hi = xy.min(1), xy.max(1)
    a, b = np.split(np.array(row["boxes_xyxy"]), 2, axis=1)
    inter = np.maximum(0, np.minimum(hi, b)-np.maximum(lo, a)).prod(1)
    iou = inter / ((hi-lo).prod(1)+(b-a).prod(1)-inter)
    return np.where((uv[:,:,2] > .05).all(1), iou, np.nan)


def main():
    base, test = [json.loads(Path(f"runs/gravity_{d}/predictions.json").read_text()) for d in ("level","lines")]
    rows = []
    for x,y in zip(base,test, strict=True):
        assert x["file"] == y["file"] and x["boxes_xyxy"] == y["boxes_xyxy"] and x["boxes"] == y["boxes"]
        pair = np.column_stack([overlaps(x),overlaps(y)])
        valid = pair[np.isfinite(pair).all(1)]
        rows.append(valid)
        print(x["file"],len(valid),valid.mean(0).round(4))
    print("per photo", np.mean([r.mean(0) for r in rows],0))
    print("per box", np.vstack(rows).mean(0))


if __name__ == "__main__":
    main()
