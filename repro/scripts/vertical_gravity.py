"""Estimate gravity from vertical vanishing lines, with known focal length."""
import numpy as np


def vertical_lines(img, K):
    import cv2
    lines = cv2.createLineSegmentDetector().detect(np.asarray(img.convert("L")))[0]
    if lines is None:
        return np.empty((0, 4))
    p, q = np.split(lines.reshape(-1, 4).astype(float), 2, axis=1)
    dx, dy = (q - p).T
    valid = (abs(dy) > max(img.size) * .05) & (abs(dx) < .45 * abs(dy))
    x, y = (((p + q) / 2 - K[:2, 2]) / K[0, 0]).T
    slope = dx[valid] / dy[valid]
    return np.column_stack((np.ones(len(slope)), y[valid]*slope-x[valid], slope, abs(dy[valid])))


def fit(lines, tolerance=.02, support=.4):
    # A projected vertical has vanishing point (gx/gz, gy/gz).
    if len(lines) < 6:
        return None
    A, s, w = lines[:, :2], lines[:, 2], lines[:, 3]
    rng = np.random.default_rng(42)
    i, j = rng.integers(len(lines), size=(2, 1500))
    d = A[i, 1] - A[j, 1]
    valid = abs(d) > .2
    if not valid.any():
        return None
    i, j = i[valid], j[valid]
    b = (s[i]-s[j])/d[valid]
    pairs = np.column_stack((s[i]-A[i, 1]*b, b))
    pairs = pairs[(abs(pairs[:, 0]) < .2) & (abs(b) < .65)]
    if not len(pairs):
        return None
    error = abs(A @ pairs.T - s[:, None])
    best = pairs[np.argmax(w @ np.maximum(0, 1-(error/tolerance)**2))]
    for _ in range(3):
        mask = abs(A @ best - s) < tolerance
        if mask.sum() < 6 or w[mask].sum() < support*w.sum() or np.ptp(A[mask, 1]) < .3:
            return None
        weights = np.sqrt(w[mask])
        best = np.linalg.lstsq(A[mask]*weights[:, None], s[mask]*weights, rcond=None)[0]
    return best


def estimate(img, K, adaptive=False):
    lines = vertical_lines(img, K)
    best = fit(lines)
    retry = adaptive and best is None
    if retry:
        # Only accept a wider residual band if the narrow fit agrees and
        # vertical evidence spans both halves of the image.
        narrow = fit(lines, support=.30)
        wide = fit(lines, tolerance=.035)
        if narrow is not None and wide is not None and np.linalg.norm(narrow-wide) < .03:
            inliers = lines[abs(lines[:, :2] @ wide - lines[:, 2]) < .035]
            if (inliers[:, 1] < -.15).sum() >= 3 and (inliers[:, 1] > .15).sum() >= 3:
                best = wide
    stats = dict(lines=len(lines), fallback=best is None, retry=retry)
    if best is None:
        return np.eye(3), stats
    a, b = best
    pitch = np.arctan2(b, np.hypot(1, a))
    roll = -np.arctan(a)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    # Same x then z rotation convention as capture_stream.py.
    R = np.array([[cr, -sr*cp, sr*sp], [sr, cr*cp, -cr*sp], [0, sp, cp]])
    stats.update(pitch_deg=np.degrees(pitch), roll_deg=np.degrees(roll))
    return R, stats
