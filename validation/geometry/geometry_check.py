"""Evaluate feature matches against known transforms of seeded numerical inputs."""
import json
import platform
from collections import Counter

import cv2
import numpy as np

WIDTH, HEIGHT = 512, 384
SEEDS = (42, 43, 44)
RATIO = 0.8
LIMIT_PX = 3.0
PERSPECTIVE = np.array([[.96, -.105, 27.], [.12, .94, -16.], [.00012, -.00018, 1.]])
CASES = {
    "shift": (np.array([[1., 0., 19.], [0., 1., -13.], [0., 0., 1.]]), False),
    "turn_and_shrink": (np.vstack([cv2.getRotationMatrix2D((256, 192), 25, .8),
                                   [0., 0., 1.]]), False),
    "perspective": (PERSPECTIVE, False),
    "perspective_occluded": (PERSPECTIVE, True),
}


def fixture(seed, case):
    """Create a textured test pair in memory, including one repeated patch."""
    rng = np.random.default_rng(seed)
    source = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    for scale, weight in [(32, .25), (8, .4), (3, .35)]:
        coarse = rng.random((HEIGHT // scale, WIDTH // scale), dtype=np.float32)
        source += weight * cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    source = np.clip(255 * source, 0, 255).astype(np.uint8)
    source[148:212, 290:354] = source[64:128, 60:124]
    truth, occluded = CASES[case]
    target = cv2.warpPerspective(source, truth, (WIDTH, HEIGHT), borderValue=127)
    if occluded:
        target[28:162, 24:166] = 127
    return source, target, truth


def ratio_matches(first, second, binary=False, ratio=RATIO):
    """Standalone equivalent of the repository's vision_utils.ratio_matches."""
    if first is None or second is None or not len(first) or len(second) < 2:
        return []
    norm = cv2.NORM_HAMMING if binary else cv2.NORM_L2
    pairs = cv2.BFMatcher(norm).knnMatch(first, second, k=2)
    return [m for m, n in pairs if m.distance < ratio * n.distance]


def filter_geometry(src, dst):
    """The filter receives candidate locations only. It cannot see the true warp."""
    if len(src) >= 4:
        estimate, mask = cv2.findHomography(src, dst, cv2.RANSAC, LIMIT_PX)
        if estimate is not None and mask is not None and np.isfinite(estimate).all():
            return mask.ravel().astype(bool)
    return np.zeros(len(src), dtype=bool)


def score(src, dst, keep, truth):
    """Forward projection errors in target pixels. Count both kinds of mistakes."""
    xy1 = np.column_stack([src, np.ones(len(src))])
    projected = xy1 @ truth.T
    if not np.isfinite(projected).all() or (projected[:, 2] == 0).any():
        raise ValueError("Invalid projection")
    error = np.linalg.norm(projected[:, :2] / projected[:, 2:] - dst, axis=1)
    good = error <= LIMIT_PX
    return {
        "candidates": len(src),
        "retained": int(keep.sum()),
        "correct_retained": int((keep & good).sum()),
        "incorrect_retained": int((keep & ~good).sum()),
        "correct_discarded": int((~keep & good).sum()),
        "incorrect_discarded": int((~keep & ~good).sum()),
    }


def evaluate(source, target, truth, method, matcher=ratio_matches):
    detectors = {"ORB": lambda: cv2.ORB_create(nfeatures=1500), "SIFT": cv2.SIFT_create}
    detector = detectors[method]()
    p, x = detector.detectAndCompute(source, None)
    q, y = detector.detectAndCompute(target, None)
    accepted = matcher(x, y, binary=method == "ORB", ratio=RATIO)
    src = np.array([p[m.queryIdx].pt for m in accepted], dtype=np.float64).reshape(-1, 2)
    dst = np.array([q[m.trainIdx].pt for m in accepted], dtype=np.float64).reshape(-1, 2)
    return score(src, dst, filter_geometry(src, dst), truth)


def run(matcher=ratio_matches):
    cv2.setNumThreads(1)
    rows, totals = [], {"SIFT": Counter(), "ORB": Counter()}
    for seed in SEEDS:
        for case in CASES:
            a, b, truth = fixture(seed, case)
            for method in totals:
                cv2.setRNGSeed(seed)
                counts = evaluate(a, b, truth, method, matcher)
                rows.append(dict(seed=seed, case=case, method=method, **counts))
                totals[method].update(counts)
    return {
        "python": platform.python_version(),
        "platform": [platform.system(), platform.machine()],
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "ratio": RATIO,
        "error_limit_px": LIMIT_PX,
        "totals": totals,
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
