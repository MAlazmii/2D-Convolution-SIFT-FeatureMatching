# How many matches survive a geometry check?

On twelve synthetic image pairs, RANSAC raised the fraction of ORB candidates within three pixels of the true position from **96.36% to 99.65%**. That gain cost 405 geometrically correct matches. Another 33 incorrect matches still passed the filter.

A fitted transform can agree with a candidate even when that candidate misses the true position. The test generates each transform first, hides it from the matcher and filter, then uses it to score every candidate.

## Results

Counts pool three seeded textures per case. “Correct” means the target point fell within three pixels of the known projection. “Discarded” includes only the correct candidates that the filter removed.

| Transform | Method | Candidates | Retained | Correct among retained | Correct discarded |
| --- | --- | ---: | ---: | ---: | ---: |
| Translation | SIFT | 19,720 | 19,707 | 19,707 | 0 |
| Translation | ORB | 3,307 | 3,184 | 3,180 | 67 |
| Rotation and shrinkage | SIFT | 12,661 | 12,489 | 12,489 | 0 |
| Rotation and shrinkage | ORB | 2,006 | 1,852 | 1,843 | 79 |
| Perspective | SIFT | 15,424 | 15,282 | 15,282 | 0 |
| Perspective | ORB | 2,557 | 2,371 | 2,360 | 87 |
| Same perspective with occlusion | SIFT | 13,809 | 13,566 | 13,566 | 0 |
| Same perspective with occlusion | ORB | 2,290 | 2,011 | 2,002 | 172 |

Across all twelve inputs, 61,044 of 61,044 retained SIFT candidates and 9,385 of 9,418 retained ORB candidates met the tolerance. SIFT used its default detector settings. ORB requested 1,500 features per image. The different feature budgets, repeated use of the same textures and controlled planar warps limit any comparison between methods. These are counts of candidate matches. Several candidates may correspond to one physical location. The original notebook photographs remain unevaluated.

[Per-pair counts and pooled totals](results.json) · [Implementation](geometry_check.py) · [Tests](test_geometry.py)

## Reproduce the run

Use a fresh Python 3.11 environment. From the repository root, run the following commands.

```sh
python -m pip install -r validation/geometry/requirements.txt
python -m unittest discover -s validation/geometry -v
python validation/geometry/geometry_check.py > rerun.json
```

The recorded run used Python 3.11.7, NumPy 1.26.4 and OpenCV 4.11.0 on macOS arm64 with one OpenCV thread. Library builds and hardware can change keypoint selection and exact counts. The tests check the recorded totals, boundary cases, a live image pair and agreement with the repository matcher when present.

## Protocol

1. Generate 512 × 384 grayscale arrays with three texture scales, a repeated patch and seeds 42, 43 and 44. Apply a translation, a 25° rotation at 80% scale, a perspective warp and the same warp with a 142 × 134 pixel patch covered. The generator supplies both inputs in memory.
2. For each source descriptor, require the nearest distance to be less than 0.8 times the second nearest. Use L2 distance for SIFT and Hamming distance for ORB.
3. Fit a homography to the candidate locations with RANSAC at three pixels. Retain the mask returned by OpenCV. Score each correspondence separately using the Euclidean distance from the true projected position in the target array.
4. For ORB the correct fraction was 9,790 / 10,160 before filtering and 9,385 / 9,418 afterward. Those fractions measure geometric consistency within each candidate pool. The total number of possible matches is unknown.
