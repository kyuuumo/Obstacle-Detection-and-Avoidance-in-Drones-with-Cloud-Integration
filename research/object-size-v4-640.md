# Object size and missed detections

31 December 2026 — follow-up to the [confidence sweep](threshold-v4-640.md). Small image-space obstacles are particularly relevant to the intended aerial detection application, so the overall recall numbers need to be broken down by bounding-box area.

## Method

Reused the fixed-threshold predictions and missed-box records from the v4 experiment. No new inference or training was required. The original archive SHA-256 was verified, and all 377 validation images and their 377 label files were byte-identical to the archive. Every image is 640 × 640. Each missed GT box was matched to its annotation by image, class and rounded pixel coordinates, accounting for multiplicity, and the per-size totals were reconciled with the original TP/FN counts.

Used COCO-style pixel-area cutoffs on the 640 × 640 exported images: small < 32² pixels, medium 32²–<96² pixels, and large ≥ 96² pixels. This is fixed-threshold recall, not COCO AP. Bounding-box area is an image-space proxy, not a measure of object distance. Descriptive 95% percentile intervals use 5,000 bootstrap resamples of whole validation images (seed 42), accounting for multiple objects in the same image. Thresholds were selected on this same validation set, so these intervals do not establish held-out performance.

## Annotation distribution

| Class | Small | Medium | Large | Total |
|---|---:|---:|---:|---:|
| airplane | 1 | 23 | 140 | 164 |
| balloon | 22 | 34 | 41 | 97 |
| bird | 0 | 46 | 87 | 133 |
| helicopter | 0 | 9 | 87 | 96 |
| kite | 12 | 59 | 59 | 130 |
| Total | 35 | 171 | 414 | 620 |

Small objects are only 5.65% of the annotated objects, are concentrated in 10 images, and 34/35 are balloons or kites. This means the apparent size effect is confounded by class and scene composition. There are no small annotated birds or helicopters in this split.

## Recall

Values are detected GT boxes / total GT boxes (recall).

| Checkpoint / cutoff | Small (n=35) | Medium (n=171) | Large (n=414) |
|---|---:|---:|---:|
| best1.pt / 0.70 | 1/35 (2.86%) | 50/171 (29.24%) | 216/414 (52.17%) |
| best1.pt / 0.34 (best F1) | 9/35 (25.71%) | 105/171 (61.40%) | 303/414 (73.19%) |
| best1.pt / 0.26 | 12/35 (34.29%) | 106/171 (61.99%) | 311/414 (75.12%) |
| best-new.pt / 0.70 | 2/35 (5.71%) | 69/171 (40.35%) | 266/414 (64.25%) |
| best-new.pt / 0.49 (best F1) | 3/35 (8.57%) | 81/171 (47.37%) | 294/414 (71.01%) |
| best-new.pt / 0.14 | 7/35 (20.00%) | 100/171 (58.48%) | 311/414 (75.12%) |

![Recall by object size and image-level bootstrap intervals](object-size-recall.png)

At the 0.5 FP/image operating points, both models detect exactly 311 large objects. best1.pt detects 12 small objects compared with 7 for best-new.pt. However, the small-object intervals are wide (16.7–40.7% and 6.7–48.1% respectively); this sample does not establish a reliable superiority claim.

## What persists after lowering confidence?

| Small-object diagnostic at 0.70 | best1.pt | best-new.pt |
|---|---:|---:|
| Valid match below threshold | 23 | 10 |
| Wrong-class candidate | 3 | 12 |
| Poor localization candidate | 5 | 4 |
| No matching candidate at floor | 3 | 7 |
| One-to-one conflict | 0 | 0 |
| Total missed | 34 | 33 |

At the 0.001 collection floor, best1.pt can match 24/35 (68.57%) and best-new.pt 12/35 (34.29%). The remaining misses are derived from the threshold report's diagnostic categories and reconciled with the actual floor FN totals. These are diagnostic ceilings under the fixed prediction/NMS settings, not operating points: the full validation experiment measured 21.71 and 4.32 false positives per image at that floor, respectively.

## Implications

- Overall recall obscures a major weakness on the small-object subset. Lower confidence helps but is insufficient.
- For a subsequent experiment, compare inference at a higher input resolution or overlapping tiles, using the same validation split and fixed matching protocol. Because the export already resizes to 640 × 640, upsampling cannot recover detail lost during preprocessing; original-resolution images would be preferable for a stronger test.
- A dedicated small-object evaluation set, balanced across classes and independent scenes, is needed before drawing strong conclusions about aerial detection. This experiment does not establish distance-dependent performance or safe real-world flight.

The held-out test split and inference defaults remain unchanged.

## Reproduce

From the repository root, using the unmodified v4 dataset and the stored threshold report:

```bash
python size_analysis.py --dataset data/v4 --report research/threshold-v4-640.json.gz --output runs/object-size-v4-640.json --plot runs/object-size-recall.png
```

[Machine-readable results](object-size-v4-640.json) include every previously selected threshold, the tested floor, class-by-size counts, image-bootstrap intervals and diagnostic counts. Three new unit tests cover area boundaries, rounded annotation identities (including duplicates), and empty strata; all 14 local tests passed.
