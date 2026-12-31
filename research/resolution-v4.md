# Inference resolution: 640, 960 and 1280

31 December 2026 — the [size breakdown](object-size-v4-640.md) showed especially poor small-object recall at the existing cutoff. This experiment asks whether enlarging the network input, without retraining either checkpoint, improves detection and what it costs in computation.

## Method

The same original Roboflow v4 export and checkpoints were used. All 377 validation images are already 640 × 640, with 620 annotated boxes (35 small, 171 medium, 414 large). The source images are identical in all six runs: only the network input size changes. The GT area strata are defined using the original 640px box coordinates, not the enlarged input.

All six configurations ran in the same free Colab Tesla T4 session, FP32, batch 8, Ultralytics 8.3.52 / PyTorch 2.14.1+cu130. The archive and both weight hashes were verified. Predictions were collected with confidence 0.001, NMS IoU 0.70 and max_det 300. The same confidence-ordered, class-aware, one-to-one matcher (IoU ≥ 0.50) was used on all runs. For each configuration, the 100-point confidence sweep was evaluated again. No retraining or test split evaluation took place.

The earlier 640px study reproduced exactly: TP, FP and FN at all 100 cutoffs for each checkpoint matched the stored results. The aggregate size counts reconciled at all 600 operating points.

## Comparable false-positive workload

Choose the highest total recall at or below 0.5 false-positive boxes per image independently for each configuration, using the same tie-break rule as the earlier sweep. This is an exploratory evaluation cap, not a safety requirement.

| Checkpoint | Size | Cutoff | TP | FP | FN | Precision | Recall | F1 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| best1.pt | 640 | 0.26 | 429 | 185 | 191 | 69.87% | 69.19% | .695 | .491 |
| best1.pt | 960 | 0.33 | 358 | 183 | 262 | 66.17% | 57.74% | .617 | .485 |
| best1.pt | 1280 | 0.40 | 257 | 180 | 363 | 58.81% | 41.45% | .486 | .477 |
| best-new.pt | 640 | 0.14 | 418 | 186 | 202 | 69.21% | 67.42% | .683 | .493 |
| best-new.pt | 960 | 0.34 | 392 | 186 | 228 | 67.82% | 63.23% | .654 | .493 |
| best-new.pt | 1280 | 0.49 | 283 | 182 | 337 | 60.86% | 45.65% | .522 | .483 |

Higher resolution reduced overall recall and peak F1 for both checkpoints, although its effect on different object sizes was not uniform.

![Resolution, recall and timing](resolution-tradeoff.png)

### Object size

| Checkpoint | Size | Small (n=35) | Medium (n=171) | Large (n=414) |
|---|---:|---:|---:|---:|
| best1.pt | 640 | 12 / 35 | 106 / 171 | 311 / 414 |
| best1.pt | 960 | 16 / 35 | 100 / 171 | 242 / 414 |
| best1.pt | 1280 | 17 / 35 | 89 / 171 | 151 / 414 |
| best-new.pt | 640 | 7 / 35 | 100 / 171 | 311 / 414 |
| best-new.pt | 960 | 10 / 35 | 108 / 171 | 274 / 414 |
| best-new.pt | 1280 | 17 / 35 | 97 / 171 | 169 / 414 |

At 1280px, both models recover more small objects, reaching 48.57% small-object recall, but detect 160 and 142 fewer large objects, respectively, compared with 640px. A single high-resolution pass is not the best general-purpose operating point on this validation set.

There are only 35 small objects across 10 images (34 balloons/kites). The size effect is confounded by class and scene composition. These are exploratory validation point estimates, not evidence of a general small-object performance improvement.

### At the same confidence cutoff

It is important not to confuse changing the resolution with changing the confidence policy. Holding the original 640px budget-selected cutoff fixed gives:

| Checkpoint | Cutoff | Size | Recall | FP/image |
|---|---:|---:|---:|---:|
| best1.pt | .26 | 640 | 69.19% | .491 |
| best1.pt | .26 | 960 | 62.26% | .671 |
| best1.pt | .26 | 1280 | 48.39% | .960 |
| best-new.pt | .14 | 640 | 67.42% | .493 |
| best-new.pt | .14 | 960 | 71.61% | .910 |
| best-new.pt | .14 | 1280 | 58.55% | 1.430 |

For best-new.pt at 960px, keeping 0.14 does increase overall recall, but increases the false-positive workload by about 84%. The lower 960px recall in the first table is therefore specifically a result at comparable FP workload.

## GPU pipeline timing

Ultralytics' preprocessing, inference and postprocessing profiles were recorded at the common confidence floor of 0.001. The first complete batch and final partial batch were excluded, leaving 368 images in 46 full batches per configuration. These are batch-average per-image times, not end-to-end single-camera-frame latency or a measurement on drone hardware.

| Checkpoint | Size | Mean inference (ms/image) | Mean pipeline (ms/image) | P95 batch-average pipeline (ms/image) |
|---|---:|---:|---:|---:|
| best1.pt | 640 | 8.17 | 10.57 | 11.73 |
| best1.pt | 960 | 22.64 | 30.63 | 33.59 |
| best1.pt | 1280 | 39.50 | 52.41 | 56.57 |
| best-new.pt | 640 | 7.90 | 10.15 | 10.48 |
| best-new.pt | 960 | 20.77 | 29.47 | 33.16 |
| best-new.pt | 1280 | 38.03 | 50.97 | 54.80 |

1280px costs about five times as much measured pipeline time per image as 640px in this setting. Preprocessing time also increased markedly. Timing should not be extrapolated to edge hardware, batch 1, or an end-to-end avoidance controller.

## Implications

- Retain 640px as the strongest measured general-purpose choice. The prior best1.pt confidence candidates of 0.26 and 0.34 remain sensible offline experiment points, not flight-safety settings.
- A multi-scale or region-of-interest strategy is worth testing on validation data; it could recover small objects without replacing the more effective 640px view. Any fusion experiment needs to control duplicate detections, the false-positive budget and computing cost.
- Since the images were resized to 640px during dataset export, enlarging them adds no new visual detail. The experiment measures sensitivity to inference scale, not true high-resolution sensor performance. The observed patterns could arise from scale mismatch and confidence calibration; causation has not been established.
- The 189-image held-out test split and inference defaults remain unchanged.

## Reproduce

From the repository root, using the original v4 YOLO export:

```bash
python resolution_analysis.py --dataset data/v4 --weights best1.pt best-new.pt --device 0 --batch 8 --sizes 640 960 1280 --output runs/resolution-report.json
```

The [sweep CSV](resolution-v4.csv) includes all 600 threshold rows with size-specific TP/FN counts and recall. The [full JSON report](resolution-v4.json.gz) also records selected operating points, background false positives, device/software settings, checkpoint/metadata hashes and GPU timing. All 16 unit tests passed (including two for the size-stratified counts and timing exclusions).
