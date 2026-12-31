# Multi-scale fusion: retaining the 640px view

31 December 2026 — the [resolution experiment](resolution-v4.md) showed that upsampling to 1280px improved small-object recall but sacrificed a large number of medium/large detections. This experiment evaluates whether adding selected high-resolution predictions to a 640px pass can recover small objects without those aggregate losses.

## Setup

Same original v4 validation split (377 images, 620 labels), same YOLO11s checkpoints and verified SHA-256 digests. Both scales used the same 640 × 640 source images. A free Colab Tesla T4 ran FP32, batch size 8, Ultralytics 8.3.52 / PyTorch 2.14.1+cu130. Predictions were collected once at each resolution per checkpoint (confidence floor 0.001, NMS IoU 0.70, max_det 300). The complete single-scale sweeps at 640 and 1280 were identical to the earlier run (400 of 400 TP/FP/FN rows).

Three fusion variants were specified before evaluation:

- Pooled: combine all 640px and 1280px predictions.
- Small/medium gate: combine all 640px predictions with 1280px candidates whose predicted original-coordinate area is below 96² px.
- Small-only gate: combine all 640px predictions with 1280px candidates whose predicted original-coordinate area is below 32² px.

The area tests use predicted boxes only; they do not depend on GT labels. All variants apply greedy cross-scale same-class NMS at IoU ≥ 0.50, ordered by raw confidence (640px wins exact ties), then retain at most 300 detections per image. The individual passes already use NMS IoU 0.70; fusion suppression does not re-suppress candidates from the same scale. Confidence scores were not calibrated across scales. We evaluated 100 thresholds per configuration, using the same class-aware, one-to-one matcher at IoU ≥ 0.50. No retraining or test split evaluation took place.

## Matched false-positive workload

Thresholds are chosen independently for highest aggregate recall at no more than 0.5 false-positive boxes/image, with the same tie-break rule as earlier experiments.

| Checkpoint | Configuration | Cutoff | TP | FP | FN | Precision | Recall | F1 | FP/image |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| best1.pt | 640px | .26 | 429 | 185 | 191 | 69.87% | 69.19% | .695 | .491 |
| best1.pt | 1280px | .40 | 257 | 180 | 363 | 58.81% | 41.45% | .486 | .477 |
| best1.pt | Pooled | .45 | 413 | 185 | 207 | 69.06% | 66.61% | .678 | .491 |
| best1.pt | Small/medium | .34 | 436 | 186 | 184 | 70.10% | 70.32% | .702 | .493 |
| best1.pt | Small-only | .29 | 438 | 179 | 182 | 70.99% | 70.65% | .708 | .475 |
| best-new.pt | 640px | .14 | 418 | 186 | 202 | 69.21% | 67.42% | .683 | .493 |
| best-new.pt | 1280px | .49 | 283 | 182 | 337 | 60.86% | 45.65% | .522 | .483 |
| best-new.pt | Pooled | .55 | 431 | 181 | 189 | 70.42% | 69.52% | .700 | .480 |
| best-new.pt | Small/medium | .37 | 435 | 185 | 185 | 70.16% | 70.16% | .702 | .491 |
| best-new.pt | Small-only | .26 | 417 | 186 | 203 | 69.15% | 67.26% | .682 | .493 |

![Fusion recall and paired recall differences](fusion-tradeoff.png)

Small-only fusion of best1.pt has the highest observed overall recall under this budget, as well as the strongest measured small-object recall. Its peak F1 across the sweep is .714 at .33, versus .708 at .34 for the 640px pass. For best-new.pt, the small/medium gate has the strongest overall recall under the cap, while the small-only gate produces more small-object detections but loses one net detection overall.

## Object-size effects

Detected objects at the budget-selected cutoffs:

| Checkpoint | Configuration | Small (n=35) | Medium (n=171) | Large (n=414) |
|---|---|---:|---:|---:|
| best1.pt | 640px | 12 | 106 | 311 |
| best1.pt | 1280px | 17 | 89 | 151 |
| best1.pt | Pooled | 16 | 105 | 292 |
| best1.pt | Small/medium | 18 | 114 | 304 |
| best1.pt | Small-only | 22 | 108 | 308 |
| best-new.pt | 640px | 7 | 100 | 311 |
| best-new.pt | 1280px | 17 | 97 | 169 |
| best-new.pt | Pooled | 16 | 112 | 303 |
| best-new.pt | Small/medium | 19 | 120 | 296 |
| best-new.pt | Small-only | 20 | 94 | 303 |

The best1.pt small-only gate retains 308/414 large objects, compared with just 151 at 1280px alone. The 22/35 small objects correspond to 62.86% recall, compared with 34.29% at 640px. Nevertheless, the small subset contains only 35 boxes across 10 images, nearly all balloons or kites. This limits generalizability.

## Paired gains and losses

Rather than treating the two recall percentages as independent, compare each labelled object at its model's budget-selected 640px cutoff and at the fusion cutoff. The image-cluster bootstrap uses 5,000 resamples (seed 42); intervals are descriptive because the thresholds and candidate variants were evaluated on the same validation split.

| Checkpoint | Fusion | GT gained | GT lost | Net change | Recall change (pp) | 95% interval (pp) |
|---|---|---:|---:|---:|---:|---:|
| best1.pt | Pooled | 22 | 38 | −16 | −2.58 | [−5.63, 0.28] |
| best1.pt | Small/medium | 19 | 12 | +7 | +1.13 | [−1.43, 3.84] |
| best1.pt | Small-only | 13 | 4 | +9 | +1.45 | [−0.57, 3.88] |
| best-new.pt | Pooled | 42 | 29 | +13 | +2.10 | [−2.08, 7.20] |
| best-new.pt | Small/medium | 35 | 18 | +17 | +2.74 | [−1.27, 7.91] |
| best-new.pt | Small-only | 13 | 14 | −1 | −0.16 | [−3.08, 3.84] |

All intervals include zero. The best1.pt small-only gate added 10 small and 3 medium true positives while losing one medium and three large true positives; all 12 previously detected small objects were retained. The best-new.pt small/medium gate added 12 small and 23 medium true positives while losing three medium and 15 large ones. These are exploratory results, not statistically conclusive improvements in total recall.

## Computation

Both views must be run for all fusion variants, even if the area gate rejects most high-resolution proposals. The timing below adds the measured mean batch-average preprocessing/inference/postprocessing time for each pass and the separately measured CPU fusion time, excluding the first complete batch and partial tail. The detector passes were run sequentially over the validation set, so this is a component-sum estimate rather than measured end-to-end single-frame latency.

| Checkpoint | 640px | 1280px | Pooled | Small/medium | Small-only |
|---|---:|---:|---:|---:|---:|
| best1.pt | 10.75 | 53.45 | 66.43 | 66.70 | 65.59 |
| best-new.pt | 10.29 | 51.50 | 62.51 | 62.24 | 62.02 |

Units: ms/image, batch 8, Tesla T4 and runtime CPU. At confidence floor, the best1.pt small-only gate rejected 14,317 out of 16,072 high-resolution proposals and suppressed another 352 cross-scale duplicates, yet still incurred the full higher-resolution forward-pass cost. The estimated component sum of 65.59 ms/image is about 6.1 times the 640px pipeline.

## Next steps

The original 640px best1.pt at 0.26 remains the more computationally efficient baseline. The same checkpoint's small-only fusion at 0.29 is a promising small-object candidate for held-out evaluation, but the improvement in overall recall is uncertain and computationally expensive. The validation data have been used for multiple exploratory comparisons, so freeze the candidate configurations and evaluation protocol before evaluating the 189-image test split. No thresholds, deployed inference settings, or held-out test data were changed.

Both passes use the same already-resized source image; increasing input size provides no additional sensor detail. The tested FP cap is an exploratory evaluation setting and these results do not establish safe real-world flight performance.

## Reproduce

From the repository root with the original v4 YOLO export:

```bash
python fusion_analysis.py --dataset data/v4 --weights best1.pt best-new.pt --device 0 --batch 8 --output runs/fusion-report.json
```

The [sweep CSV](fusion-v4.csv) contains all 1,000 threshold rows. The [full JSON report](fusion-v4.json.gz) also contains the per-configuration paired gains/losses, bootstrap intervals, fusion candidate counts, and timing records. All 20 unit tests passed (including four fusion tests).
