# Confidence threshold and missed detections

31 December 2026 — follow-up to the [checkpoint validation](validation-v4-640.md). The inference scripts use a confidence cutoff of 0.70. The goal was to check what that actually means for recall, since the precision and recall in the Ultralytics validation summary are taken near the peak F1 point rather than at that cutoff.

## Setup

Same Roboflow v4 export and original YOLO11s weights as the earlier benchmark. Validation only (377 images, 620 labelled objects, including 19 images with no labelled objects). No retraining or test split evaluation. Colab Tesla T4, Ultralytics 8.3.52, PyTorch 2.14.1+cu130, 640px input, batch 8, NMS IoU 0.70, maximum 300 detections per image. Predictions were collected once at confidence 0.001, then filtered for 100 thresholds (0.001 and 0.01–0.99).

A prediction counts as a true positive when it matches an as-yet-unmatched GT box of the same class at IoU ≥ 0.50. Matching is greedy in descending confidence order. Unmatched predictions (including duplicates and wrong classes) are false positives; unmatched GT boxes are false negatives. These are micro-averaged object counts at fixed thresholds, not mAP. Precision is recorded as zero when no detections remain. The archive and checkpoint SHA-256 digests and complete settings are in the compressed JSON.

## Results

| Checkpoint | Cutoff | TP | FP | FN | Precision | Recall | F1 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| best1.pt | 0.70 | 267 | 33 | 353 | 89.00% | 43.06% | .580 | .088 |
| best1.pt | 0.34 (best F1) | 417 | 141 | 203 | 74.73% | 67.26% | .708 | .374 |
| best1.pt | 0.26 | 429 | 185 | 191 | 69.87% | 69.19% | .695 | .491 |
| best-new.pt | 0.70 | 337 | 57 | 283 | 85.53% | 54.35% | .665 | .151 |
| best-new.pt | 0.49 (best F1) | 378 | 88 | 242 | 81.12% | 60.97% | .696 | .233 |
| best-new.pt | 0.14 | 418 | 186 | 202 | 69.21% | 67.42% | .683 | .493 |

![Confidence sweep and recall versus false positives](threshold-tradeoff.png)

At roughly the same false-positive workload (at most 0.5 FP/image), best1.pt at 0.26 detects 162 more objects than it does at the current cutoff. best-new.pt at 0.14 detects 81 additional objects. This workload cap is exploratory, not a flight safety requirement. The table below shows how different caps affect the choice:

| FP/image cap | best1.pt cutoff | Recall | best-new.pt cutoff | Recall |
|---|---:|---:|---:|---:|
| 0.25 | 0.47 | 60.16% | 0.49 | 60.97% |
| 0.50 | 0.26 | 69.19% | 0.14 | 67.42% |
| 1.00 | 0.11 | 77.10% | 0.03 | 73.55% |

## False negatives

| Class (GT count) | best1.pt FN at 0.70 | FN at 0.26 | best-new.pt FN at 0.70 | FN at 0.14 |
|---|---:|---:|---:|---:|
| airplane (164) | 83 | 52 | 69 | 50 |
| balloon (97) | 52 | 24 | 47 | 37 |
| bird (133) | 84 | 47 | 60 | 42 |
| helicopter (96) | 43 | 20 | 31 | 21 |
| kite (130) | 91 | 48 | 76 | 52 |
| Total (620) | 353 | 191 | 283 | 202 |

Kites are the lowest-recall class at the original 0.70 cutoff on both checkpoints. To see which misses are potentially recoverable, each missed GT box was compared with the post-NMS predictions retained at the 0.001 floor:

| Diagnostic (mutually exclusive) | best1.pt at 0.70 | best-new.pt at 0.70 |
|---|---:|---:|
| Valid match below threshold | 295 | 158 |
| Correct class candidate taken by another GT | 1 | 0 |
| Wrong class candidate (IoU ≥ 0.50) | 22 | 32 |
| Correct class, insufficient overlap (0.10 ≤ IoU < 0.50) | 22 | 53 |
| No matching candidate at floor | 13 | 40 |
| Total | 353 | 283 |

The categories are ordered as shown and describe the observed candidates, not proven causes of failure. They cannot distinguish suppression by NMS, detections below the collection floor or other model errors. At 0.001, best1.pt still misses 58 objects and best-new.pt misses 125; false positives are 8,183 and 1,628, respectively. Lowering the threshold alone is not a solution.

The false-positive workload also includes images without labelled objects: at the 0.5 FP/image operating points, false alarms occur in 17/19 empty images for best1.pt and 18/19 for best-new.pt (32 and 37 boxes respectively). A real controller would need temporal filtering and a separate evaluation of avoidance decisions.

## Next step

For another offline/simulation experiment, compare best1.pt at 0.34 and 0.26 against best-new.pt at 0.49. The first checkpoint looks more promising for recall at moderately higher FP budgets; the newer checkpoint is better at the current cutoff. The validation set has now been used to choose these candidates. Keep the 189-image test split untouched until the threshold and evaluation protocol are fixed. These results do not establish safe real-world flight performance; the inference defaults remain unchanged.

## Reproduce

From the repository root, with the original v4 YOLO export extracted locally:

```bash
python threshold_analysis.py --dataset data/v4 --weights best1.pt best-new.pt --device 0 --output runs/threshold-report.json
```

Use `--device cpu` without a GPU. The dataset directory should contain the original `data.yaml`, `valid/images` and `valid/labels`; if the original archive is present as `dataset.zip`, its SHA-256 is recorded. The [sweep CSV](threshold-v4-640.csv) contains all 200 model/threshold rows. The [full JSON (gzip)](threshold-v4-640.json.gz) also contains per-class counts and individual missed-box diagnostics at the selected thresholds. Bounding boxes are original-image pixel xyxy coordinates. The 11 local unit tests passed (including six for threshold selection and matching).
