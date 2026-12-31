# Frozen held-out evaluation protocol

31 December 2026 — protocol and evaluator committed before the new test-split performance is accessed. The validation-only work through commit `262d3936285a70631dd6e6f653d165076e81f384` fixed these candidates. This is a prospective protocol for the current follow-up study, not a claim that the original 2024 project was a preregistered experiment.

## Fixed candidates

| Checkpoint | Original 640px | Validation-selected 640px | Validation-selected fusion |
|---|---:|---:|---|
| best1.pt | 0.70 | 0.26 | 640 + 1280, predicted high-res area < 1024 px², cutoff .29 |
| best-new.pt | 0.70 | 0.14 | 640 + 1280, predicted high-res area < 9216 px², cutoff .37 |

The single-scale and fusion candidates were selected for highest validation recall under the exploratory 0.5 FP/image cap. The 0.70 controls represent the original inference cutoff. Thresholds, scales and the predicted-area gates are fixed. The 0.5 FP/image cap does **not** constrain the held-out results; report the actual test workload, even if it exceeds 0.5. No test threshold sweep, recalibration, further tuning or candidate substitution.

## Data and method

Roboflow v4 test split (expected 189 images), original 640 × 640 export, same five classes. Verify the archive and checkpoint SHA-256 digests and compare all test images and labels byte-for-byte with the archive before inference. No test performance was used to select these configurations in the current study. The earlier filename-prefix audit found no overlap across train/validation/test, but cannot rule out near-duplicates or establish the entire historical use of the data.

Use FP32 inference on a free Tesla T4, batch 8, Ultralytics 8.3.52 and torch 2.14.1+cu130 as in the final validation experiment. For each checkpoint collect the two scales at confidence floor .001, NMS IoU .70 and max_det 300. Apply the same class-aware cross-scale NMS (IoU ≥ .50, raw confidence ranking, 640px wins exact ties, max_det 300) as the validation experiment. The same one-to-one, confidence-ordered class-aware matcher at IoU ≥ .50 defines TP, FP and FN. Size strata use original GT area: <32², 32²–<96², and ≥96² pixels.

## Outcomes and interpretation

Primary comparisons: within each checkpoint, gated fusion versus the tuned 640px candidate. Primary outcome overall object recall, interpreted alongside observed FP/image. Secondary comparisons: tuned 640px versus the original cutoff for that checkpoint. Report all candidates, TP/FP/FN, precision, F1, background false positives, class/size counts and recall, estimated pipeline component times, and paired gains/losses. No performance target determines whether a result is published.

For recall and paired recall differences, compute descriptive 95% percentile bootstrap intervals using 5,000 resamples of entire test images, seed 42. A size/category with zero GT objects has undefined recall, not zero recall. Intervals are not multiple-comparison adjusted; avoid claiming statistical superiority based on this small, potentially correlated dataset. Latency is batch-average component timing, not single-camera-end-to-end latency. The experimental FP threshold is not a flight safety standard.

Once this protocol is committed, run the evaluator once on the test split and report the findings regardless of outcome. Inference defaults stay unchanged. Any subsequent model/threshold development requires another independent evaluation set.

Machine-readable settings: [test-protocol-v4.json](test-protocol-v4.json).
