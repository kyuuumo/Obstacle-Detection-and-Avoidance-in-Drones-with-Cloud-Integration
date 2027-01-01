# Held-out test results (recovered summary)

The frozen [test protocol](test-protocol-v4.md) was committed at `d7e83a21dfb40410a7c8a67ce845ed88e3d0f5f5` on 31 December 2026 before running the test evaluator. The test run completed that evening using the committed evaluator and protocol, and the saved private Colab notebook records `HELDOUT_RUN_COMPLETE`. This summary was recovered from its saved execution output on 1 January 2027; no test inference was rerun.

The evaluator verified 378 test image/label files against the original archive (189 images, 289 annotated objects), and checked the archive, weights, evaluation dependency digests, model classes, T4 hardware and pinned software environment. Matching, scales and confidence cutoffs were unchanged from the frozen protocol. All six configurations are reported; no thresholds or candidates were selected using the test results.

| Checkpoint | Configuration | Cutoff | TP | FP | FN | Precision | Recall | F1 | FP/image | Small TP/GT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| best1.pt | original | 0.70 | 114 | 7 | 175 | 94.21% | 39.45% | 0.556 | 0.037 | 0/6 |
| best1.pt | tuned_640 | 0.26 | 202 | 79 | 87 | 71.89% | 69.90% | 0.709 | 0.418 | 2/6 |
| best1.pt | gated_fusion | 0.29 | 199 | 74 | 90 | 72.89% | 68.86% | 0.708 | 0.392 | 3/6 |
| best-new.pt | original | 0.70 | 156 | 18 | 133 | 89.66% | 53.98% | 0.674 | 0.095 | 2/6 |
| best-new.pt | tuned_640 | 0.14 | 204 | 85 | 85 | 70.59% | 70.59% | 0.706 | 0.450 | 3/6 |
| best-new.pt | gated_fusion | 0.37 | 201 | 90 | 88 | 69.07% | 69.55% | 0.693 | 0.476 | 3/6 |

## Findings

- **Confidence selection transfers to the test set.** Relative to cutoff .70, the validation-selected 640px best1.pt candidate detects 88 more objects net (recall +30.45 percentage points; FP/image .037 to .418). The corresponding best-new.pt candidate detects 48 more net (+16.61 percentage points; FP/image .095 to .450). These are net count differences, not counts of newly detected distinct objects.
- **Fusion does not replicate the exploratory overall-recall gain.** Against each checkpoint's tuned 640px candidate, fusion records three fewer true positives (−1.04 percentage points in each case). best1 fusion has five fewer FP boxes; best-new fusion has five more. The 0.5 FP/image cap was used for validation selection only. All observed test workloads happen to fall below it.
- **Small-object evidence remains limited.** There are only six small annotated objects. best1 fusion detects three rather than two for tuned 640px; best-new fusion detects three, the same count as tuned 640px. With so few objects, these results do not establish a general small-object benefit.

The 640px configurations remain the appropriate reference for reporting these fixed experiments. The test data are now consumed for this follow-up study; additional model/threshold development requires a new independent evaluation set. These are object-level offline measurements, not flight-safety results or evidence of deployed avoidance performance.

## Evidence and recovery status

[Aggregate results CSV](heldout-v4-summary.csv) contains the six rows transcribed from the saved Colab execution output, with metrics recomputed from integer TP/FP/FN counts to avoid display rounding. The notebook's displayed metrics agree with these computations.

The frozen evaluator SHA-256 (`66b5860d891dd25f34fa3588084fe64871e1e81322f9ecc4f3906336a1477c50`) and protocol SHA-256 (`618ab9199037c8bc42f9870af51b0c616989642249170ed39a84c406a1eb86c9`) match the exact downloaded files asserted by the notebook. The notebook wrote the full report to `/content/drone-benchmark/heldout-report.json`, but only the aggregate table was persisted in the saved notebook output. The full machine-readable report (per-image, class/size counts, paired gains/losses and bootstrap intervals, background false positives and component timing) has not yet been recovered from the previous runtime. No missing outcomes have been estimated or fabricated. The aggregate results and small-object counts are therefore available now, but this summary is not the complete protocol report.

