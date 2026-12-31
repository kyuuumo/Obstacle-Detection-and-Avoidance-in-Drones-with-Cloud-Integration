# Training notes recovered from 2024

Both checkpoints in this repository are YOLO11s models (about 9.43M parameters).
The training settings and validation scores below were read from the checkpoints
themselves, not estimated from the filenames.

| | best1.pt | best-new.pt |
|---|---:|---:|
| Checkpoint date | 2024-12-06 | 2024-12-21 |
| Ultralytics | 8.3.44 | 8.3.52 |
| Dataset version | 4 | 4 |
| Image size | 640 | 640 |
| Requested epochs | 50 | 100 |
| Batch | 16 | 16 |
| Initial LR setting | 0.01 | 0.001 |
| Final LR multiplier | 0.01 | 0.01 |
| Optimizer setting | auto | auto |
| Precision | 0.76219 | 0.79501 |
| Recall | 0.66369 | 0.62762 |
| mAP50 | 0.73431 | 0.73316 |
| mAP50-95 | 0.46931 | 0.48815 |

These are metrics saved during training, not a fresh validation run. The later
checkpoint has higher precision and mAP50-95, but lower recall. Since the task
is obstacle detection, recall and false negatives warrant closer inspection.

## Separate YOLOv8m experiment

The original Colab training notebook, last edited on 21 December 2024, used
YOLOv8m (initialized from the model YAML) and Roboflow dataset version 5.
It ran on an A100 with Ultralytics 8.3.52, torch 2.5.1+cu121, batch 16 and
image size 1024. The requested 100 epochs stopped at 85 after early stopping;
epoch 75 was the best. Training took 1.573 hours.

Its final validation results (377 images, 459 labelled instances) were:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| All | 0.631 | 0.547 | 0.598 | 0.359 |
| Airplane | 0.617 | 0.578 | 0.617 | 0.379 |
| Balloon | 0.723 | 0.627 | 0.680 | 0.448 |
| Bird | 0.632 | 0.417 | 0.504 | 0.279 |
| Helicopter | 0.695 | 0.719 | 0.734 | 0.474 |
| Kite | 0.489 | 0.395 | 0.454 | 0.213 |

The YOLOv8m best checkpoint from the notebook was 52.1 MB and is not one
of the two 19.2 MB checkpoint files here. The original notebook is retained
privately as an archive of the training run.

## Dataset versions

Version 4 is the dataset to use when reproducing the two saved YOLO11s
models. Version 5 has an additional centre crop (25–75% on both axes), which
changes the visual context and labels.

Both versions have 3,927 training images, 377 validation images and 189 test
images, but the downloaded validation labels differ:

| | Version 4 | Version 5 |
|---|---:|---:|
| Images | 377 | 377 |
| Labelled instances | 620 | 459 |
| Background-only images | 19 | 46 |

A comparison between dataset versions is not equivalent to a comparison
on the same validation split. Do not select a model by the separate
YOLOv8m notebook's scores.

The exported version 4 dataset had 1,309 distinct training image filename
prefixes (three augmented copies per original), 377 validation and 189
test prefixes. No prefixes overlapped across splits. This is a filename
check, not proof of no near-duplicate imagery.
