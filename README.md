# What happens when a drone detector misses several frames?

This repository follows a five-class YOLO11s detection project from my MSc in Data Analytics at Dublin Business School. The original detector recognises aeroplanes, balloons, birds, helicopters and kites. The follow-up asks how the timing of missed observations changes position estimates for a moving obstacle.

[Original dissertation](Realtime%20Object%20Detection%20in%20Drones%20using%20YOLO.pdf) · [Original code](https://github.com/kyuuumo/Obstacle-Detection-and-Avoidance-in-Drones-with-Cloud-Integration/tree/8d265409e45f3e0604ef02d117b77b524fd36ac9) · [Roboflow dataset workspace](https://app.roboflow.com/kyumos-workspace/object-detection-drones/browse?queryText=&pageSize=50&startingIndex=0&browseQuery=true) (access may be required)

![Left panel shows recorded mAP by epoch. Right panel shows increases in simulated position error when misses occur together.](evidence/results.png)

## Two checkpoints, two different trade-offs

| Saved date | File | Logged epochs | Precision | Recall | mAP50 | mAP50–95 |
|---|---|---:|---:|---:|---:|---:|
| 6 Dec 2024 | best1.pt | 50 | 76.22% | 66.37% | 73.43% | 46.93% |
| 21 Dec 2024 | best-new.pt | 100 | 79.50% | 62.76% | 73.32% | 48.82% |

These values come from the [embedded checkpoint metrics](evidence/weights/checkpoints.csv). The [150 epoch records](evidence/weights/epochs.csv) include losses, learning rates and validation metrics. The later run gained 3.28 percentage points of precision and lost 3.61 points of recall. The original split and evaluation settings need checking before attributing this difference to training duration. The dissertation reports rounded figures from its own evaluation. Keep those separate.

The original GitHub upload was on 11 May 2025. The 29 December 2026 follow-up recovers the histories, repairs the inference scripts and adds a synthetic tracking experiment. The dates above are checkpoint metadata, not dates of new experiments.

## Quick start

Python 3.12. The replay uses the standard library and runs without a GPU, checkpoints or a camera. Run commands from the repository root. Choose a fresh output directory for each run.

```bash
python gaps.py --seed 2026 --encounters 250 --output outputs/replay
```

For the vision tools, create a virtual environment and activate it using the command for your platform.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -v
python audit.py --output outputs/audit
python game.py
python game.py --detector yolo
python plot_results.py
```

Only load trusted model files. The audit exports checkpoint metadata and runs a separate blank-image diagnostic. The plot script reads the committed CSVs. The unit tests use test doubles, synthetic images and temporary files. They run without the trained models.

## Same number of misses, different timing

Each target is observed at 20 Hz. Four of 20 updates are withheld after two warm-up observations. Isolated misses occur every fifth frame. A burst removes four consecutive frames. Across five placements of each pattern every frame is withheld once. The true path and measurement noise are identical across each paired comparison.

The pilot uses 250 straight paths and 250 paths with an instantaneous direction change. Speed is uniform from 0.5 to 2.5 m/s, reversal time is uniform over frame indices 4–15 and measurement noise has a standard deviation of 2 cm. One method holds the last observation. The other extrapolates velocity from the two latest observations. Each score is the root mean square error (RMSE) on four withheld positions, averaged across placements and encounters.

| Motion | Estimate | Isolated | Consecutive | Paired increase, 95% interval |
|---|---|---:|---:|---:|
| Straight | Last position | 7.47 cm | 19.88 cm | 12.40 [11.78, 13.03] cm |
| Straight | Velocity | 4.20 cm | 7.40 cm | 3.20 [2.95, 3.45] cm |
| Reversal | Last position | 7.38 cm | 18.29 cm | 10.91 [10.33, 11.49] cm |
| Reversal | Velocity | 5.05 cm | 10.42 cm | 5.37 [4.94, 5.82] cm |

[Reference results](evidence/gaps.csv). The script exports individual trials and the summary. Percentile intervals use 2,000 paired bootstrap resamples of whole encounters within each condition. Bursts increased error in this one-dimensional simulation. The imposed missing observations do not come from YOLO. Real video and closed-loop trials are needed to measure detector failure patterns and collision risk.

## Image, video and desktop inputs

```bash
python newdetect.py --source images --conf 0.25 --output outputs/images
python vision.py --source clip.mp4 --record --output outputs/video
python webcam.py --limit 100 --output outputs/camera
python detect1.py --limit 60 --output outputs/desktop
python detect2.py --limit 60 --record --output outputs/comparison
python screen.py --limit 60 --save-images --output outputs/marker
```

The example paths are local inputs. Pass --weights best1.pt for the earlier run. The default is best-new.pt at confidence 0.70. Every input frame gets a row in predictions.csv, including an empty label if there are no detections. Directories are read in filename order. Preview is optional and q stops playback. Use a separate capture monitor or disable preview to avoid recording the preview itself. Screen capture can include private material. Recording and image export are opt-in except for the still-image entry point. The output FPS parameter sets playback speed.

The diagnostic renders a moving green circle before inference. A simple colour detector identified it in 118/118 frames. YOLO detected nothing in 118 frames at 0.70, consistent with the circle being outside its trained classes. The screen marker moves in pixel coordinates. It does not estimate physical distance or command a vehicle.

In the [blank controls](evidence/weights/blank_controls.csv), the later model produced bird boxes on three black inputs at a threshold of 0.25. No box exceeded 0.70 on any of the nine controls for either model. Use these as regression checks only.

## Re-evaluation on labelled images

Use a trusted local YOLO export with data.yaml, train/images, train/labels, valid/images, valid/labels and corresponding test directories for final testing. See the ordered class names in evaluate.py. This evaluator expects these local folder names and ignores external paths in the YAML. Empty text files identify confirmed negative images.

```bash
python evaluate.py datasets/original --split valid --output outputs/validation
python evaluate.py datasets/original --split test --output outputs/final
```

The evaluator records file hashes, checks label structure and rejects identical image bytes across splits. Verify augmentation lineage and near duplicates separately. Establish the split and operating threshold on validation data before opening the test set. The original labelled split was unavailable for this revision. The evaluation pipeline was exercised with a synthetic fixture only.

## Remaining research work

1. Recover the exact dataset export, original Colab training notebook and source-image grouping. Compare both models on one documented split.
2. Annotate ordered video frames with object identity and visibility. Compare observed gap lengths by object size and class, separating physical occlusion from missed visible objects.
3. Test the tracking baselines against those sequences and a Kalman filter. Measure collision-free completion and timeouts in a controlled simulator before making flight claims.

The historical PDF is unchanged. This revision establishes a detection and tracking baseline. AirSim, physical avoidance and cloud latency remain unverified.
