# Obstacle detection in drones

This started as my MSc project on using YOLO for detecting aerial obstacles in real time. The repo contains two trained checkpoints, the original project report and a few experiments with desktop capture, webcam footage and a simulated drone.

[Project report](Realtime%20Object%20Detection%20in%20Drones%20using%20YOLO.pdf)

## Dataset

I annotated the images in [Roboflow](https://app.roboflow.com/kyumos-workspace/object-detection-drones). The five classes are airplane, balloon, bird, helicopter and kite.

Dataset version 4 (6 December 2024) contains 4,493 images after preprocessing and training augmentation: 3,927 train, 377 validation and 189 test. The original project contains 1,875 images. The exported images were resized to 640 x 640. Both YOLO11s checkpoints reference version 4 in their embedded training metadata. The recovered YOLOv8m notebook used version 5 instead; see [training notes](research/training-notes.md) for the original settings and historical results.

## Running detection

Install the dependencies in a Python environment:

```bash
pip install -r requirements.txt
python newdetect.py path/to/images
python webcam.py
```

By default both scripts use `best-new.pt` and confidence 0.7. Use `--weights best1.pt` to try the other checkpoint. Image detections are saved to `runs/images`.

For screen capture:

```bash
python detect1.py
python detect2.py --video runs/comparison.avi
```

The second script shows the original and annotated frames side by side. Recording FPS is a playback setting, not a measured inference rate. Press q to close the display.

## Comparing the checkpoints

Export the Roboflow dataset in YOLO format and pass the path to its `data.yaml`. Make sure the image paths in the YAML resolve on your machine.

```bash
python evaluate.py --data data/data.yaml --split val --device cpu --output runs/val-v4
```

This evaluates both checkpoints with the same image size, split and batch size, saving plots and a JSON summary of precision, recall, mAP, per-class scores and inference latency. The validation split was used for model selection. Both checkpoints have now been re-evaluated on version 4. See the [validation results and plots](research/validation-v4-640.md). The [confidence threshold and false-negative analysis](research/threshold-v4-640.md) compares both checkpoints at fixed cutoffs and records the recall/false-positive trade-off. The [object-size analysis](research/object-size-v4-640.md) breaks down those misses by annotated bounding-box area. The [resolution experiment](research/resolution-v4.md) compares 640, 960 and 1280px inference at matched false-positive workloads. The [multi-scale fusion experiment](research/fusion-v4.md) tests whether adding selected high-resolution predictions recovers small objects.

The [frozen held-out protocol](research/test-protocol-v4.md) was run once on the 189-image test split. The [recovered test summary](research/heldout-v4-summary.md) reports all six fixed configurations: threshold tuning improved recall for both checkpoints, while gated fusion did not improve overall recall on test. The complete raw report has not yet been recovered from the Colab runtime; no test thresholds or deployed defaults were changed.

The original `game.py` and `screen.py` are earlier Pygame experiments and are kept for reference. They have not been validated with the current inference code. The avoidance logic is a 2D screen-space heuristic, not a tested flight controller; detection accuracy alone does not demonstrate collision avoidance or cloud deployment.

## Tests

```bash
python -m unittest -v
```

These check the frame-handling and metrics helpers without requiring a GPU or a camera. Detector inference was evaluated with the saved checkpoints; end-to-end flight avoidance has not been validated.
