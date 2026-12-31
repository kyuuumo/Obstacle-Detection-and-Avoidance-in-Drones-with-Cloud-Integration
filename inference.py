from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "best-new.pt"


def load_model(weights):
    from ultralytics import YOLO

    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights}")
    return YOLO(str(weights))


def annotate(model, frame, conf=0.7):
    # Pass the original frame so YOLO maps boxes back to the right resolution.
    result = model.predict(frame, imgsz=640, conf=conf, verbose=False)[0]
    return result.plot()
