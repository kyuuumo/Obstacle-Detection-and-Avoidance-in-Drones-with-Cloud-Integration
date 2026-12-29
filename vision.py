"""One inference path for BGR images, video, cameras, and screen capture."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


DEFAULT_WEIGHTS = Path(__file__).resolve().with_name("best-new.pt")


@dataclass(frozen=True)
class Detection:
    name: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    @property
    def centre(self):
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2, (y1 + y2) / 2


def load_model(weights):
    if not Path(weights).is_file():
        raise FileNotFoundError(f"Missing checkpoint: {weights}. Specify --weights.")
    from ultralytics import YOLO
    return YOLO(str(weights), task="detect")


def detect(model, frame, conf):
    # Let the predictor letterbox and map detections back to original pixels.
    result = model.predict(frame, conf=conf, imgsz=640, verbose=False)[0]
    boxes = result.boxes
    if boxes is None:
        return []
    return [
        Detection(result.names[int(cls)], float(score), tuple(coords))
        for coords, cls, score in zip(
            boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), strict=True
        )
    ]


def draw(frame, detections):
    view = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = map(round, det.xyxy)
        cv2.rectangle(view, (x1, y1), (x2, y2), (50, 210, 80), 2)
        cv2.putText(view, f"{det.name} {det.confidence:.2f}", (x1, max(y1 - 5, 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (50, 210, 80), 2)
    return view


def frames(source, monitor=1):
    if source == "screen":
        import mss
        with mss.mss() as capture:
            if not 1 <= monitor < len(capture.monitors):
                raise ValueError(f"No monitor {monitor}")
            while True:
                pixels = np.asarray(capture.grab(capture.monitors[monitor]))
                yield cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
    elif Path(source).is_dir() or Path(source).suffix.lower() in IMAGE_TYPES:
        path = Path(source)
        paths = sorted(path.iterdir()) if path.is_dir() else [path]
        for item in paths:
            if item.suffix.lower() in IMAGE_TYPES:
                frame = cv2.imread(str(item))
                if frame is None:
                    raise OSError(f"Cannot read {item}")
                yield frame
    else:
        cap = cv2.VideoCapture(int(source) if source.isdecimal() else source)
        try:
            if not cap.isOpened():
                raise OSError(f"Cannot open input {source}")
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
        finally:
            cap.release()


IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp"}


def infer(stream, model, output, conf=.7, fps=20, limit=None, preview=False,
          side_by_side=False, record=False, save_images=False, overlay=None):
    """Write one CSV row per box, or a blank box row for a missed frame."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    writer = None
    count = 0
    try:
        # Refuse to overwrite a previous experiment's predictions.
        with (output / "predictions.csv").open("x", newline="") as file:
            log = csv.writer(file)
            log.writerow(["frame", "width", "height", "label", "confidence",
                          "x1", "y1", "x2", "y2"])
            for index, frame in enumerate(stream):
                h, w = frame.shape[:2]
                boxes = detect(model, frame, conf)
                for box in boxes:
                    log.writerow([index, w, h, box.name, box.confidence, *box.xyxy])
                if not boxes:
                    log.writerow([index, w, h] + [""] * 6)
                view = draw(frame, boxes)
                if overlay:
                    overlay(view, boxes)
                if side_by_side:
                    view = np.hstack((frame, view))
                if record:
                    size = view.shape[1], view.shape[0]
                    if writer is None:
                        video_size = size
                        writer = cv2.VideoWriter(str(output / "preview.avi"),
                                                 cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
                        if not writer.isOpened():
                            raise OSError("Could not initialise video writer")
                    if size != video_size:
                        raise ValueError("Video dimensions changed. Use --save-images.")
                    writer.write(view)
                if save_images:
                    if not cv2.imwrite(str(output / f"{index:06d}.jpg"), view):
                        raise OSError("Unable to write image")
                count += 1
                if preview:
                    cv2.imshow("Detections", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if limit is not None and count >= limit:
                    break
        if not count:
            raise ValueError("No readable frames")
        return count
    finally:
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()


def main(source="0", *, side_by_side=False, overlay=None, images=False):
    from contextlib import closing
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default=source, help="Camera index, screen, file or image directory")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--output", type=Path, default=Path("outputs/run"))
    p.add_argument("--conf", type=float, default=.7)
    p.add_argument("--fps", type=float, default=20, help="Output playback rate")
    p.add_argument("--limit", type=int)
    p.add_argument("--monitor", type=int, default=1)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--save-images", action="store_true", default=images)
    p.add_argument("--side-by-side", action="store_true", default=side_by_side)
    a = p.parse_args()
    if not 0 <= a.conf <= 1 or a.fps <= 0 or (a.limit is not None and a.limit < 1):
        p.error("Use confidence in [0,1], positive fps and a positive frame limit")
    if (a.source.isdecimal() or a.source == "screen") and not a.limit and not a.preview:
        p.error("Supply --limit or --preview (q to stop) for a live source")
    model = load_model(a.weights)
    with closing(frames(a.source, a.monitor)) as stream:
        n = infer(stream, model, a.output, a.conf, a.fps, a.limit, a.preview,
                  a.side_by_side, a.record, a.save_images, overlay)
    print(f"Processed {n} frames in {a.output}")


if __name__ == "__main__":
    main()
