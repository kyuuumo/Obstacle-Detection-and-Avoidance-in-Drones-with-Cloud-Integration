"""Export checkpoint history and run a diagnostic on known empty images."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from vision import detect, load_model


def table(folder, name, rows):
    with (folder / name).open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def blanks():
    for w, h in [(640, 640), (640, 480), (1280, 720)]:
        for tone in [0, 127, 255]:
            yield w, h, tone, np.full((h, w, 3), tone, np.uint8)


def audit(paths, output):
    output.mkdir(parents=True, exist_ok=False)
    checkpoints, history, controls = [], [], []
    for path in paths:
        model = load_model(path)
        ckpt = model.ckpt
        args = ckpt["train_args"]
        metrics = ckpt["train_metrics"]
        columns = ckpt["train_results"]
        checkpoints.append(dict(
            weights=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            saved=ckpt["date"], ultralytics=ckpt["version"], base=args["model"],
            epochs=args["epochs"], logged=len(columns["epoch"]), batch=args["batch"],
            imgsz=args["imgsz"], seed=args["seed"], classes=" ".join(model.names.values()),
            precision=metrics["metrics/precision(B)"], recall=metrics["metrics/recall(B)"],
            map50=metrics["metrics/mAP50(B)"], map50_95=metrics["metrics/mAP50-95(B)"]))
        for row in zip(*columns.values(), strict=True):
            history.append({"weights": path.name, **dict(zip(columns, row, strict=True))})
        for w, h, tone, image in blanks():
            boxes = detect(model, image, .25)
            top = max(boxes, key=lambda b: b.confidence, default=None)
            controls.append(dict(weights=path.name, width=w, height=h, intensity=tone,
                                 boxes_at_025=len(boxes),
                                 boxes_above_070=sum(d.confidence > .7 for d in boxes),
                                 top_label=top.name if top else "",
                                 top_confidence=round(top.confidence, 6) if top else ""))
    table(output, "checkpoints.csv", checkpoints)
    table(output, "epochs.csv", history)
    table(output, "blank_controls.csv", controls)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", nargs="+", type=Path, default=[Path("best1.pt"), Path("best-new.pt")])
    p.add_argument("--output", type=Path, default=Path("outputs/audit"))
    a = p.parse_args()
    audit(a.weights, a.output)
