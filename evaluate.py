import argparse
import hashlib
import json
from pathlib import Path

from inference import ROOT, load_model


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scores(metrics):
    return {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }


def class_names(names):
    if isinstance(names, list):
        return dict(enumerate(names))
    return {int(key): name for key, name in names.items()}


def main():
    parser = argparse.ArgumentParser(description="Compare saved YOLO checkpoints")
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML")
    parser.add_argument("--weights", type=Path, nargs="+",
                        default=[ROOT / "best1.pt", ROOT / "best-new.pt"])
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--device", default=None, help="e.g. cpu or 0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("runs/eval"))
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"Dataset YAML not found: {args.data}")
    if args.imgsz <= 0 or args.batch <= 0:
        parser.error("Image size and batch size must be positive")
    if len({p.stem for p in args.weights}) != len(args.weights):
        parser.error("Checkpoint filenames must have different stems")
    for path in args.weights:
        if not path.is_file():
            parser.error(f"Checkpoint not found: {path}")
    if args.output.exists():
        parser.error("Output already exists; choose a fresh --output directory")

    import ultralytics
    import torch
    import yaml

    with args.data.open() as f:
        expected_names = class_names(yaml.safe_load(f)["names"])

    args.output.mkdir(parents=True)
    report = {
        "data": str(args.data.resolve()),
        "data_yaml_sha256": sha256(args.data),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "conf": 0.001,
        "iou": 0.7,
        "classes": expected_names,
        "requested_device": args.device,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "models": [],
    }

    for weights in args.weights:
        model = load_model(weights)
        if class_names(model.names) != expected_names:
            raise ValueError(f"{weights.name}: class IDs/names do not match dataset YAML")
        options = dict(data=str(args.data.resolve()), split=args.split,
                       imgsz=args.imgsz, batch=args.batch, conf=0.001, iou=0.7,
                       plots=True,
                       project=str(args.output.resolve()), name=weights.stem)
        if args.device is not None:
            options["device"] = args.device
        metrics = model.val(**options)
        report["models"].append({
            "checkpoint": weights.name,
            "sha256": sha256(weights),
            **scores(metrics),
        })
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"Results saved in {args.output}")


if __name__ == "__main__":
    main()
