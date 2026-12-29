"""Re-evaluate trusted checkpoints on a local YOLO directory export."""
import argparse
import hashlib
from pathlib import Path

from audit import table
from vision import IMAGE_TYPES, load_model

CLASSES = ["airplane", "balloon", "bird", "helicopter", "kite"]


def check_data(root, split):
    """Reject obvious leakage and missing labels before model evaluation."""
    seen, manifest = {}, []
    for group in dict.fromkeys(["train", "valid", split]):
        images = root / group / "images"
        files = sorted(p for p in images.rglob("*") if p.suffix.lower() in IMAGE_TYPES)
        if not files:
            raise ValueError(f"No images in {images}")
        for image in files:
            label = root / group / "labels" / image.relative_to(images).with_suffix(".txt")
            if not label.is_file():
                raise ValueError(f"Missing label {label}. Confirm negatives with empty files.")
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                cls, *box = line.split()
                if (int(cls) not in range(len(CLASSES)) or len(box) != 4 or
                        not all(0 <= float(v) <= 1 for v in box) or
                        min(map(float, box[-2:])) <= 0):
                    raise ValueError(f"Invalid label {label}")
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if seen.setdefault(digest, group) != group:
                raise ValueError(f"Exact image overlap between {seen[digest]} and {group}: {image}")
            manifest.append(dict(image=image.relative_to(root).as_posix(), sha256=digest,
                                 label_sha256=hashlib.sha256(label.read_bytes()).hexdigest()))
    return manifest


def run(root, split, weights, output):
    import yaml
    data = yaml.safe_load((root / "data.yaml").read_text())
    names = data["names"]
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    if names != CLASSES:
        raise ValueError(f"Expected ordered class names {CLASSES}. Check the label mapping.")
    manifest = check_data(root, split)
    output.mkdir(parents=True, exist_ok=False)
    table(output, "manifest.csv", manifest)
    spec = output / "evaluation.yaml"
    paths = dict(train="train/images", val="valid/images")
    if split == "test":
        paths["test"] = "test/images"
    spec.write_text(yaml.safe_dump(dict(path=str(root.resolve()), names=names, **paths)))
    rows = []
    for i, weight in enumerate(weights):
        model = load_model(weight)
        if list(model.names.values()) != names:
            raise ValueError(f"Checkpoint classes differ for {weight}")
        metrics = model.val(data=str(spec.resolve()), split="val" if split == "valid" else "test",
                            imgsz=640, batch=4, device="cpu", workers=0, plots=False,
                            project=str(output.resolve()), name=f"model_{i}", conf=.001,
                            iou=.7, verbose=False)
        rows.append(dict(weights=weight.name, split=split, precision=metrics.box.mp,
                         recall=metrics.box.mr, map50=metrics.box.map50, map50_95=metrics.box.map))
    table(output, "metrics.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--split", choices=["valid", "test"], default="valid")
    p.add_argument("--weights", nargs="+", type=Path, default=[Path("best1.pt"), Path("best-new.pt")])
    p.add_argument("--output", type=Path, default=Path("outputs/eval"))
    a = p.parse_args()
    run(a.root, a.split, a.weights, a.output)
