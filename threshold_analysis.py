"""Measure fixed-confidence detection performance on the validation split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


THRESHOLDS = [0.001] + [i / 100 for i in range(1, 100)]
IOU_MATCH = 0.5
CONF_FLOOR = 0.001
NMS_IOU = 0.7
MAX_DET = 300


def box_iou(box, boxes):
    """IoU between one xyxy box and an array of xyxy boxes."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if not len(boxes):
        return np.empty(0)
    box = np.asarray(box, dtype=float)
    lo = np.maximum(boxes[:, :2], box[:2])
    hi = np.minimum(boxes[:, 2:], box[2:])
    intersection = np.prod(np.maximum(hi - lo, 0), axis=1)
    area = np.prod(np.maximum(box[2:] - box[:2], 0))
    other_area = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    return intersection / np.maximum(area + other_area - intersection, 1e-12)


def match_predictions(gt, preds, iou_threshold=IOU_MATCH):
    """Greedy, class-aware, one-to-one matching in descending confidence.

    Each GT row is [class, x1, y1, x2, y2]; each prediction is
    [class, confidence, x1, y1, x2, y2]. Matched GT indices are stable as
    lower-confidence predictions are added.
    """
    gt = np.asarray(gt, dtype=float).reshape(-1, 5)
    preds = np.asarray(preds, dtype=float).reshape(-1, 6)
    order = np.argsort(-preds[:, 1], kind="stable")
    matches = np.full(len(preds), -1, dtype=int)
    claimed = np.zeros(len(gt), dtype=bool)

    for index in order:
        candidates = np.flatnonzero((gt[:, 0] == preds[index, 0]) & ~claimed)
        if not len(candidates):
            continue
        overlap = box_iou(preds[index, 2:], gt[candidates, 1:])
        best = int(np.argmax(overlap))
        if overlap[best] >= iou_threshold:
            matched = candidates[best]
            matches[index] = matched
            claimed[matched] = True
    return matches


def label_boxes(path, width, height):
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        rows.append([int(cls), (x-w/2)*width, (y-h/2)*height,
                     (x+w/2)*width, (y+h/2)*height])
    return np.asarray(rows, dtype=float).reshape(-1, 5)


def counts(records, threshold, n_classes):
    """Counts for all GT objects and predictions retained by the threshold."""
    tp = np.zeros(n_classes, dtype=int)
    fp = np.zeros(n_classes, dtype=int)
    gt_total = np.zeros(n_classes, dtype=int)
    bg_fp = bg_images_with_fp = images_with_fp = 0

    for rec in records:
        gt, pred, matched = rec["gt"], rec["pred"], rec["matched"]
        gt_total += np.bincount(gt[:, 0].astype(int), minlength=n_classes)
        use = pred[:, 1] >= threshold
        tp += np.bincount(pred[use & (matched >= 0), 0].astype(int),
                          minlength=n_classes)
        fp_here = pred[use & (matched < 0), 0].astype(int)
        fp += np.bincount(fp_here, minlength=n_classes)
        images_with_fp += bool(len(fp_here))
        if not len(gt):
            bg_fp += len(fp_here)
            bg_images_with_fp += bool(len(fp_here))

    return {"tp": tp, "fp": fp, "fn": gt_total - tp, "gt": gt_total,
            "background_fp": bg_fp, "background_images_with_fp": bg_images_with_fp,
            "images_with_fp": images_with_fp}


def metric_row(tp, fp, fn, n_images):
    tp, fp, fn = int(tp), int(fp), int(fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": f1, "fp_per_image": fp / n_images}


def aggregate(count, n_images):
    row = metric_row(count["tp"].sum(), count["fp"].sum(),
                     count["fn"].sum(), n_images)
    row.update({name: int(count[name]) for name in
                ("background_fp", "background_images_with_fp", "images_with_fp")})
    return row


def class_rows(count, names, n_images):
    return {name: metric_row(count["tp"][i], count["fp"][i],
                             count["fn"][i], n_images)
            for i, name in enumerate(names)}


def miss_details(records, threshold, names):
    """Partition misses using the available post-NMS, low-confidence candidates.

    Categories are diagnostic heuristics, not proven causes.
    """
    details = []
    for rec in records:
        gt, pred, matched = rec["gt"], rec["pred"], rec["matched"]
        detected = set(matched[(matched >= 0) & (pred[:, 1] >= threshold)])
        for k, obj in enumerate(gt):
            if k in detected:
                continue
            cls = int(obj[0])
            overlaps = box_iou(obj[1:], pred[:, 2:])
            h = np.flatnonzero(matched == k)
            correct = pred[:, 0] == cls
            if len(h):
                category = "below_threshold"
            elif np.any(correct & (overlaps >= IOU_MATCH)):
                category = "one_to_one_conflict"
            elif np.any(~correct & (overlaps >= IOU_MATCH)):
                category = "wrong_class_candidate"
            elif np.any(correct & (overlaps >= 0.1)):
                category = "poor_localization_candidate"
            else:
                category = "no_matching_candidate_at_floor"
            details.append({"image": rec["image"], "class": names[cls],
                            "category": category,
                            "box": [round(float(v), 2) for v in obj[1:]],
                            "matched_confidence": float(pred[h[0], 1]) if len(h) else None,
                            "best_same_class_iou": float(max(overlaps[correct], default=0.0))})
    return details


def summarize_model(records, names, thresholds=THRESHOLDS):
    n = len(records)
    if not n:
        raise ValueError("No validation images")
    metrics = {}
    per_class = {}
    for threshold in thresholds:
        c = counts(records, threshold, len(names))
        row = aggregate(c, n)
        metrics[threshold] = row
        per_class[threshold] = class_rows(c, names, n)
    peak_f1 = max(thresholds, key=lambda t: (metrics[t]["f1"], metrics[t]["recall"], t))
    operating = {}
    for budget in (0.25, 0.5, 1.0):
        eligible = [t for t in thresholds if metrics[t]["fp_per_image"] <= budget]
        operating[str(budget)] = (max(eligible, key=lambda t: (metrics[t]["recall"],
                                     metrics[t]["precision"], t)) if eligible else None)
    selected = sorted({t for t in [0.7, peak_f1, *operating.values()] if t is not None})
    return {
        "sweep": [{"threshold": t, **metrics[t]} for t in thresholds],
        "best_f1_threshold": peak_f1,
        "max_recall_under_fp_budget": operating,
        "selected_thresholds": {str(t): {"overall": metrics[t],
                                         "per_class": per_class[t],
                                         "misses": miss_details(records, t, names)}
                                for t in selected}
    }


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(dataset, weights, device, batch=8, imgsz=640):
    from ultralytics import YOLO
    import ultralytics
    import torch
    import yaml

    dataset = Path(dataset)
    names = ["airplane", "balloon", "bird", "helicopter", "kite"]
    source_yaml = dataset / "data.yaml"
    metadata = yaml.safe_load(source_yaml.read_text())
    if metadata.get("roboflow", {}).get("version") != 4 or metadata["names"] != names:
        raise ValueError("Expected the original Roboflow version 4 export and class order")
    images = sorted(p for p in (dataset / "valid/images").iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise ValueError("No validation images found")
    results = {
        "dataset_version": 4,
        "source_yaml_sha256": file_hash(source_yaml),
        "archive_sha256": file_hash(dataset / "dataset.zip") if (dataset / "dataset.zip").is_file() else None,
        "split": "val",
        "images": len(images),
        "image_size": imgsz,
        "confidence_floor": CONF_FLOOR,
        "nms_iou": NMS_IOU,
        "max_det": MAX_DET,
        "match_iou": IOU_MATCH,
        "batch": batch,
        "device": str(device),
        "hardware": torch.cuda.get_device_name(0) if str(device) != "cpu" and torch.cuda.is_available() else "CPU",
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "classes": names,
        "models": [],
    }

    for weight in map(Path, weights):
        model = YOLO(str(weight))
        if model.names != dict(enumerate(names)):
            raise ValueError(f"{weight.name}: class names do not match dataset")
        preds = model.predict(source=str(dataset / "valid/images"), conf=CONF_FLOOR,
                              iou=NMS_IOU, max_det=MAX_DET, imgsz=imgsz,
                              batch=batch, device=device, stream=True, verbose=False)
        records, seen = [], set()
        for result in preds:
            image = Path(result.path)
            if image.name in seen:
                raise ValueError(f"Image processed twice: {image.name}")
            seen.add(image.name)
            h, w = result.orig_shape
            gt = label_boxes(dataset / "valid/labels" / (image.stem + ".txt"), w, h)
            b = result.boxes
            pred = (np.column_stack((b.cls.cpu().numpy(), b.conf.cpu().numpy(),
                                      b.xyxy.cpu().numpy())) if b is not None
                    else np.empty((0, 6)))
            records.append({"image": image.name, "gt": gt, "pred": pred,
                            "matched": match_predictions(gt, pred)})
        if seen != {p.name for p in images}:
            raise RuntimeError("Not every validation image was evaluated")
        summary = summarize_model(records, names)
        results["models"].append({"checkpoint": weight.name, "sha256": file_hash(weight),
                                  "ground_truth_objects": sum(len(r["gt"]) for r in records),
                                  "background_images": sum(not len(r["gt"]) for r in records),
                                  **summary})
        print(f"Finished {weight.name}: {len(records)} images", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Root of the Roboflow v4 YOLO export")
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.dataset, args.weights, args.device, args.batch, args.imgsz)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
