"""Measure validation recall, object size and GPU timing across image sizes."""

import argparse
import json
from pathlib import Path

import numpy as np

from threshold_analysis import (THRESHOLDS, CONF_FLOOR, NMS_IOU, MAX_DET,
                                IOU_MATCH, file_hash, label_boxes, match_predictions,
                                metric_row, counts, aggregate)
from size_analysis import SIZE_BINS, size_bin

FIXED_CUTOFFS = {"best1.pt": (0.26, 0.34), "best-new.pt": (0.14, 0.49)}
BUDGETS = (0.25, 0.5, 1.0)


def concatenate(parts):
    nonempty = [a for a in parts if len(a)]
    return np.concatenate(nonempty) if nonempty else np.empty(0, dtype=np.float32)


def summarize_records(records, checkpoint, thresholds=THRESHOLDS):
    """Reuse confidence-ordered, class-aware matches at every threshold."""
    if not records:
        raise ValueError("No validation records")
    gt = np.zeros(3, dtype=int)
    correct = [[] for _ in SIZE_BINS]
    false = []
    for rec in records:
        labels, preds, matches = rec["gt"], rec["pred"], rec["matched"]
        sizes = np.array([SIZE_BINS.index(size_bin((b[3]-b[1])*(b[4]-b[2])))
                          for b in labels], dtype=int)
        gt += np.bincount(sizes, minlength=3)
        is_tp = matches >= 0
        matched_sizes = sizes[matches[is_tp]]
        conf = preds[is_tp, 1]
        for j in range(3):
            correct[j].append(conf[matched_sizes == j])
        false.append(preds[~is_tp, 1])
    correct = [concatenate(p) for p in correct]
    false = concatenate(false)
    sweep = []
    for t in thresholds:
        tp_size = np.array([np.count_nonzero(c >= t) for c in correct], dtype=int)
        fp = int(np.count_nonzero(false >= t))
        row = metric_row(int(tp_size.sum()), fp, int(gt.sum()-tp_size.sum()), len(records))
        row["threshold"] = t
        row["by_size"] = {s: {"gt": int(gt[j]), "tp": int(tp_size[j]),
                             "fn": int(gt[j]-tp_size[j]),
                             "recall": float(tp_size[j]/gt[j]) if gt[j] else None}
                          for j, s in enumerate(SIZE_BINS)}
        sweep.append(row)
    best = max(sweep, key=lambda r: (r["f1"], r["recall"], r["threshold"]))
    budgets = {}
    for cap in BUDGETS:
        eligible = [r for r in sweep if r["fp_per_image"] <= cap]
        budgets[str(cap)] = (max(eligible, key=lambda r: (r["recall"], r["precision"], r["threshold"]))["threshold"]
                             if eligible else None)
    selected = {t for t in [0.7, best["threshold"], *budgets.values(),
                             *FIXED_CUTOFFS.get(checkpoint, ())] if t is not None}
    rows_by_t = {r["threshold"]: r for r in sweep}
    selections = {}
    # Reconcile the vectorized summary with the original evaluator at selected points.
    for t in sorted(selected & set(rows_by_t)):
        row = rows_by_t[t]
        check = aggregate(counts(records, t, 5), len(records))
        if any(row[k] != check[k] for k in ("tp", "fp", "fn")):
            raise ValueError(f"Matching reconciliation failed at {t}")
        selections[str(t)] = {**row, "background_fp": check["background_fp"],
                             "background_images_with_fp": check["background_images_with_fp"]}
    return {"ground_truth_by_size": dict(zip(SIZE_BINS, map(int, gt))),
            "best_f1_threshold": best["threshold"],
            "max_recall_under_fp_budget": budgets,
            "sweep": sweep, "selected_thresholds": selections}


def timing_summary(speeds, batch):
    """Ultralytics batch-average per-image times, after initial batch and tail."""
    n = len(speeds)
    stop = n - n % batch
    rows = speeds[batch:stop]
    if not rows:
        raise ValueError("Need at least two complete batches for timing")
    a = np.array([[s[k] for k in ("preprocess", "inference", "postprocess")]
                  for s in rows], dtype=float)
    if np.any(~np.isfinite(a)) or np.any(a < 0):
        raise ValueError("Invalid reported timing")
    total = a.sum(axis=1)
    return {"images": len(rows), "excluded_initial_images": batch,
            "excluded_tail_images": n-stop,
            "mean_preprocess_ms": float(a[:, 0].mean()),
            "mean_inference_ms": float(a[:, 1].mean()),
            "mean_postprocess_ms": float(a[:, 2].mean()),
            "mean_total_ms": float(total.mean()),
            "p50_total_ms": float(np.median(total)),
            "p95_total_ms": float(np.quantile(total, .95))}


def run(dataset, weights, device, batch=8, sizes=(640, 960, 1280)):
    from ultralytics import YOLO
    import ultralytics
    import torch
    import yaml

    dataset = Path(dataset)
    names = ["airplane", "balloon", "bird", "helicopter", "kite"]
    meta = yaml.safe_load((dataset / "data.yaml").read_text())
    if meta["names"] != names or meta.get("roboflow", {}).get("version") != 4:
        raise ValueError("Expected the original Roboflow v4 export and class order")
    images = sorted(p for p in (dataset / "valid/images").iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(images) != 377:
        raise ValueError("Expected all 377 validation images")
    labels = {p.name: label_boxes(dataset / "valid/labels" / (p.stem + ".txt"), 640, 640)
              for p in images}
    if sum(map(len, labels.values())) != 620:
        raise ValueError("Expected 620 validation GT boxes")
    if any(s % 32 for s in sizes):
        raise ValueError("Inference sizes must be multiples of 32")
    report = {"dataset_version": 4, "split": "val", "images": len(images),
              "ground_truth_objects": 620, "source_image_size": 640, "classes": names,
              "archive_sha256": file_hash(dataset / "dataset.zip") if (dataset / "dataset.zip").is_file() else None,
              "source_yaml_sha256": file_hash(dataset / "data.yaml"),
              "sizes": list(sizes), "batch": batch, "confidence_floor": CONF_FLOOR,
              "nms_iou": NMS_IOU, "max_det": MAX_DET, "match_iou": IOU_MATCH,
              "hardware": torch.cuda.get_device_name(0) if str(device) != "cpu" and torch.cuda.is_available() else "CPU",
              "device": str(device), "ultralytics": ultralytics.__version__,
              "torch": torch.__version__, "precision": "FP32", "models": []}
    expected = set(labels)
    for weight in map(Path, weights):
        digest = file_hash(weight)
        for size in sizes:
            model = YOLO(str(weight))
            if model.names != dict(enumerate(names)):
                raise ValueError("Checkpoint class order differs")
            predictions = model.predict(source=str(dataset / "valid/images"), conf=CONF_FLOOR,
                                        iou=NMS_IOU, max_det=MAX_DET, imgsz=size,
                                        batch=batch, device=device, half=False,
                                        stream=True, verbose=False)
            records, seen, speeds = [], set(), []
            for result in predictions:
                key = Path(result.path).name
                if key not in expected or key in seen or result.orig_shape != (640, 640):
                    raise ValueError(f"Unexpected validation image or shape: {key}")
                seen.add(key)
                b = result.boxes
                pred = (np.column_stack((b.cls.cpu().numpy(), b.conf.cpu().numpy(),
                                         b.xyxy.cpu().numpy())) if b is not None
                        else np.empty((0, 6), dtype=np.float32))
                gt = labels[key]
                records.append({"image": key, "gt": gt, "pred": pred,
                                "matched": match_predictions(gt, pred)})
                speeds.append(result.speed)
            if seen != expected:
                raise ValueError("Incomplete validation pass")
            result = summarize_records(records, weight.name)
            if result["ground_truth_by_size"] != {"small": 35, "medium": 171, "large": 414}:
                raise ValueError("GT size strata differ")
            row = {"checkpoint": weight.name, "sha256": digest, "imgsz": size,
                   "timing": timing_summary(speeds, batch), **result}
            report["models"].append(row)
            t = row["max_recall_under_fp_budget"]["0.5"]
            selected = row["selected_thresholds"].get(str(t))
            print(f"Finished {weight.name} at {size}: {len(records)} images; "
                  f"0.5 FP/image cutoff={t}, recall={selected['recall'] if selected else None}, "
                  f"mean inference={row['timing']['mean_inference_ms']:.2f} ms/image", flush=True)
            del model, predictions, records
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 960, 1280])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.dataset, args.weights, args.device, args.batch, args.sizes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
