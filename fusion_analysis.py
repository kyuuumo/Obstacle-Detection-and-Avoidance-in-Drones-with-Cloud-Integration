"""Evaluate same-checkpoint 640/1280 multi-scale detection fusion on v4 validation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from threshold_analysis import (CONF_FLOOR, NMS_IOU, MAX_DET, IOU_MATCH, box_iou,
                                file_hash, label_boxes, match_predictions)
from resolution_analysis import summarize_records, timing_summary
from size_analysis import SIZE_BINS, size_bin

FUSION_IOU = 0.5
VARIANTS = {"pooled": None, "small_medium_gate": 96**2, "small_gate": 32**2}


def fuse_predictions(base, high, max_high_area=None, iou_threshold=FUSION_IOU,
                     max_det=MAX_DET):
    """Class-aware cross-scale NMS; same-scale detections were already filtered.

    Raw confidences rank candidates without calibration. At equal scores the
    640px view wins via stable sorting. Any area gate uses the *predicted*
    original-image box, never ground truth. Final output is capped at max_det.
    """
    base = np.asarray(base).reshape(-1, 6)
    high = np.asarray(high).reshape(-1, 6)
    initial_high = len(high)
    if max_high_area is not None:
        areas = np.prod(np.maximum(high[:, 4:6] - high[:, 2:4], 0), axis=1)
        high = high[areas < max_high_area]
    pool = np.concatenate((base, high))
    sources = np.r_[np.zeros(len(base), dtype=int), np.ones(len(high), dtype=int)]
    order = np.argsort(-pool[:, 1], kind="stable")
    removed = np.zeros(len(pool), dtype=bool)
    kept = []
    for pos, index in enumerate(order):
        if removed[index]:
            continue
        kept.append(index)
        later = order[pos+1:]
        candidates = later[(~removed[later]) & (sources[later] != sources[index])
                           & (pool[later, 0] == pool[index, 0])]
        if len(candidates):
            overlaps = box_iou(pool[index, 2:], pool[candidates, 2:])
            removed[candidates[overlaps >= iou_threshold]] = True
    stats = {"base_candidates": len(base), "high_candidates": initial_high,
             "high_gated_out": initial_high-len(high),
             "cross_scale_suppressed": int(removed.sum()),
             "cap_removed": max(0, len(kept)-max_det),
             "kept": min(max_det, len(kept))}
    return pool[np.asarray(kept[:max_det], dtype=int)], stats


def collect(dataset, weight, size, labels, device, batch):
    from ultralytics import YOLO
    import torch

    model = YOLO(str(weight))
    expected_names = dict(enumerate(["airplane", "balloon", "bird", "helicopter", "kite"]))
    if model.names != expected_names:
        raise ValueError("Unexpected checkpoint class order")
    predictions = model.predict(source=str(dataset/"valid/images"), conf=CONF_FLOOR,
                                iou=NMS_IOU, max_det=MAX_DET, imgsz=size,
                                device=device, batch=batch, half=False, stream=True, verbose=False)
    records, speeds, seen = [], [], set()
    for result in predictions:
        key = Path(result.path).name
        if key in seen or key not in labels or result.orig_shape != (640, 640):
            raise ValueError(f"Unexpected image: {key}")
        seen.add(key)
        b = result.boxes
        pred = (np.column_stack((b.cls.cpu().numpy(), b.conf.cpu().numpy(), b.xyxy.cpu().numpy()))
                if b is not None else np.empty((0, 6), dtype=np.float32))
        gt = labels[key]
        records.append({"image": key, "gt": gt, "pred": pred, "matched": match_predictions(gt, pred)})
        speeds.append(result.speed)
    if seen != set(labels):
        raise ValueError("Incomplete validation pass")
    timing = timing_summary(speeds, batch)
    del model, predictions
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records, timing


def fuse_records(base, high, max_high_area, batch):
    high_by_image = {rec["image"]: rec for rec in high}
    if set(high_by_image) != {rec["image"] for rec in base}:
        raise ValueError("Scale passes did not evaluate identical images")
    output, times, stats = [], [], None
    for rec in base:
        other = high_by_image[rec["image"]]
        if not np.array_equal(rec["gt"], other["gt"]):
            raise ValueError("Ground truth differs across scale passes")
        start = perf_counter()
        pred, st = fuse_predictions(rec["pred"], other["pred"], max_high_area)
        times.append((perf_counter()-start)*1000)
        if stats is None:
            stats = dict.fromkeys(st, 0)
        for k, v in st.items():
            stats[k] += v
        output.append({"image": rec["image"], "gt": rec["gt"], "pred": pred,
                       "matched": match_predictions(rec["gt"], pred)})
    valid_times = times[batch:len(times)-len(times)%batch]
    return output, stats, {"images": len(valid_times),
                           "mean_cpu_fusion_ms": float(np.mean(valid_times)),
                           "p95_cpu_fusion_ms": float(np.quantile(valid_times, .95))}


def detected(rec, threshold):
    return set(rec["matched"][(rec["matched"] >= 0) & (rec["pred"][:, 1] >= threshold)])


def compare_paired(base, candidate, base_threshold, candidate_threshold, seed=42, resamples=5000):
    """Paired GT recoveries/losses, and descriptive image-cluster bootstrap CI."""
    other = {r["image"]: r for r in candidate}
    if set(other) != {r["image"] for r in base}:
        raise ValueError("Candidate and baseline have different images")
    sizes = {s: {"gained": 0, "lost": 0, "retained": 0, "missed_both": 0} for s in SIZE_BINS}
    per_image = []
    for rec in base:
        compare = other[rec["image"]]
        gt = rec["gt"]
        if not np.array_equal(gt, compare["gt"]):
            raise ValueError("GT differs between configurations")
        a, b = detected(rec, base_threshold), detected(compare, candidate_threshold)
        for i, obj in enumerate(gt):
            s = size_bin((obj[3]-obj[1])*(obj[4]-obj[2]))
            category = ("retained" if i in a and i in b else "lost" if i in a else
                        "gained" if i in b else "missed_both")
            sizes[s][category] += 1
        per_image.append([len(b)-len(a), len(gt)])
    arr = np.asarray(per_image, dtype=int)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(base), np.full(len(base), 1/len(base)), size=resamples)
    den = weights @ arr[:, 1]
    num = weights @ arr[:, 0]
    valid = den > 0
    return {"by_size": sizes, "gained": sum(v["gained"] for v in sizes.values()),
            "lost": sum(v["lost"] for v in sizes.values()),
            "delta_recall": float(arr[:, 0].sum()/arr[:, 1].sum()),
            "delta_recall_ci95": np.quantile(num[valid]/den[valid], [.025, .975]).tolist(),
            "bootstrap_seed": seed, "bootstrap_resamples": resamples}


def run(dataset, weights, device, batch=8):
    import torch
    import ultralytics
    import yaml

    dataset = Path(dataset)
    names = ["airplane", "balloon", "bird", "helicopter", "kite"]
    meta = yaml.safe_load((dataset/"data.yaml").read_text())
    if meta["names"] != names or meta.get("roboflow", {}).get("version") != 4:
        raise ValueError("Expected the original Roboflow v4 data")
    images = sorted(p for p in (dataset/"valid/images").iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(images) != 377:
        raise ValueError("Expected 377 validation images")
    labels = {p.name: label_boxes(dataset/"valid/labels"/(p.stem+".txt"), 640, 640) for p in images}
    if sum(map(len, labels.values())) != 620:
        raise ValueError("Expected 620 validation GT boxes")
    report = {"dataset_version": 4, "split": "val", "images": len(images),
              "ground_truth_objects": 620, "source_image_size": 640, "classes": names,
              "archive_sha256": file_hash(dataset/"dataset.zip") if (dataset/"dataset.zip").is_file() else None,
              "source_yaml_sha256": file_hash(dataset/"data.yaml"),
              "sizes": [640,1280], "batch": batch, "confidence_floor": CONF_FLOOR,
              "single_scale_nms_iou": NMS_IOU, "single_scale_max_det": MAX_DET,
              "fusion_iou": FUSION_IOU, "fusion_max_det": MAX_DET, "match_iou": IOU_MATCH,
              "variants": VARIANTS, "hardware": torch.cuda.get_device_name(0) if str(device)!="cpu" and torch.cuda.is_available() else "CPU",
              "device": str(device), "ultralytics": ultralytics.__version__,
              "torch": torch.__version__, "precision": "FP32", "models": []}
    for path in map(Path, weights):
        base, t_base = collect(dataset, path, 640, labels, device, batch)
        print(f"Collected {path.name} 640px: {len(base)} images", flush=True)
        high, t_high = collect(dataset, path, 1280, labels, device, batch)
        print(f"Collected {path.name} 1280px: {len(high)} images", flush=True)
        base_s = summarize_records(base, path.name)
        high_s = summarize_records(high, path.name)
        base_cutoff = base_s["max_recall_under_fp_budget"]["0.5"]
        results = {"checkpoint": path.name, "sha256": file_hash(path),
                   "single_scale_timing": {"640": t_base, "1280": t_high}, "configurations": {}}
        results["configurations"]["640"] = {"summary": base_s,
            "estimated_sequential_pipeline_ms": t_base["mean_total_ms"]}
        results["configurations"]["1280"] = {"summary": high_s,
            "estimated_sequential_pipeline_ms": t_high["mean_total_ms"]}
        for name, gate in VARIANTS.items():
            fused, stats, timing = fuse_records(base, high, gate, batch)
            summary = summarize_records(fused, path.name)
            if summary["ground_truth_by_size"] != {"small": 35, "medium": 171, "large": 414}:
                raise ValueError("GT strata differ")
            t = summary["max_recall_under_fp_budget"]["0.5"]
            paired = compare_paired(base, fused, base_cutoff, t)
            row = summary["selected_thresholds"][str(t)]
            expected_delta = row["tp"]-base_s["selected_thresholds"][str(base_cutoff)]["tp"]
            if paired["gained"]-paired["lost"] != expected_delta:
                raise ValueError("Paired gains/losses failed reconciliation")
            results["configurations"][name] = {"summary": summary,
                "candidate_counts_at_floor": stats, "cpu_fusion_timing": timing,
                "paired_vs_640_at_budget": paired,
                "estimated_sequential_pipeline_ms": t_base["mean_total_ms"]+t_high["mean_total_ms"]+timing["mean_cpu_fusion_ms"]}
            print(f"{path.name} {name}: cutoff={t}, recall={row['recall']:.4f}, "
                  f"small TP={row['by_size']['small']['tp']}, FP/image={row['fp_per_image']:.4f}", flush=True)
        report["models"].append(results)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.dataset, args.weights, args.device, args.batch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
