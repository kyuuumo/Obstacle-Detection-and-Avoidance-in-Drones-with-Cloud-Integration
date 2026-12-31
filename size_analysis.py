"""Stratify the fixed-threshold validation recall by annotated object size."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image

from threshold_analysis import file_hash, label_boxes

SIZE_BINS = ("small", "medium", "large")
CATEGORIES = ("below_threshold", "one_to_one_conflict", "wrong_class_candidate",
              "poor_localization_candidate", "no_matching_candidate_at_floor")


def size_bin(area):
    if area < 32 ** 2:
        return "small"
    if area < 96 ** 2:
        return "medium"
    return "large"


def box_key(image, name, xyxy):
    # The threshold report writes boxes rounded to 2 decimals.
    return image, name, tuple(round(float(x), 2) for x in xyxy)


def load_report(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    return json.loads(path.read_text())


def validation_objects(dataset, report):
    dataset = Path(dataset)
    if report["split"] != "val" or report["image_size"] != 640:
        raise ValueError("Expected the 640-pixel validation experiment")
    if file_hash(dataset / "data.yaml") != report["source_yaml_sha256"]:
        raise ValueError("Dataset YAML does not match the threshold report")
    archive = dataset / "dataset.zip"
    if archive.is_file() and report["archive_sha256"] != file_hash(archive):
        raise ValueError("Dataset archive does not match the threshold report")
    names = report["classes"]
    objects = defaultdict(list)
    images = sorted(p for p in (dataset / "valid/images").iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(images) != report["images"]:
        raise ValueError("Validation image count differs")
    for i, image in enumerate(images):
        with Image.open(image) as im:
            if im.size != (640, 640):
                raise ValueError(f"{image.name}: expected a 640 x 640 export")
        for obj in label_boxes(dataset / "valid/labels" / (image.stem + ".txt"), 640, 640):
            cls = names[int(obj[0])]
            xyxy = obj[1:]
            area = float((xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
            if area <= 0:
                raise ValueError(f"{image.name}: nonpositive annotated box area")
            key = box_key(image.name, cls, xyxy)
            entry = (i, cls, size_bin(area))
            if objects[key] and objects[key][0] != entry:
                raise ValueError(f"{image.name}: rounded box identity is ambiguous")
            objects[key].append(entry)
    return images, objects


def matched_misses(misses, objects):
    """Match report records to GT identities as a multiset (including duplicates)."""
    used = Counter()
    result = []
    for miss in misses:
        key = box_key(miss["image"], miss["class"], miss["box"])
        if used[key] >= len(objects.get(key, [])):
            raise ValueError(f"Missed box not found or duplicated in GT: {key}")
        if miss["category"] not in CATEGORIES:
            raise ValueError("Unrecognised diagnostic")
        result.append((objects[key][used[key]], miss["category"]))
        used[key] += 1
    return result


def summarize_size(gt, fn, boot_weights):
    result = []
    for j, name in enumerate(SIZE_BINS):
        n = int(gt[:, j].sum())
        missed = int(fn[:, j].sum())
        if missed > n:
            raise ValueError("Misses exceed annotated objects")
        row = {"size": name, "gt": n, "tp": n - missed, "fn": missed,
               "images_with_gt": int(np.count_nonzero(gt[:, j])),
               "recall": (n - missed) / n if n else None, "recall_ci95": None}
        den = boot_weights @ gt[:, j]
        num = boot_weights @ (gt[:, j] - fn[:, j])
        valid = den > 0
        if n and np.any(valid):
            row["recall_ci95"] = np.quantile(num[valid] / den[valid], [.025, .975]).tolist()
        result.append(row)
    return result


def analyze(dataset, report, resamples=5000, seed=42):
    if resamples < 1:
        raise ValueError("At least one bootstrap resample required")
    images, objects = validation_objects(dataset, report)
    gt = np.zeros((len(images), 3), dtype=int)
    by_class = Counter()
    for entries in objects.values():
        for i, cls, size in entries:
            gt[i, SIZE_BINS.index(size)] += 1
            by_class[(cls, size)] += 1
    rng = np.random.default_rng(seed)
    boot_weights = rng.multinomial(len(images), np.full(len(images), 1 / len(images)), size=resamples)
    output = {"dataset_version": report["dataset_version"], "split": "val",
              "images": len(images), "gt": int(gt.sum()), "image_size": 640,
              "archive_sha256": report["archive_sha256"],
              "source_yaml_sha256": report["source_yaml_sha256"],
              "size_definition": {"small": "area < 1024 px^2", "medium": "1024 <= area < 9216 px^2",
                                  "large": "area >= 9216 px^2"},
              "bootstrap": {"unit": "image", "resamples": resamples, "seed": seed,
                            "ci": "percentile 2.5/97.5; descriptive on validation"},
              "gt_by_class": {cls: {s: by_class[(cls, s)] for s in SIZE_BINS}
                              for cls in report["classes"]},
              "models": []}
    for model in report["models"]:
        if model["ground_truth_objects"] != int(gt.sum()):
            raise ValueError("GT count differs from threshold experiment")
        selected = dict(model["selected_thresholds"])
        # A miss with no valid match at the confidence floor remains missed
        # there. Verify the derived floor count against the measured sweep.
        floor = str(report["confidence_floor"])
        floor_misses = [m for m in selected["0.7"]["misses"] if m["category"] != "below_threshold"]
        floor_metrics = next(r for r in model["sweep"] if r["threshold"] == report["confidence_floor"])
        selected[floor] = {"overall": floor_metrics, "misses": floor_misses}
        results = {"checkpoint": model["checkpoint"], "sha256": model["sha256"],
                   "best_f1_threshold": model["best_f1_threshold"],
                   "max_recall_under_fp_budget": model["max_recall_under_fp_budget"],
                   "thresholds": {}}
        for t, item in sorted(selected.items(), key=lambda p: float(p[0])):
            if len(item["misses"]) != item["overall"]["fn"]:
                raise ValueError("Miss count does not equal recorded FN")
            miss_entries = matched_misses(item["misses"], objects)
            fn = np.zeros_like(gt)
            missed_class = Counter()
            diagnoses = Counter()
            for (i, cls, s), category in miss_entries:
                fn[i, SIZE_BINS.index(s)] += 1
                missed_class[(cls, s)] += 1
                diagnoses[(s, category)] += 1
            if np.any(fn > gt):
                raise ValueError("Image-level FN exceeds GT count")
            size_rows = summarize_size(gt, fn, boot_weights)
            assert sum(r["tp"] for r in size_rows) == item["overall"]["tp"]
            results["thresholds"][t] = {"overall": item["overall"], "by_size": size_rows,
                "by_class_size": {cls: {s: {"gt": by_class[(cls, s)], "fn": missed_class[(cls, s)]}
                                        for s in SIZE_BINS} for cls in report["classes"]},
                "diagnoses_by_size": {s: {k: diagnoses[(s, k)] for k in CATEGORIES} for s in SIZE_BINS}}
        output["models"].append(results)
    return output



def plot_results(output, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    x = np.arange(len(SIZE_BINS))
    for ax, policy in zip(axes, ("existing", "budget")):
        for i, (model, color) in enumerate(zip(output["models"], ("#1b6ca8", "#d05a27"))):
            if policy == "existing":
                t = "0.7"
            else:
                t = str(model["max_recall_under_fp_budget"]["0.5"])
            rows = model["thresholds"][t]["by_size"]
            values = np.array([r["recall"] for r in rows]) * 100
            bounds = np.array([r["recall_ci95"] for r in rows]) * 100
            err = np.maximum(0, np.array([values - bounds[:, 0], bounds[:, 1] - values]))
            ax.bar(x + (i - .5) * .34, values, width=.32, color=color,
                   label=f"{model['checkpoint']} ({t})", yerr=err, capsize=3,
                   error_kw={"elinewidth": 1})
        ax.set_xticks(x, [f"{r['size'].title()}\n(n={r['gt']})" for r in rows])
        ax.set_ylim(0, 100)
        ax.set_title("Existing threshold" if policy == "existing" else "0.5 FP/image budget")
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("Object recall (%)")
    fig.suptitle("Recall by annotated object size — 95% image-bootstrap intervals", fontsize=12)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True, help="Original threshold JSON (plain or gzip)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path, help="Optional size-recall figure")
    args = parser.parse_args()
    output = analyze(args.dataset, load_report(args.report))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    if args.plot:
        plot_results(output, args.plot)


if __name__ == "__main__":
    main()
