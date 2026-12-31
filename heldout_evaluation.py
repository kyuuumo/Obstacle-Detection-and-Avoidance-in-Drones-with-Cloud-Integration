"""Run a fixed, committed evaluation protocol on the Roboflow v4 test split."""

import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from threshold_analysis import (CONF_FLOOR, NMS_IOU, MAX_DET, IOU_MATCH, file_hash,
                                label_boxes, match_predictions, counts, aggregate, class_rows)
from resolution_analysis import timing_summary
from size_analysis import size_bin, SIZE_BINS
from fusion_analysis import FUSION_IOU, fuse_records, detected, compare_paired


def verify_test_files(dataset, archive, protocol):
    if file_hash(archive) != protocol["archive_sha256"]:
        raise ValueError("Archive SHA-256 mismatch")
    if file_hash(dataset/"data.yaml") != protocol["source_yaml_sha256"]:
        raise ValueError("Dataset metadata SHA-256 mismatch")
    with zipfile.ZipFile(archive) as z:
        names = {n for n in z.namelist() if not n.endswith("/")
                 and n.startswith(("test/images/", "test/labels/"))}
        actual = {str(p.relative_to(dataset)) for sub in ("test/images", "test/labels")
                  for p in (dataset/sub).iterdir() if p.is_file()}
        if names != actual:
            raise ValueError("Test image/label inventory differs from original archive")
        for name in sorted(names):
            if z.read(name) != (dataset/name).read_bytes():
                raise ValueError(f"Test file content differs from original archive: {name}")
    images = sorted(p for p in (dataset/"test/images").iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(images) != protocol["expected_images"]:
        raise ValueError("Test image count differs from protocol")
    return images, len(names)


def assert_protocol(protocol, weights_dir):
    checks = {"split": "test", "confidence_floor": CONF_FLOOR,
              "single_scale_nms_iou": NMS_IOU, "single_scale_max_det": MAX_DET,
              "match_iou": IOU_MATCH, "fusion_iou": FUSION_IOU, "fusion_max_det": MAX_DET,
              "source_image_size": 640, "no_test_threshold_selection": True,
              "size_cutoffs_px2": [32**2, 96**2], "precision": "FP32"}
    for k,v in checks.items():
        if protocol[k] != v:
            raise ValueError(f"Protocol and evaluator mismatch: {k}")
    defaults = [("best1.pt","original",[640],.7,None),
                ("best1.pt","tuned_640",[640],.26,None),
                ("best1.pt","gated_fusion",[640,1280],.29,32**2),
                ("best-new.pt","original",[640],.7,None),
                ("best-new.pt","tuned_640",[640],.14,None),
                ("best-new.pt","gated_fusion",[640,1280],.37,96**2)]
    actual = [(c["checkpoint"],c["name"],c["imgsz"],c["cutoff"],c["gate_high_predicted_area_lt"])
              for c in protocol["candidates"]]
    if actual != defaults:
        raise ValueError("Candidate list differs from the frozen design")
    for path,digest in protocol["evaluator_dependencies_sha256"].items():
        if file_hash(Path(__file__).parent/path) != digest:
            raise ValueError(f"Evaluator dependency SHA-256 mismatch: {path}")
    for path,digest in protocol["checkpoint_sha256"].items():
        if file_hash(weights_dir/path) != digest:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")


def collect_test(dataset, weight, size, labels, names, device, batch):
    from ultralytics import YOLO
    import torch

    model = YOLO(str(weight))
    if model.names != dict(enumerate(names)):
        raise ValueError("Checkpoint class order mismatch")
    predictions = model.predict(source=str(dataset/"test/images"), conf=CONF_FLOOR,
                                iou=NMS_IOU, max_det=MAX_DET, imgsz=size,
                                device=device, batch=batch, half=False, stream=True, verbose=False)
    records, speeds, seen = [], [], set()
    for result in predictions:
        key = Path(result.path).name
        if key in seen or key not in labels or result.orig_shape != (640,640):
            raise ValueError(f"Unexpected test image or shape: {key}")
        seen.add(key)
        b = result.boxes
        pred = (np.column_stack((b.cls.cpu().numpy(),b.conf.cpu().numpy(),b.xyxy.cpu().numpy()))
                if b is not None else np.empty((0,6),dtype=np.float32))
        gt = labels[key]
        records.append({"image": key, "gt": gt, "pred": pred, "matched": match_predictions(gt,pred)})
        speeds.append(result.speed)
    if seen != set(labels):
        raise ValueError("Test prediction pass incomplete")
    timing = timing_summary(speeds,batch)
    del model,predictions
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records,timing


def recall_interval(gt, tp, weights):
    n = int(gt.sum())
    hits = int(tp.sum())
    if not n:
        return {"gt": 0, "tp": 0, "fn": 0, "recall": None, "recall_ci95": None}
    den = weights @ gt
    num = weights @ tp
    valid = den > 0
    return {"gt": n, "tp": hits, "fn": n-hits, "recall": hits/n,
            "recall_ci95": np.quantile(num[valid]/den[valid],[.025,.975]).tolist()
                            if np.any(valid) else None}


def summarize_fixed(records, threshold, names, bootstrap_weights):
    c = counts(records,threshold,len(names))
    overall = aggregate(c,len(records))
    gt_size = np.zeros((len(records),3),dtype=int)
    tp_size = np.zeros_like(gt_size)
    gt_class = np.zeros((len(records),len(names)),dtype=int)
    tp_class = np.zeros_like(gt_class)
    image_rows = []
    for i,rec in enumerate(records):
        matched = detected(rec,threshold)
        gt = rec["gt"]
        for j,obj in enumerate(gt):
            k = SIZE_BINS.index(size_bin((obj[3]-obj[1])*(obj[4]-obj[2])))
            cls = int(obj[0])
            gt_size[i,k] += 1
            gt_class[i,cls] += 1
            tp_size[i,k] += int(j in matched)
            tp_class[i,cls] += int(j in matched)
        fp = int(np.count_nonzero((rec["matched"]<0)&(rec["pred"][:,1]>=threshold)))
        image_rows.append({"image":rec["image"],"gt":len(gt),"tp":len(matched),
                           "fn":len(gt)-len(matched),"fp":fp,
                           "size_gt":gt_size[i].tolist(),"size_tp":tp_size[i].tolist()})
    overall["recall_ci95"] = recall_interval(gt_size.sum(axis=1),tp_size.sum(axis=1),bootstrap_weights)["recall_ci95"]
    by_size = {s:recall_interval(gt_size[:,i],tp_size[:,i],bootstrap_weights)
               for i,s in enumerate(SIZE_BINS)}
    by_class = class_rows(c,names,len(records))
    for i,name in enumerate(names):
        r=recall_interval(gt_class[:,i],tp_class[:,i],bootstrap_weights)
        by_class[name]["recall"]=r["recall"]
        by_class[name]["recall_ci95"]=r["recall_ci95"]
        if not r["gt"]:
            by_class[name]["f1"]=None
        by_class[name]["gt"]=r["gt"]
    if overall["tp"] != sum(r["tp"] for r in by_size.values()) or overall["fp"] != sum(r["fp"] for r in image_rows):
        raise ValueError("Per-stratum/per-image counts failed reconciliation")
    return {"threshold":threshold,"overall":overall,"by_size":by_size,
            "by_class":by_class,"per_image":image_rows}


def paired_size_intervals(base, candidate, bootstrap_weights):
    """Use aligned per-image size counts for a descriptive paired change CI."""
    other = {r["image"]:r for r in candidate["per_image"]}
    gt, diff = [], []
    for a in base["per_image"]:
        b=other[a["image"]]
        if a["size_gt"]!=b["size_gt"]:
            raise ValueError("Paired GT strata differ")
        gt.append(a["size_gt"])
        diff.append(np.array(b["size_tp"])-np.array(a["size_tp"]))
    gt=np.asarray(gt,dtype=int); diff=np.asarray(diff,dtype=int)
    result={}
    for i,s in enumerate(SIZE_BINS):
        n=int(gt[:,i].sum())
        den=bootstrap_weights@gt[:,i]; num=bootstrap_weights@diff[:,i]
        valid=den>0
        result[s]={"gt":n,"delta_recall":float(diff[:,i].sum()/n) if n else None,
                   "ci95":np.quantile(num[valid]/den[valid],[.025,.975]).tolist()
                          if n and np.any(valid) else None}
    return result


def run(dataset, archive, protocol_path, weights_dir, device=0):
    import torch
    import ultralytics

    dataset,archive,protocol_path,weights_dir=map(Path,(dataset,archive,protocol_path,weights_dir))
    protocol=json.loads(protocol_path.read_text())
    assert_protocol(protocol,weights_dir)
    if ultralytics.__version__ != protocol["ultralytics"] or torch.__version__ != protocol["torch"]:
        raise ValueError("Software environment differs from the frozen protocol")
    hardware=torch.cuda.get_device_name(0) if str(device)!="cpu" and torch.cuda.is_available() else "CPU"
    if hardware!=protocol["target_hardware"]:
        raise ValueError("Hardware differs from the frozen T4 protocol")
    images,verified=verify_test_files(dataset,archive,protocol)
    labels={p.name:label_boxes(dataset/"test/labels"/(p.stem+".txt"),640,640) for p in images}
    n=len(images)
    names=protocol["classes"]
    batch=protocol["batch"]
    rng=np.random.default_rng(protocol["bootstrap_seed"])
    boot=rng.multinomial(n,np.full(n,1/n),size=protocol["bootstrap_resamples"])
    report={"protocol_sha256":file_hash(protocol_path),"protocol":protocol,
            "split":"test","images":n,"verified_test_files":verified,
            "ground_truth_objects":sum(map(len,labels.values())),
            "background_images":sum(not len(gt) for gt in labels.values()),
            "hardware":hardware,"ultralytics":ultralytics.__version__,"torch":torch.__version__,
            "models":[]}
    print(f"Verified {verified} test image/label files; {n} test images; "
          f"{report['ground_truth_objects']} labelled objects.",flush=True)
    for checkpoint in protocol["checkpoint_sha256"]:
        base,t_base=collect_test(dataset,weights_dir/checkpoint,640,labels,names,device,batch)
        high,t_high=collect_test(dataset,weights_dir/checkpoint,1280,labels,names,device,batch)
        configs=[c for c in protocol["candidates"] if c["checkpoint"]==checkpoint]
        fused,stats,t_fusion=fuse_records(base,high,configs[2]["gate_high_predicted_area_lt"],batch)
        model={"checkpoint":checkpoint,"sha256":protocol["checkpoint_sha256"][checkpoint],
               "timing":{"640":t_base,"1280":t_high,"fusion_cpu":t_fusion,
                         "fusion_component_sum_ms":t_base["mean_total_ms"]+t_high["mean_total_ms"]+t_fusion["mean_cpu_fusion_ms"]},
               "fusion_candidate_counts_at_floor":stats,"configurations":{},"paired_comparisons":{}}
        recs={"original":base,"tuned_640":base,"gated_fusion":fused}
        for c in configs:
            name=c["name"]
            s=summarize_fixed(recs[name],c["cutoff"],names,boot)
            model["configurations"][name]=s
            row=s["overall"]
            print(f"{checkpoint} {name} cutoff={c['cutoff']}: TP={row['tp']} "
                  f"FP={row['fp']} FN={row['fn']} recall={row['recall']:.4f}",flush=True)
        for a,b in [("tuned_640","gated_fusion"),("original","tuned_640")]:
            x,y=model["configurations"][a],model["configurations"][b]
            p=compare_paired(recs[a],recs[b],x["threshold"],y["threshold"],
                             seed=protocol["bootstrap_seed"],resamples=protocol["bootstrap_resamples"])
            p["by_size_delta"]=paired_size_intervals(x,y,boot)
            if p["gained"]-p["lost"]!=y["overall"]["tp"]-x["overall"]["tp"]:
                raise ValueError("Paired counts do not reconcile")
            model["paired_comparisons"][f"{b}_vs_{a}"]=p
        report["models"].append(model)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--weights-dir",type=Path,required=True)
    parser.add_argument("--device",default="0")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    report=run(args.dataset,args.archive,args.protocol,args.weights_dir,args.device)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
