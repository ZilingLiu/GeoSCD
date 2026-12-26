"""Evaluate GeoSCD masks: released scripts first, then an independent check.

The released scripts (src/evaluations) average the F1 and IoU of the change class
over the images. They skip pairs without a mask or without ground truth without
saying so; the independent check counts them, and also gives the pooled F1 (all
pixels of a column together) and the number of images without any true change.
"""
import argparse
import importlib
import json
import os
import sys

import cv2
import numpy as np

import run_table

# F1 of the row "Ours" of Table II (arXiv 2509.11292v2)
PAPER = {
    "changesim": {"align": 0.569, "stride5": 0.557, "stride10": 0.517, "stride15": 0.481, "average": 0.531},
    "pscd": {"align": 0.533, "stride1": 0.454, "stride2": 0.350, "average": 0.446},
    "paslcd": {"stride5": 0.351, "stride10": 0.312, "stride15": 0.291, "average": 0.318},
}


def released(dataset, root, results):
    """Call the released evaluation. Its F1/IoU table, or None if it fails."""
    os.environ.setdefault("TQDM_DISABLE", "1")
    sys.path.insert(0, os.path.join(run_table.SRC, "evaluations"))
    module = importlib.import_module(f"eval_{dataset}")
    csv_path = os.path.join(results, "metrics", f"{dataset}_summary.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    gt = os.path.join(root, "mask") if dataset == "pscd" else root
    run = module.evaluate_all if dataset == "paslcd" else module.evaluate_all_subsets
    run(gt, os.path.join(results, dataset), csv_path)
    with open(csv_path, encoding="utf-8") as f:
        rows = [line.strip().split(",") for line in f][1:]
    return {name: (float(f1), float(iou)) for name, iou, f1 in rows}


def gt_path(pair, folder, dataset, setting, name):
    stride = run_table.SETTINGS[dataset][setting]
    if dataset == "pscd":
        return os.path.join(folder, "mask", name)
    if dataset == "paslcd":
        return os.path.join(folder, f"gt_{stride}", f"{pair['img0']}_vs_{pair['img1']}.png")
    if setting == "align":
        return os.path.join(folder, "change_segmentation", name)
    first = int(os.path.splitext(str(pair["img0"]))[0])
    return os.path.join(folder, "change_segmentation_processed", f"{first}_{first + stride}.png")


def column(dataset, setting, root, results, subset=0, seed=0):
    """Independent NumPy metrics of one column."""
    f1s, ious, counts = [], [], np.zeros(3, dtype=np.int64)
    missing_mask = missing_gt = empty_gt = 0
    for rel, folder, pair in run_table.select(root, dataset, setting, subset, seed):
        name = run_table.mask_name(pair, folder, dataset)
        pred = cv2.imread(os.path.join(results, dataset, setting, rel, name), cv2.IMREAD_GRAYSCALE)
        if pred is None:
            missing_mask += 1
            continue
        gt = cv2.imread(gt_path(pair, folder, dataset, setting, name), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            missing_gt += 1
            continue
        gt = gt > 0
        if dataset == "pscd" and setting != "align":
            # Crops are 57 px apart: these columns are outside the second crop.
            gt[:, : 57 * run_table.SETTINGS[dataset][setting]] = False
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, gt.shape[::-1], interpolation=cv2.INTER_NEAREST)
        pred = pred > 127
        tp, fp, fn = np.sum(pred & gt), np.sum(pred & ~gt), np.sum(~pred & gt)
        counts += (tp, fp, fn)
        empty_gt += not gt.any()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
        ious.append(tp / max(tp + fp + fn, 1))
    tp, fp, fn = counts
    return {"n": len(f1s), "f1": float(np.mean(f1s)) if f1s else float("nan"),
            "se": float(np.std(f1s) / max(len(f1s), 1) ** 0.5) if f1s else float("nan"),
            "iou": float(np.mean(ious)) if ious else float("nan"),
            "pooled_f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "missing_mask": missing_mask, "missing_gt": missing_gt, "empty_gt": int(empty_gt)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=sorted(PAPER), choices=sorted(PAPER))
    ap.add_argument("--data", default="/data")
    ap.add_argument("--results", default="/results")
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--cell-tolerance", type=float, default=0.03)
    ap.add_argument("--average-tolerance", type=float, default=0.02)
    opt = ap.parse_args()
    passed, summary = True, {}
    for dataset in opt.datasets:
        root = os.path.join(opt.data, run_table.FOLDERS[dataset])
        theirs = released(dataset, root, opt.results)
        ours = {s: column(dataset, s, root, opt.results, opt.subset) for s in run_table.SETTINGS[dataset]}
        summary[dataset] = {"released_eval": theirs, "independent": ours}
        for s, m in ours.items():
            paper = PAPER[dataset][s]
            f1 = theirs.get(s, (float("nan"), 0))[0]
            ok = abs(f1 - paper) <= opt.cell_tolerance and m["missing_mask"] == 0
            passed &= ok
            print(f"[eval] {dataset:9s} {s:8s} F1 {f1:.4f} paper {paper:.3f} diff {f1 - paper:+.4f} "
                  f"{'ok' if ok else 'OUT'} | independent: F1 {m['f1']:.4f} (SE {m['se']:.4f}) IoU {m['iou']:.4f} "
                  f"pooled F1 {m['pooled_f1']:.4f} n {m['n']} no mask {m['missing_mask']} "
                  f"no gt {m['missing_gt']} empty gt {m['empty_gt']}")
        f1, iou = theirs.get("average", (float("nan"), float("nan")))
        paper = PAPER[dataset]["average"]
        ok = abs(f1 - paper) <= opt.average_tolerance
        passed &= ok
        print(f"[eval] {dataset:9s} average  F1 {f1:.4f} paper {paper:.3f} diff {f1 - paper:+.4f} "
              f"{'ok' if ok else 'OUT'} | mIoU {iou:.4f}")
    with open(os.path.join(opt.results, "metrics", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"[eval] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
