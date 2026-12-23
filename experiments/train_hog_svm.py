"""Huấn luyện SVM cho localize/hog_svm trên tập tune, lưu model, đo top-1 edge vs edge_svm.

Chạy (từ gốc repo):
    PYTHONPATH=src python experiments/train_hog_svm.py                  # train + CV + lưu models/svm.joblib
    PYTHONPATH=src python experiments/train_hog_svm.py --cv-only        # chỉ kiểm chứng chéo, không ghi đè model
    PYTHONPATH=src python experiments/train_hog_svm.py --eval-splits tune test

Chỉ train trên split tune (SPEC 8.7). `--eval-splits test` chỉ ĐO, không dùng để chỉnh tham số.
CV in hai cách chia: theo patch (cách cũ, patch cùng ảnh có thể ở cả hai phía) và theo ảnh (số để báo cáo). Lặp lại
với --repeats cách chia khác nhau để biết chênh lệch là do rò rỉ hay do may rủi khi chia. Cả hai là F1 của bộ phân
loại PATCH, khác F1 định vị trên ảnh ở E3.
Top-1: ứng viên điểm cao nhất, đúng nếu IoU với bbox thật >= evaluate.iou_threshold.
Để khỏi chạy localize_edge hai lần, script gọi localize_edge một lần rồi score_candidates trên đúng
danh sách đó (tương đương localize_edge_svm).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.evaluate import iou
from lpr.io_utils import read_image
from lpr.localize.edge import localize_edge
from lpr.localize.hog_svm import (
    build_patch_dataset_grouped,
    cross_validate_by_image,
    save_model,
    score_candidates,
    train_svm,
)

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def top1_accuracy(model, cfg: dict, split: str) -> dict:
    thr = cfg["evaluate"]["iou_threshold"]
    n = hit_edge = hit_svm = n_any = 0
    for r in load_records(cfg, split=split):
        img = read_image(r.path)
        cands = localize_edge(img, cfg)
        svm = score_candidates(img, cands, model, cfg)
        n += 1
        n_any += bool(cands)
        hit_edge += bool(cands) and iou(cands[0].bbox, r.bbox) >= thr
        hit_svm += bool(svm) and iou(svm[0].bbox, r.bbox) >= thr
    return {"split": split, "n": n, "with_candidates": n_any,
            "top1_edge": hit_edge / n, "top1_edge_svm": hit_svm / n,
            "hits_edge": hit_edge, "hits_edge_svm": hit_svm}


def repeated_f1(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: dict, repeats: int) -> dict[str, np.ndarray]:
    """F1 patch (trung bình 5 fold) của từng lần chia, seed = cfg["seed"] + 0..repeats-1. Output: {"patch", "image"}."""
    out: dict[str, list[float]] = {"patch": [], "image": []}
    for k in range(repeats):
        seed = int(cfg.get("seed", 42)) + k
        out["patch"].append(train_svm(X, y, {**cfg, "seed": seed})[1]["f1"])
        out["image"].append(cross_validate_by_image(X, y, groups, cfg, seed)["f1"])
    return {k: np.array(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--out", default=None, help="mặc định <paths.models>/svm.joblib")
    ap.add_argument("--eval-splits", nargs="*", default=[], help="vd: tune test")
    ap.add_argument("--cv-only", action="store_true", help="chỉ in kiểm chứng chéo, không lưu model")
    ap.add_argument("--repeats", type=int, default=20, help="số lần chia fold lặp lại; 0 = bỏ")
    args = ap.parse_args()
    if args.cv_only and args.eval_splits:
        ap.error("--cv-only không dùng cùng --eval-splits")

    cfg = load_config(args.config)
    out = args.out or os.path.join(cfg["paths"]["models"], "svm.joblib")
    t0 = time.time()
    records = load_records(cfg, split="tune")
    X, y, groups = build_patch_dataset_grouped(records, cfg)
    print(f"tune: {len(records)} ảnh -> X {X.shape}, dương {int((y == 1).sum())}, âm {int((y == 0).sum())} "
          f"({time.time() - t0:.0f}s)")
    model, cv = train_svm(X, y, cfg)
    for name, r in (("theo patch (cũ)", cv), ("theo ảnh", cross_validate_by_image(X, y, groups, cfg))):
        print(f"CV 5 fold {name}:", json.dumps({k: v for k, v in r.items() if k != "folds"}, ensure_ascii=False))
        for i, f in enumerate(r["folds"]):
            print(f"  fold {i}:", {k: round(v, 4) for k, v in f.items()})
    if args.repeats:
        f1 = repeated_f1(X, y, groups, cfg, args.repeats)
        for k, v in (("patch", f1["patch"]), ("ảnh", f1["image"])):
            print(f"F1 qua {args.repeats} lần chia theo {k}: trung bình {v.mean():.4f}, "
                  f"min {v.min():.4f}, max {v.max():.4f}")
    if args.cv_only:
        return
    save_model(model, out)
    print("đã lưu", out)
    for s in args.eval_splits:
        print("top1", json.dumps(top1_accuracy(model, cfg, s), ensure_ascii=False))


if __name__ == "__main__":
    main()
