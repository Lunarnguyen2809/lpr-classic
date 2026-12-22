"""Huấn luyện bộ xếp hạng ứng viên (localize/ranker.py) trên train-ck, đo trên tune (cuối kỳ C1b).

Chạy (từ gốc repo):
    PYTHONPATH=src python experiments/train_ranker.py                 # dựng cache + CV + train + lưu model
    PYTHONPATH=src python experiments/train_ranker.py --models linear rbf

Bước 1 (chậm, song song): với mỗi ảnh train-ck và tune, chạy localize_edge_color, gán nhãn ứng viên
(IoU bbox ≥ 0.5 → 1, < 0.3 → 0, ở giữa bỏ); cache thêm bbox thật (không dùng để fit); lưu cache .npz ở
results/cache/ranker_<split>.npz để chạy lại nhanh.
Bước 2: CV GroupKFold(5) theo ảnh trên train-ck, chỉ số = R@1 (ứng viên điểm cao nhất trúng) và R@5,
tính trên ứng viên của pipeline (không tính mẫu bbox thật thêm vào).
Bước 3: fit trên toàn train-ck, đo R@1/R@5 trên tune (split giữa kỳ, chưa dùng để train), lưu
models/ranker.joblib. Test (test-gk, test-ck) KHÔNG chạy ở đây.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.evaluate import iou
from lpr.io_utils import ensure_dir, read_image
from lpr.localize.color import localize_edge_color
from lpr.localize.ranker import candidate_vectors

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

POS_IOU, NEG_IOU = 0.5, 0.3


def _records(cfg: dict, split: str) -> list[tuple[str, str, str, tuple]]:
    """(image_id, subset, path, bbox) cho 'tune' (giữa kỳ) hoặc 'train_ck'."""
    if split == "tune":
        return [(r.image_id, r.subset, r.path, r.bbox) for r in load_records(cfg, "tune") if r.source == "ccpd"]
    a = pd.read_csv("data/annotations_extra.csv").merge(pd.read_csv("data/splits_extra.csv"), on="image_id")
    a = a[(a.split == split) & (a.n_lines == 1)]
    return [(r.image_id, r.subset, r.file, (int(r.x1), int(r.y1), int(r.x2), int(r.y2))) for r in a.itertuples()]


def _one(args):
    """Ứng viên + nhãn của một ảnh. Output dict mảng (để gom)."""
    iid, sub, path, gt, cfg = args
    from lpr.types import Candidate
    img = read_image(path)
    cands = localize_edge_color(img, cfg)
    kept, X = candidate_vectors(img, cands, cfg)
    ious = np.array([iou(c.bbox, gt) for c in kept], np.float32)
    # bbox thật làm mẫu dương bổ sung (đặc trưng nguồn: như ứng viên cạnh, heuristic 0.5)
    gq = np.array([[gt[0], gt[1]], [gt[2], gt[1]], [gt[2], gt[3]], [gt[0], gt[3]]], np.float32)
    gk, gX = candidate_vectors(img, [Candidate(bbox=gt, quad=gq, score=0.5, method="edge")], cfg)
    return {"id": iid, "subset": sub, "X": X, "iou": ious, "gX": gX}


def build_cache(cfg: dict, split: str, path: str, workers: int) -> dict:
    recs = _records(cfg, split)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_one, [(*r, cfg) for r in recs], chunksize=8))
    X, IOU, IMG, ISGT, SUB = [], [], [], [], []
    for i, r in enumerate(res):
        for x, v in zip(r["X"], r["iou"]):
            X.append(x); IOU.append(v); IMG.append(i); ISGT.append(False); SUB.append(r["subset"])
        for x in r["gX"]:
            X.append(x); IOU.append(1.0); IMG.append(i); ISGT.append(True); SUB.append(r["subset"])
    data = {"X": np.stack(X).astype(np.float32), "iou": np.array(IOU, np.float32), "img": np.array(IMG),
            "is_gt": np.array(ISGT), "subset": np.array(SUB), "ids": np.array([r["id"] for r in res]),
            "img_subset": np.array([r["subset"] for r in res])}
    np.savez_compressed(path, **data)
    print(f"cache {split}: {len(recs)} ảnh, {len(X)} mẫu, {time.time() - t0:.0f}s -> {path}")
    return data


def load_or_build(cfg: dict, split: str, workers: int, rebuild: bool) -> dict:
    path = os.path.join(ensure_dir(os.path.join(cfg["paths"]["results"], "cache")), f"ranker_{split}.npz")
    if os.path.isfile(path) and not rebuild:
        return dict(np.load(path, allow_pickle=False))
    return build_cache(cfg, split, path, workers)


def make_model(kind: str, C: float, seed: int):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, LinearSVC
    if kind == "linear":
        return make_pipeline(StandardScaler(), LinearSVC(C=C, class_weight="balanced", random_state=seed, max_iter=20000))
    if kind == "rbf":
        return make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced"))
    raise ValueError(kind)


def train_mask(d: dict) -> np.ndarray:
    """Mẫu dùng để fit: ứng viên pipeline, bỏ vùng IoU lưng chừng [NEG_IOU, POS_IOU).

    Không dùng mẫu bbox thật: đặc trưng nguồn của nó (heuristic 0.5, is_color 0) là giả, model sẽ học lối tắt.
    Mẫu bbox thật vẫn nằm trong cache để dùng sau (vd. HOG thuần).
    """
    return ((d["iou"] >= POS_IOU) | (d["iou"] < NEG_IOU)) & ~d["is_gt"]


def recall_at(d: dict, scores: np.ndarray, rows: np.ndarray | None = None, k_list=(1, 5)) -> dict:
    """R@k theo ảnh trên ứng viên pipeline (không tính mẫu bbox thật). rows: chỉ số ảnh cần tính."""
    imgs = np.arange(len(d["ids"])) if rows is None else rows
    cand = ~d["is_gt"]
    out = {f"R@{k}": 0 for k in k_list}
    per_sub: dict[str, list[int]] = {}
    for i in imgs:
        m = cand & (d["img"] == i)
        hit_sorted = (d["iou"][m] >= POS_IOU)[np.argsort(-scores[m], kind="stable")]
        sub = str(d["img_subset"][i])
        ps = per_sub.setdefault(sub, [0, 0])
        ps[0] += 1
        for k in k_list:
            h = bool(hit_sorted[:k].any())
            out[f"R@{k}"] += h
            if k == 1:
                ps[1] += h
    n = len(imgs)
    res = {k: v / n for k, v in out.items()}
    res["n"] = n
    res["R@1_by_subset"] = {s: round(h / c, 3) for s, (c, h) in sorted(per_sub.items())}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--models", nargs="+", default=["linear"], help="linear | rbf (kiểu:C, vd linear:0.1)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--save", default=None, help="kiểu model lưu ra models/ranker.joblib (mặc định: R@1 CV cao nhất)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    tr = load_or_build(cfg, "train_ck", args.workers, args.rebuild)
    tu = load_or_build(cfg, "tune", args.workers, args.rebuild)
    heur = lambda d: d["X"][:, -1]  # noqa: E731  cột cuối = điểm heuristic
    print("heuristic  train-ck:", json.dumps(recall_at(tr, heur(tr)), ensure_ascii=False))
    print("heuristic  tune    :", json.dumps(recall_at(tu, heur(tu)), ensure_ascii=False))

    from sklearn.model_selection import GroupKFold
    best = None
    for spec in args.models:
        kind, _, c = spec.partition(":")
        C = float(c) if c else (0.1 if kind == "linear" else 1.0)
        t0 = time.time()
        cv_scores = np.zeros(len(tr["iou"]), np.float32)
        for f_tr, f_te in GroupKFold(n_splits=5).split(tr["X"], groups=tr["img"]):
            fit = f_tr[train_mask(tr)[f_tr]]
            m = make_model(kind, C, seed).fit(tr["X"][fit], (tr["iou"][fit] >= POS_IOU).astype(int))
            cv_scores[f_te] = m.decision_function(tr["X"][f_te])
        cv = recall_at(tr, cv_scores)
        mask = train_mask(tr)
        model = make_model(kind, C, seed).fit(tr["X"][mask], (tr["iou"][mask] >= POS_IOU).astype(int))
        tune = recall_at(tu, model.decision_function(tu["X"]))
        print(f"{kind} C={C}  ({time.time() - t0:.0f}s)\n  CV train-ck: {json.dumps(cv, ensure_ascii=False)}"
              f"\n  tune      : {json.dumps(tune, ensure_ascii=False)}")
        if args.save in (None, spec) and (best is None or cv["R@1"] > best[0]):
            best = (cv["R@1"], spec, model)
    if best:
        out = os.path.join(cfg["paths"]["models"], "ranker.joblib")
        joblib.dump(best[2], out)
        print(f"đã lưu {best[1]} -> {out}")


if __name__ == "__main__":
    main()
