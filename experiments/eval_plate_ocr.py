# OWNER: B
"""C3d + C4d: tách ký tự + OCR đầu-cuối trên tune, crop gt và crop pred (định vị CA + quad lines).

Với mỗi ảnh tune × crop_source {gt, pred} × segmenter {cca, projection, template} × constrain {F, T}:
đọc chuỗi biển (read_plate, cần đủ 7 hộp), ghi plate đúng, char acc, confidence. Cuối cùng quét ngưỡng
từ chối trên confidence (C4d): tỉ lệ từ chối và plate acc trên ảnh được nhận. Chỉ tune, không chạm test.

Cần: models/ranker.joblib (experiments/train_ranker.py) và cfg["ocr"]["model_path"] (experiments/train_ocr.py).

Ví dụ:
    python experiments/eval_plate_ocr.py
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

import lpr
from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.evaluate import bootstrap_ci, char_accuracy, iou, plate_correct
from lpr.io_utils import ensure_dir, read_image, timer
from lpr.localize.ranker import localize_ranked
from lpr.ocr import load_model, normalize_plate, read_plate
from lpr.rectify import LINES_OFFSET, quad_from_candidate, warp_plate
from lpr.segment import segment

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

SEGMENTERS = ["cca", "projection", "template"]
THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


# mục config không ảnh hưởng quad dự đoán: đổi chúng thì cache vẫn dùng được
PKG = os.path.dirname(os.path.abspath(lpr.__file__))
QUAD_CODE = ("localize/*.py", "preprocess.py", "rectify.py", "fastmath.py", "evaluate.py", "io_utils.py", "types.py")
NOT_QUAD_KEYS = ("binarize", "segment", "ocr", "pipeline", "evaluate", "demo")


def cache_key(cfg: dict, model_path: str) -> str:
    """Dấu vết của những thứ quyết định quad dự đoán: config liên quan, code định vị / nắn, LINES_OFFSET,
    nội dung ranker.joblib. Sửa bất kỳ dòng nào trong QUAD_CODE (kể cả chú thích) cũng làm cache tính lại."""
    used = {k: v for k, v in cfg.items() if k not in NOT_QUAD_KEYS}
    text = json.dumps([used, np.asarray(LINES_OFFSET).tolist()], sort_keys=True, default=str)
    h = hashlib.md5(text.encode("utf-8"))
    code = [p for pat in QUAD_CODE for p in sorted(glob.glob(os.path.join(PKG, pat)))]
    for path in [*code, model_path]:
        with open(path, "rb") as f:
            h.update(hashlib.md5(f.read()).digest())
    return h.hexdigest()


def pred_quads(cfg: dict, records: list, cache: str) -> dict[str, dict]:
    """Top-1 của localize_ranked + quad (cfg rectify.quad_method) cho từng ảnh; lưu cache npz.

    Cache ghi kèm `cache_key`; config hoặc model đổi thì tính lại.
    """
    model_path = os.path.join(cfg["paths"]["models"], "ranker.joblib")
    key = cache_key(cfg, model_path)
    if os.path.isfile(cache):
        with np.load(cache, allow_pickle=True) as z:
            same = "key" in z and str(z["key"]) == key
            d = z["data"].item() if same else {}
        if same and set(d) >= {r.image_id for r in records}:
            return d
        print(f"cache {cache} {'thiếu ảnh' if same else 'khác config / code / model hiện tại'}, tính lại")
    model = joblib.load(model_path)
    out = {}
    for r in records:
        img = read_image(r.path)
        with timer() as t:
            cands = localize_ranked(img, model, cfg)
            quad = quad_from_candidate(img, cands[0], cfg["rectify"]["quad_method"]) if cands else None
        out[r.image_id] = {"bbox": cands[0].bbox if cands else None, "quad": quad, "ms": t.ms,
                           "score": float(cands[0].score) if cands else float("nan")}
    ensure_dir(os.path.dirname(cache))
    np.savez_compressed(cache, data=np.array(out, dtype=object), key=key)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--cache", default="results/cache/tune_pred_quads.npz")
    ap.add_argument("--out", default="results/tables/c4_plate_tune.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    size = tuple(cfg["rectify"]["plate_size"])
    records = load_records(cfg, split="tune")
    ocr = load_model(cfg["ocr"]["model_path"])
    preds = pred_quads(cfg, records, args.cache)

    rows = []
    for r in records:
        img = read_image(r.path)
        p = preds[r.image_id]
        loc_ok = p["bbox"] is not None and iou(p["bbox"], r.bbox) >= cfg["evaluate"]["iou_threshold"]
        sources = {"gt": r.quad, "pred": p["quad"]}
        for src, quad in sources.items():
            if quad is None:
                plate = None
            else:
                plate = warp_plate(img, quad, size)
                _, binary = normalize_plate(plate, cfg)
            for sg in SEGMENTERS:
                boxes = segment(binary, sg, cfg) if plate is not None else []
                for constrain in (False, True):
                    res = (read_plate(plate, boxes, ocr, cfg, constrain=constrain) if plate is not None
                           else {"text": None, "confidence": 0.0})
                    rows.append({
                        "image_id": r.image_id, "subset": r.subset, "crop_source": src, "segmenter": sg,
                        "constrain": constrain, "loc_ok": loc_ok if src == "pred" else True,
                        "n_boxes": len(boxes), "text": r.text, "pred_text": res["text"],
                        "plate_correct": plate_correct(res["text"], r.text),
                        "char_acc": char_accuracy(res["text"], r.text), "confidence": res["confidence"]})
    df = pd.DataFrame(rows)
    ensure_dir(os.path.dirname(args.out))
    df.to_csv(args.out, index=False)

    def summary(g: pd.DataFrame) -> pd.Series:
        m, lo, hi = bootstrap_ci(g["plate_correct"].astype(float))
        return pd.Series({"plate_acc": m, "ci_lo": lo, "ci_hi": hi, "char_acc": g["char_acc"].mean(),
                          "seven_boxes": (g["n_boxes"] == 7).mean(), "n": len(g)})

    tab = df.groupby(["crop_source", "segmenter", "constrain"]).apply(summary, include_groups=False).round(3)
    print(tab.to_string())
    tab.to_csv(args.out.replace(".csv", "_summary.csv"))
    ms = np.mean([p["ms"] for p in preds.values()])
    print(f"\nđịnh vị tune: R@1 = {np.mean([df[(df.crop_source == 'pred')].groupby('image_id')['loc_ok'].first()]):.3f}, "
          f"{ms:.0f} ms/ảnh")

    best = df[(df.segmenter == "template") & df.constrain]
    print("\nplate acc theo subset (template, có ràng buộc):")
    print(best.pivot_table(index="subset", columns="crop_source", values="plate_correct").round(3).to_string())

    sweep = []
    for src, g in best.groupby("crop_source"):
        for t in THRESHOLDS:
            acc = g[g.confidence >= t]
            sweep.append({"crop_source": src, "threshold": t, "reject_rate": 1 - len(acc) / len(g),
                          "plate_acc_accepted": acc["plate_correct"].mean() if len(acc) else float("nan"),
                          "plate_acc_all": (g["plate_correct"] & (g.confidence >= t)).mean()})
    sw = pd.DataFrame(sweep).round(3)
    sw.to_csv(args.out.replace(".csv", "_reject.csv"), index=False)
    print("\nC4d — quét ngưỡng từ chối (template, có ràng buộc):")
    print(sw.to_string(index=False))


if __name__ == "__main__":
    main()
