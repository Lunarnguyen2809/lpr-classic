# OWNER: SHARED
"""Thử đổi phương pháp ở bước nhị phân, tách và đọc ký tự trong pipeline cuối kỳ đầy đủ, và thử để máy tự chọn.

Tập đo: tune (198 ảnh), và val = 423 ảnh train-ck để riêng khi huấn luyện OCR (data/chars/chars_val.npz).
KHÔNG dùng test. Bộ xếp hạng định vị có học trên train-ck nên số trên val lạc quan ở khâu định vị;
C và temperature của SVM đọc chữ cũng chọn trên val. Chỉ dùng val để so các cách với nhau.

Các cách so (đều đọc với chọn giả thuyết, ngưỡng từ chối 0.5):
  - cố định một cách: 2 nhị phân × 3 tách với kNN; đọc bằng SVM hoặc so mẫu thay kNN;
  - auto6 / auto3: giữ kết quả có confidence cao nhất trong 6 cách / 3 cách tách với Otsu, cách khác phải hơn
    cách mặc định `pipeline.hypotheses.switch_margin` mới được thay;
  - knn_svm: kNN chọn giả thuyết và cho confidence, SVM đọc lại đúng 7 ô đó;
  - agree: như mặc định nhưng từ chối thêm khi SVM đọc lại ra chuỗi khác;
  - knn_065: như mặc định nhưng ngưỡng từ chối 0.65, để so với agree.
--mask N: chạy thêm N ảnh val (rút ngẫu nhiên theo seed) với biển bị xóa bằng inpaint, để đếm báo nhầm.

Ví dụ:
    python experiments/try_methods.py --split tune
    python experiments/try_methods.py --split val --mask 423
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from math import comb

import cv2
import numpy as np
import pandas as pd

from lpr.config import load_config
from lpr.evaluate import bootstrap_ci
from lpr.io_utils import ensure_dir, read_image
from lpr.ocr import read_plate
from lpr.pipeline import load_models, run_pipeline

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

DEFAULT = "otsu|template|knn"
GRID = [f"{b}|{s}|knn" for s in ("template", "projection", "cca") for b in ("otsu", "adaptive")]
COMBOS = GRID + ["otsu|template|svm", "otsu|template|template"]
REREAD = "đọc lại bằng svm"


def erase_plate(img: np.ndarray, box: tuple) -> np.ndarray:
    """Bản sao `img` có vùng biển (nới 15% ngang, 25% dọc) bị lấp bằng inpaint."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[max(0, int(y1 - .25 * h)):int(y2 + .25 * h), max(0, int(x1 - .15 * w)):int(x2 + .15 * w)] = 255
    return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)


def run_one(job: tuple) -> list[dict]:
    image_id, file, truth, box, masked, config = job
    cv2.setNumThreads(1)
    cfg = load_config(config)
    img = read_image(file)
    if masked:
        img = erase_plate(img, box)
    rows = []
    for combo in COMBOS:
        binarizer, segmenter, ocr = combo.split("|")
        res = run_pipeline(img, cfg, load_models(cfg, ocr=ocr), binarizer=binarizer, segmenter=segmenter)
        ms = res["ms"]
        rows.append({"image_id": image_id, "truth": truth, "masked": masked, "combo": combo, "text": res["text"],
                     "confidence": res["confidence"], "ms_after_loc": sum(ms.values()) - ms["localize"]})
        if combo == DEFAULT:
            text = None
            if res["plate"] is not None:
                text = read_plate(res["plate"], res["boxes"], load_models(cfg, ocr="svm")["ocr"], cfg)["text"]
            rows.append({**rows[-1], "combo": REREAD, "text": text})
    return rows


def auto_pick(text: pd.DataFrame, conf: pd.DataFrame, others: list[str], margin: float):
    """Bắt đầu từ cách mặc định, đổi sang cách khác khi confidence hơn `margin`. Trả (text, confidence)."""
    t, c = text[DEFAULT].copy(), conf[DEFAULT].copy()
    for name in others:
        better = conf[name] > c + margin
        t, c = t.where(~better, text[name]), c.where(~better, conf[name])
    return t, c


def sign_test(up: int, down: int) -> float:
    """p hai phía của kiểm định dấu trên các ảnh đổi kết quả."""
    n = up + down
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(up, down) + 1)) / 2 ** n) if n else 1.0


def summarize(df: pd.DataFrame, margin: float, threshold: float) -> pd.DataFrame:
    """Một dòng mỗi cách: số đọc đúng, đổi so với mặc định, số nhận, số sai mà nhận, báo nhầm trên ảnh xóa biển."""
    def methods(d):
        text = d.pivot(index="image_id", columns="combo", values="text")
        conf = d.pivot(index="image_id", columns="combo", values="confidence").where(text.notna(), -1.0)
        out = {c: (text[c], conf[c]) for c in COMBOS}
        out["auto6"] = auto_pick(text, conf, [c for c in GRID if c != DEFAULT], margin)
        out["auto3"] = auto_pick(text, conf, [c for c in GRID if c != DEFAULT and c.startswith("otsu")], margin)
        out["knn_svm"] = (text[REREAD], conf[DEFAULT])
        out["agree"] = (text[DEFAULT], conf[DEFAULT].where(text[DEFAULT] == text[REREAD], -1.0))
        out["knn_065"] = (text[DEFAULT], conf[DEFAULT].where(conf[DEFAULT] >= 0.65, -1.0))
        return out

    real, erased = df[~df.masked], df[df.masked]
    truth = real.drop_duplicates("image_id").set_index("image_id").truth.sort_index()
    res, fp = methods(real), methods(erased) if len(erased) else {}
    base = res[DEFAULT][0] == truth
    rows = []
    for name, (text, conf) in res.items():
        ok, acc = text == truth, conf >= threshold
        up, down = int((ok & ~base).sum()), int((~ok & base).sum())
        _, lo, hi = bootstrap_ci((ok.astype(float) - base.astype(float)).to_numpy())
        rows.append({"method": name, "n": len(ok), "correct": int(ok.sum()), "plate_acc": ok.mean(), "gained": up,
                     "lost": down, "p_sign": sign_test(up, down), "diff_lo": lo, "diff_hi": hi,
                     "accepted": int(acc.sum()), "accepted_correct": int((ok & acc).sum()),
                     "accepted_wrong": int((~ok & acc).sum()), "precision": (ok & acc).sum() / max(1, acc.sum()),
                     "n_erased": erased.image_id.nunique(),
                     "false_accept": int((fp[name][1] >= threshold).sum()) if fp else None})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--split", choices=("tune", "val"), default="tune")
    ap.add_argument("--mask", type=int, default=0, help="số ảnh val chạy thêm với biển bị xóa")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/tune/try_methods")
    args = ap.parse_args()
    if args.mask and args.split != "val":
        ap.error("--mask chỉ dùng với --split val")

    cfg = load_config(args.config)
    if args.split == "tune":
        splits, ann = pd.read_csv(cfg["paths"]["splits"]), pd.read_csv(cfg["paths"]["annotations"])
        ids = sorted(splits[splits.split == "tune"].image_id)
    else:
        ann = pd.read_csv(cfg["paths"]["annotations_extra"])
        ids = sorted(set(np.load("data/chars/chars_val.npz")["image_id"].tolist()))
    ids = ids[: args.limit or None]
    ann = ann.set_index("image_id")
    erased = np.random.default_rng(cfg["seed"]).choice(ids, min(args.mask, len(ids)), replace=False).tolist()
    jobs = [(i, ann.loc[i, "file"], ann.loc[i, "text"], tuple(ann.loc[i, ["x1", "y1", "x2", "y2"]].astype(float)),
             masked, args.config) for masked, part in ((False, ids), (True, erased)) for i in part]
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame([r for rows in ex.map(run_one, jobs, chunksize=4) for r in rows])
    ensure_dir(args.out)
    df.to_csv(f"{args.out}/{args.split}_per_image.csv", index=False)
    summary = summarize(df, float(cfg["pipeline"]["hypotheses"]["switch_margin"]),
                        float(cfg["ocr"]["reject_threshold"]))
    summary.round(4).to_csv(f"{args.out}/{args.split}_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    ms = df[~df.masked & (df.combo != REREAD)].groupby("combo").ms_after_loc.mean()
    print("\nms/ảnh sau định vị (chạy song song, chỉ so tương đối):")
    print(ms.round(0).to_string(), f"\nauto6: {ms[GRID].sum():.0f}, auto3: {ms[[c for c in GRID if c.startswith('otsu')]].sum():.0f}")


if __name__ == "__main__":
    main()
