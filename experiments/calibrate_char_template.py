# OWNER: A
"""E7 (cuối kỳ): đo lại thước chấm tách ký tự `segment.char_template_mm` trên crop gt train-ck.

Painpoint: `position_hits` chấm theo khuôn mm giữa kỳ, khuôn này lệch phải 2.5–5 px so với chữ thật trên crop
warp quad gt (notes.md: kiểm 5 biển giữa kỳ, C3a), nên ô bên phải bị chấm trượt dù hộp nằm đúng chữ.

Cách đo: mỗi ảnh train-ck → warp quad gt về plate_size → Otsu gray (normalize_plate) → bỏ viền / ốc
(`segment._without_noise`) → tỉ lệ pixel chữ theo cột trong dải hàng chữ. Lấy trung bình trên mọi ảnh,
tìm các dải cột > ngưỡng × đỉnh, bỏ dải hẹp (dấu chấm giữa ký tự 2 và 3), tâm ô = điểm giữa dải.
Điểm giữa dải (không phải trọng tâm khối mực) vì `position_hits` so khoảng hộp, mà chữ Hán dồn mực sang trái.
Ngưỡng 0.2 dính các dải liền nhau; 0.3–0.5 cho 7 dải, tâm lệch nhau ≤ 0.5 px → dùng 0.4.
Dải chạm mép ảnh ở ngưỡng thấp nhất 0.3 (chữ Hán ô 0 hay sát mép trái crop gt: profile ở cột 0 còn 0.22)
bị cắt cụt nên điểm giữa lệch vào trong; ô đó không đo được, giữ tâm khuôn giữa kỳ.
Độ rộng ô giữ 45 mm theo chuẩn biển (khớp độ rộng hộp gán tay ~23 px); chỉ dời tâm.
Dùng train-ck chứ không dùng tune: `segment.template` (C3a) đo trên tune, đo thước trên tập khác để thước
không bị "đo theo" bộ tách template.

Ba phần in ra:
  1. Tâm đo được (px, mm) theo từng ngưỡng, và khuôn mm đề xuất.
  2. Kiểm (không chỉnh gì) với 30 biển gán tay hộp ký tự: thước đúng thì hộp gán tay phải trúng gần hết.
  3. Trước / sau trên tune (crop gt, Otsu gray): cca / projection / template chấm bằng khuôn giữa kỳ
     (`char_template_mm_gk`) và khuôn hiện tại (`char_template_mm`) → results/tables/e7_ruler_tune.csv.

Ví dụ:
    python experiments/calibrate_char_template.py
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd

from lpr.config import load_config
from lpr.data.dataset import load_char_labels, load_records
from lpr.evaluate import PLATE_WIDTH_MM, count_match, position_hits
from lpr.io_utils import ensure_dir, read_image
from lpr.ocr import normalize_plate
from lpr.rectify import warp_plate
from lpr.segment import _without_noise, segment

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

CHAR_W_MM = 45.0
THRESHOLDS = (0.3, 0.4, 0.5)
THRESHOLD = 0.4
MIN_RUN_PX = 6          # dải hẹp hơn là dấu chấm / nhiễu
SEGMENTERS = ["cca", "projection", "template"]


def mean_profile(records: list, cfg: dict) -> tuple[np.ndarray, int]:
    """Trung bình tỉ lệ pixel chữ theo cột (dải hàng chữ segment.template.y_range_px) trên crop gt."""
    size = tuple(cfg["rectify"]["plate_size"])
    y0, y1 = cfg["segment"]["template"]["y_range_px"]
    acc, n = np.zeros(size[0]), 0
    for r in records:
        if not os.path.isfile(r.path):
            continue
        _, binary = normalize_plate(warp_plate(read_image(r.path), r.quad, size), cfg)
        acc += np.count_nonzero(_without_noise(binary)[y0:y1], axis=0) / (y1 - y0)
        n += 1
    return acc / max(n, 1), n


def runs_from_profile(prof: np.ndarray, thr: float) -> list[tuple[int, int]]:
    """Các dải cột [a, b) có profile > thr × đỉnh, rộng ≥ MIN_RUN_PX, trái → phải."""
    on = prof > thr * prof.max()
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= MIN_RUN_PX]


def proposed_centers(runs: list[tuple[int, int]], low_runs: list[tuple[int, int]], width: int,
                     gk_px: list[float]) -> tuple[list[float], list[int]]:
    """Tâm đề xuất từng ô = điểm giữa dải `runs`; ô mà dải ở ngưỡng thấp `low_runs` chạm mép ảnh (cụt)
    thì giữ tâm khuôn giữa kỳ. Output: (tâm px, chỉ số ô giữ khuôn cũ)."""
    clipped = [i for i, (a, b) in enumerate(low_runs) if a == 0 or b == width]
    return [g if i in clipped else (a + b) / 2 for i, ((a, b), g) in enumerate(zip(runs, gk_px))], clipped


def template_mm(centers_px: list[float], cfg: dict) -> list[list[float]]:
    """Tâm px → 7 khoảng mm rộng CHAR_W_MM, làm tròn 0.5 mm."""
    mm_per_px = PLATE_WIDTH_MM / cfg["rectify"]["plate_size"][0]
    return [[round((c * mm_per_px - CHAR_W_MM / 2) * 2) / 2, round((c * mm_per_px + CHAR_W_MM / 2) * 2) / 2]
            for c in centers_px]


def with_ruler(cfg: dict, key: str) -> dict:
    c = copy.deepcopy(cfg)
    c["segment"]["char_template_mm"] = cfg["segment"][key]
    return c


def check_hand_labels(cfg: dict) -> pd.DataFrame:
    """Hộp gán tay (30 biển) trúng bao nhiêu ô theo từng thước; lệch tâm TB hộp − khuôn (px)."""
    labels = load_char_labels(cfg)
    rows = []
    for key in ("char_template_mm_gk", "char_template_mm"):
        c = with_ruler(cfg, key)
        scale = cfg["rectify"]["plate_size"][0] / PLATE_WIDTH_MM
        tc = [(lo + hi) / 2 * scale for lo, hi in c["segment"]["char_template_mm"]]
        for image_id, boxes in labels.items():
            if len(boxes) != 7:
                continue
            hits = position_hits(boxes, c)
            for i, b in enumerate(sorted(boxes, key=lambda b: b.x1)):
                rows.append({"ruler": key, "image_id": image_id, "pos": i, "hit": hits[i],
                             "offset_px": (b.x1 + b.x2) / 2 - tc[i]})
    return pd.DataFrame(rows)


def compare_on_tune(cfg: dict) -> pd.DataFrame:
    size = tuple(cfg["rectify"]["plate_size"])
    rulers = {k: with_ruler(cfg, k) for k in ("char_template_mm_gk", "char_template_mm")}
    rows = []
    for r in load_records(cfg, split="tune"):
        _, binary = normalize_plate(warp_plate(read_image(r.path), r.quad, size), cfg)
        for sg in SEGMENTERS:
            boxes = segment(binary, sg, cfg)
            cm = count_match(boxes, r.text)
            for key, c in rulers.items():
                hits = position_hits(boxes, c)
                rows.append({"image_id": r.image_id, "subset": r.subset, "segmenter": sg, "ruler": key,
                             "n_boxes": len(boxes), "count_match": cm, "pos_hits": sum(hits),
                             "all_correct": cm and all(hits), **{f"hit{i}": h for i, h in enumerate(hits)}})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--out", default="results/tables/e7_ruler_tune.csv")
    ap.add_argument("--skip-measure", action="store_true", help="bỏ phần 1 (đo trên train-ck, ~1–2 phút)")
    args = ap.parse_args()
    cfg = load_config(args.config)

    if not args.skip_measure:
        prof, n = mean_profile(load_records(cfg, split="train_ck"), cfg)
        print(f"1. Đo trên crop gt train-ck: {n} ảnh")
        for thr in THRESHOLDS:
            runs = runs_from_profile(prof, thr)
            print(f"   ngưỡng {thr}: {len(runs)} dải {runs}, tâm px = {[(a + b) / 2 for a, b in runs]}")
        runs = runs_from_profile(prof, THRESHOLD)
        low_runs = runs_from_profile(prof, THRESHOLDS[0])
        if len(runs) == 7 and len(low_runs) == 7:
            gk = [(lo + hi) / 2 * cfg["rectify"]["plate_size"][0] / PLATE_WIDTH_MM
                  for lo, hi in cfg["segment"]["char_template_mm_gk"]]
            cs, clipped = proposed_centers(runs, low_runs, len(prof), gk)
            print(f"   lệch so khuôn giữa kỳ (px): {[round(a - b, 1) for a, b in zip(cs, gk)]}"
                  f" (ô chạm mép, giữ khuôn cũ: {clipped})")
            print(f"   char_template_mm đề xuất: {template_mm(cs, cfg)}")
        else:
            print(f"   ⚠ không ra đúng 7 dải ở ngưỡng {THRESHOLDS[0]} / {THRESHOLD}, không đề xuất khuôn")

    hl = check_hand_labels(cfg)
    print(f"\n2. Kiểm với hộp gán tay ({hl.image_id.nunique()} biển, chỉ kiểm, không chỉnh thước):")
    print(hl.pivot_table(index="pos", columns="ruler", values=["hit", "offset_px"]).round(2).to_string())
    print(hl.groupby("ruler").agg(hit=("hit", "mean"), abs_offset=("offset_px", lambda s: s.abs().mean()))
          .round(3).to_string())

    df = compare_on_tune(cfg)
    ensure_dir(os.path.dirname(args.out))
    df.to_csv(args.out, index=False)
    print("\n3. Tune, crop gt, Otsu gray — tỉ lệ đúng 7/7 (count_match và 7 position_hits):")
    tab = df.pivot_table(index="segmenter", columns="ruler", values=["all_correct", "pos_hits"]).round(3)
    print(tab.to_string())
    print("\n   tỉ lệ trúng theo ô (template):")
    print(df[df.segmenter == "template"].groupby("ruler")[[f"hit{i}" for i in range(7)]].mean().round(3)
          .to_string())


if __name__ == "__main__":
    main()
