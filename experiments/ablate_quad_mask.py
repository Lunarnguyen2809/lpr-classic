# OWNER: B
"""Đo riêng tác dụng của kênh b (E1) ở bước tìm bốn góc: cùng cách nắn `lines`, chỉ đổi mặt nạ biển.

Mặt nạ: ngưỡng HSV cố định (hsv) hoặc Otsu trên 255 − b giao dải H rộng (otsu_b, đang dùng); kèm approxpoly
(giữa kỳ) để đối chiếu. Mỗi ảnh một giả thuyết: ứng viên top-1 → bốn góc → khuôn 7 ô → kNN. Chỉ dùng tune.
Độ bù viền LINES_OFFSET được hiệu chỉnh cho otsu_b, nên đo cả khi tắt độ bù để phép so không thiên vị.
Sai số góc tính trên ảnh top-1 đúng (IoU ≥ 0.5); plate acc tính trên mọi ảnh.

Ví dụ:
    python experiments/ablate_quad_mask.py        # ~40 giây, ghi results/tables/quad_mask_tune.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import lpr.rectify as rectify
from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.evaluate import bootstrap_ci, iou
from lpr.io_utils import read_image, write_csv
from lpr.localize.ranker import localize_ranked
from lpr.ocr import normalize_plate, read_plate
from lpr.pipeline import load_models
from lpr.segment import segment

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

# tên → (cách nắn, mặt nạ, có bù viền)
VARIANTS = {"approxpoly": ("approxpoly", "otsu_b", True), "lines_hsv": ("lines", "hsv", True),
            "lines_otsu_b": ("lines", "otsu_b", True), "lines_hsv_no_offset": ("lines", "hsv", False),
            "lines_otsu_b_no_offset": ("lines", "otsu_b", False)}


def main() -> None:
    cfg = load_config("config/default.yaml")
    models = load_models(cfg)
    size = tuple(cfg["rectify"]["plate_size"])
    mask0, offset0 = rectify.LINES_MASK, rectify.LINES_OFFSET
    rows = []
    try:
        for r in load_records(cfg, split="tune"):
            img = read_image(r.path)
            cands = localize_ranked(img, models["localizer"], cfg)
            for name, (method, mask, bu) in VARIANTS.items():
                row = {"image_id": r.image_id, "subset": r.subset, "variant": name, "loc_ok": False,
                       "fit_ok": False, "corner_error": np.nan, "plate_ok": False}
                if cands:
                    rectify.LINES_MASK, rectify.LINES_OFFSET = mask, offset0 if bu else offset0 * 0
                    quad = rectify.quad_from_candidate(img, cands[0], method)
                    plate = rectify.warp_plate(img, quad, size)
                    boxes = segment(normalize_plate(plate, cfg)[1], "template", cfg)
                    row.update(loc_ok=iou(cands[0].bbox, r.bbox) >= cfg["evaluate"]["iou_threshold"],
                               fit_ok=method == "lines" and rectify._lines_quad(img, cands[0]) is not None,
                               corner_error=rectify.corner_error(quad, r.quad),
                               plate_ok=read_plate(plate, boxes, models["ocr"], cfg)["text"] == r.text)
                rows.append(row)
    finally:
        rectify.LINES_MASK, rectify.LINES_OFFSET = mask0, offset0
    df = pd.DataFrame(rows)
    table = []
    for name in VARIANTS:
        g = df[df["variant"] == name]
        t = g[g["loc_ok"]]
        acc, lo, hi = bootstrap_ci(g["plate_ok"].astype(float))
        table.append({"variant": name, "n": len(g), "n_loc_ok": len(t), "fit_ok": round(t["fit_ok"].mean(), 4) if VARIANTS[name][0] == "lines" else None,
                      "corner_median": round(t["corner_error"].median(), 2), "n_plate_ok": int(g["plate_ok"].sum()),
                      "plate_acc": round(acc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
    write_csv(table, os.path.join(cfg["paths"]["results"], "tables", "quad_mask_tune.csv"))
    print(pd.DataFrame(table).to_string(index=False))


if __name__ == "__main__":
    main()
