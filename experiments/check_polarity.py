# OWNER: B
"""Đo lỗi đoán cực tính của ensure_text_white trên tune (góp ý của thầy cho E5).

ensure_text_white đảo ảnh nhị phân khi hơn nửa số pixel là trắng. Biển CCPD luôn chữ trắng nền xanh nên Otsu
phải cho chữ trắng; lần nào bị đảo là lần đó đoán sai (nền sáng, hoặc viền / thân xe chiếm nhiều).
"ok_no_flip": số biển đọc đúng nếu không bao giờ đảo, là trần của việc sửa bước này trên CCPD.

Ví dụ:
    python experiments/check_polarity.py        # ~40 giây, ghi results/tables/e5_polarity.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from lpr.binarize import binarize_plate
from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.io_utils import read_image, write_csv
from lpr.localize.ranker import localize_ranked
from lpr.ocr import crop_char, normalize_plate
from lpr.pipeline import load_models
from lpr.preprocess import to_gray
from lpr.rectify import quad_from_candidate, warp_plate
from lpr.segment import segment


for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")



def main() -> None:
    cfg = load_config("config/default.yaml")
    models = load_models(cfg)
    size = tuple(cfg["rectify"]["plate_size"])

    def read(gray: np.ndarray, binary: np.ndarray) -> str:
        boxes = segment(binary, "template", cfg)
        text, _ = models["ocr"].predict(np.stack([crop_char(gray, b) for b in boxes]), list(range(len(boxes))))
        return "".join(text)

    rows = []
    for r in load_records(cfg, split="tune"):
        img = read_image(r.path)
        cands = localize_ranked(img, models["localizer"], cfg)
        quads = {"gt": r.quad, "pred": quad_from_candidate(img, cands[0], cfg["rectify"]["quad_method"]) if cands else None}
        for src, q in quads.items():
            row = {"image_id": r.image_id, "subset": r.subset, "crop_source": src, "white_ratio": np.nan,
                   "flipped": False, "ok": False, "ok_no_flip": False}
            if q is not None:
                plate = warp_plate(img, q, size)
                gray, binary = normalize_plate(plate, cfg)
                gray0 = to_gray(plate)              # normalize_plate đảo cả ảnh xám khi đảo cực tính
                raw = binarize_plate(gray0, "otsu", {})
                white = np.count_nonzero(raw) / raw.size
                ok = read(gray, binary) == r.text
                row.update(white_ratio=round(white, 3), flipped=white > 0.5, ok=ok,
                           ok_no_flip=read(gray0, raw) == r.text if white > 0.5 else ok)
            rows.append(row)
    df = pd.DataFrame(rows)
    write_csv(rows, os.path.join(cfg["paths"]["results"], "tables", "e5_polarity.csv"))
    print(df.groupby("crop_source").agg(n=("ok", "size"), flipped=("flipped", "sum"), ok=("ok", "sum"),
                                        ok_no_flip=("ok_no_flip", "sum")).to_string())
    f = df[df["flipped"]]
    print(f.groupby(["crop_source", "subset"]).size().unstack(fill_value=0).to_string())
    print(f[f["crop_source"] == "gt"].to_string(index=False))

if __name__ == "__main__":
    main()
