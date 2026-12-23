# OWNER: B
"""E1 bổ sung: kênh màu tách biển khỏi phần nào của ảnh? (góp ý của thầy, chỉ dùng tune)

E1 gốc so bbox biển với toàn bộ phần còn lại của ảnh. Ở đây dùng tứ giác biển thật và ba loại nền:
    rest   toàn bộ phần ngoài biển
    ring   vành hẹp sát biển (0.25 × chiều cao biển mỗi phía)
    false  các ứng viên sai của localize_edge (top-5, IoU < 0.1 với biển thật): chữ, logo, lưới tản nhiệt...
Kèm chênh lệch b − H theo cặp ảnh (bootstrap) và tỉ lệ pixel S thấp, nơi H không đáng tin.

Ví dụ:
    python experiments/color_regions.py        # ghi results/tables/e1_color_regions.csv, e1_b_vs_h.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from lpr.color_analysis import channel_histograms, quad_mask, region_separability, ring_mask, separability
from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.evaluate import bootstrap_ci, iou
from lpr.io_utils import read_image, write_csv
from lpr.localize.edge import localize_edge
from lpr.preprocess import get_channel


for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

CHANNELS = ["gray", "H", "S", "V", "L", "a", "b"]
LOW_S = 40          # cùng mức S lỏng nhất của localize_color.sv_levels
FALSE_IOU = 0.1


def image_rows(img: np.ndarray, rec, cfg: dict) -> list[dict]:
    """Độ tách từng kênh × loại nền của một ảnh, kèm tỉ lệ pixel S < LOW_S trong vùng nền và trong biển."""
    plate = quad_mask(img.shape, rec.quad)
    false = np.zeros(plate.shape, bool)
    for c in localize_edge(img, cfg):
        if iou(c.bbox, rec.bbox) < FALSE_IOU:
            false |= quad_mask(img.shape, c.quad)
    regions = {"rest": ~plate, "ring": ring_mask(img.shape, rec.quad), "false": false & ~plate}
    ch = {c: get_channel(img, c) for c in CHANNELS}
    old = channel_histograms(img, rec.bbox, CHANNELS)
    base = {"image_id": rec.image_id, "subset": rec.subset}
    rows = [{**base, "background": "bbox_rest", "channel": c, "d": separability(*old[c]),
             "low_s_plate": None, "low_s_background": None} for c in CHANNELS]
    for name, m in regions.items():
        if m.any():
            rows += [{**base, "background": name, "channel": c, "d": region_separability(ch[c], c, plate, m),
                      "low_s_plate": (ch["S"][plate] < LOW_S).mean(),
                      "low_s_background": (ch["S"][m] < LOW_S).mean()} for c in CHANNELS]
    return rows


def main() -> None:
    cfg = load_config("config/default.yaml")
    df = pd.DataFrame([row for r in load_records(cfg, split="tune") for row in image_rows(read_image(r.path), r, cfg)])
    table, pair = [], []
    for bg, g in df.groupby("background", sort=False):
        d = g.pivot(index="image_id", columns="channel", values="d")
        for c in d.mean().sort_values(ascending=False).index:
            table.append({"background": bg, "channel": c, "n": len(d), "mean": round(d[c].mean(), 4),
                          "std": round(d[c].std(), 4)})
        m, lo, hi = bootstrap_ci(d["b"] - d["H"])
        one = g[g["channel"] == "S"]
        pair.append({"background": bg, "n": len(d), "b_minus_H": round(m, 4), "ci_lo": round(lo, 4),
                     "ci_hi": round(hi, 4), "b_wins": int((d["b"] > d["H"]).sum()),
                     "H_wins": int((d["H"] > d["b"]).sum()),
                     "low_s_plate": round(one["low_s_plate"].astype(float).mean(), 4),
                     "low_s_background": round(one["low_s_background"].astype(float).mean(), 4)})
    out = os.path.join(cfg["paths"]["results"], "tables")
    write_csv(table, os.path.join(out, "e1_color_regions.csv"))
    write_csv(pair, os.path.join(out, "e1_b_vs_h.csv"))
    print(pd.DataFrame(table).pivot(index="channel", columns="background", values="mean").to_string())
    print(pd.DataFrame(pair).to_string(index=False))

if __name__ == "__main__":
    main()
