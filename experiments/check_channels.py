# OWNER: B
"""C3c: so kênh nhị phân (Otsu gray / S / 255−b, adaptive gray) × bộ tách (cca / projection / template)
trên crop warp quad gt của tune. Chỉ dùng tune (chọn tham số), không chạm test.

Ví dụ:
    python experiments/check_channels.py --split tune --out results/tables/c3c_channels.csv
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np
import pandas as pd

from lpr.binarize import binarize_plate, ensure_text_white
from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.evaluate import count_match, position_hits
from lpr.io_utils import ensure_dir, read_image, write_image
from lpr.rectify import warp_plate
from lpr.segment import fit_template, segment, segment_template
from lpr.visualize import draw_char_boxes

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

CHANNELS = ["gray", "S", "inv_b", "adaptive"]
SEGMENTERS = ["cca", "projection", "template"]


def plate_channel(plate_bgr: np.ndarray, name: str) -> np.ndarray:
    """Ảnh 1 kênh uint8 của biển đã nắn: gray, S (HSV), inv_b (255 − b của Lab)."""
    if name in ("gray", "adaptive"):
        return cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    if name == "S":
        return cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    if name == "inv_b":
        return 255 - cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2LAB)[:, :, 2]
    raise ValueError(name)


def binarize_channel(plate_bgr: np.ndarray, name: str, cfg: dict) -> np.ndarray:
    """Nhị phân theo kênh, ký tự = 255."""
    ch = plate_channel(plate_bgr, name)
    method = "adaptive" if name == "adaptive" else "otsu"
    return ensure_text_white(binarize_plate(ch, method, cfg["binarize"]["adaptive"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--split", default="tune", choices=["tune"])
    ap.add_argument("--out", default="results/tables/c3c_channels.csv")
    ap.add_argument("--overlay", default="results/figures/c3a_template_overlay.png",
                    help="hình chồng hộp template lên 20 crop gt đầu tiên (C3a); '' = bỏ")
    args = ap.parse_args()

    cfg = load_config(args.config)
    size = tuple(cfg["rectify"]["plate_size"])
    rows, tiles = [], []
    for r in load_records(cfg, split=args.split):
        plate = warp_plate(read_image(r.path), r.quad, size)
        if args.overlay and len(tiles) < 20:
            tiles.append(draw_char_boxes(plate, segment_template(binarize_channel(plate, "gray", cfg), cfg)))
        for ch in CHANNELS:
            b = binarize_channel(plate, ch, cfg)
            _, _, fit = fit_template(b, cfg)
            for sg in SEGMENTERS:
                boxes = segment(b, sg, cfg)
                hits = position_hits(boxes, cfg)
                cm = count_match(boxes, r.text)
                rows.append({"image_id": r.image_id, "subset": r.subset, "channel": ch, "segmenter": sg,
                             "n_boxes": len(boxes), "count_match": cm, "pos_hits": sum(hits),
                             "all_correct": cm and all(hits), "fit_score": fit})
    if tiles:
        grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        write_image(args.overlay, grid)
        print(f"hình chồng khuôn: {args.overlay}")
    df = pd.DataFrame(rows)
    ensure_dir("results/tables")
    df.to_csv(args.out, index=False)
    tab = df.groupby(["segmenter", "channel"]).agg(
        all_correct=("all_correct", "mean"), count_match=("count_match", "mean"),
        pos_hits=("pos_hits", "mean"), fit_score=("fit_score", "mean")).round(3)
    print(tab.to_string())
    print("\nall_correct theo subset (projection):")
    print(df[df.segmenter == "projection"].pivot_table(index="subset", columns="channel",
                                                       values="all_correct").round(3).to_string())


if __name__ == "__main__":
    main()
