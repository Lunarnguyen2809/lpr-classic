"""Hiệu chỉnh lệch góc có hệ thống của quad `lines` (cuối kỳ C2a), chỉ trên train-ck.

Quad fit theo mặt nạ xanh nằm TRONG viền trắng của biển, còn góc thật của CCPD tính cả viền, nên quad
dự đoán thấp hơn ~8% mỗi phía theo chiều dọc. Script đo, trong hệ tọa độ chuẩn hóa của quad dự đoán
(TL=(0,0), TR=(1,0), BR=(1,1), BL=(0,1)), vị trí góc thật; trung vị độ lệch là hằng `LINES_OFFSET`
trong src/lpr/rectify.py.
Ứng viên dùng để đo = bbox thật (không phụ thuộc bộ định vị).

Chạy (từ gốc repo):
    PYTHONPATH=src python experiments/calibrate_quad.py --n 1200
In ra giá trị để chép vào `LINES_OFFSET` trong src/lpr/rectify.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

UNIT = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)


def _one(job):
    from lpr.io_utils import read_image
    from lpr.rectify import _lines_quad, order_quad
    from lpr.types import Candidate
    path, bb, gq = job
    img = read_image(path)
    q0 = np.array([[bb[0], bb[1]], [bb[2], bb[1]], [bb[2], bb[3]], [bb[0], bb[3]]], np.float32)
    q = _lines_quad(img, Candidate(bbox=bb, quad=q0, score=0.0, method="edge"))
    if q is None:
        return None
    h = cv2.getPerspectiveTransform(q, UNIT)
    g = order_quad(np.array(gq, np.float32))
    return cv2.perspectiveTransform(g.reshape(-1, 1, 2), h).reshape(4, 2) - UNIT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    a = pd.read_csv("data/annotations_extra.csv").merge(pd.read_csv("data/splits_extra.csv"), on="image_id")
    a = a[(a.split == "train_ck") & (a.n_lines == 1)].sample(args.n, random_state=args.seed)
    jobs = [(r.file, (int(r.x1), int(r.y1), int(r.x2), int(r.y2)),
             [[r.tl_x, r.tl_y], [r.tr_x, r.tr_y], [r.br_x, r.br_y], [r.bl_x, r.bl_y]]) for r in a.itertuples()]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = [r for r in ex.map(_one, jobs, chunksize=8) if r is not None]
    off = np.median(np.stack(res), axis=0)
    print(f"{len(res)}/{len(jobs)} ảnh fit được quad lines")
    print("lines_offset (TL, TR, BR, BL; mỗi góc [du, dv]):", json.dumps(np.round(off, 3).tolist()))


if __name__ == "__main__":
    main()
