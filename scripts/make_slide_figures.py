"""Sinh hai hình cho slide định vị (chỉ ảnh CCPD), ghi vào slides/figures/.

  loc_steps.png   : Sobel-x -> Otsu -> close -> ứng viên, trên một ảnh test (1x4).
  e2e_success.png : ảnh gốc + hộp dự đoán -> biển nắn 220x70 -> nhị phân -> hộp ký tự.

Dùng đúng hàm trong src/lpr và tham số config/default.yaml (pipeline thật: bilateral, close 21x5
+ 2 kernel phụ, SVM xếp lại top-5, quad approxpoly, Otsu, CCA).

Cách chạy (từ gốc repo, cần data/ccpd_subset, data/annotations.csv, data/splits.csv, models/svm.joblib):
    PYTHONPATH=src python scripts/make_slide_figures.py [--steps-id base_0027] [--e2e-id base_0027]
    --data-dir: thư mục chứa data/ và models/ nếu khác gốc repo (đường dẫn trong config tính từ đó).

Ảnh e2e phải thuộc split test và đúng cả định vị (IoU >= 0.5 với top-1) lẫn tách ký tự
(count_match và đủ 7 vị trí trúng, tức all_correct); script dừng nếu không thỏa.
Hình chỉ cắt dải quanh biển để dễ nhìn, chạy pipeline trên cả ảnh.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from lpr.binarize import binarize_plate, clean_binary, ensure_text_white  # noqa: E402
from lpr.config import load_config  # noqa: E402
from lpr.data.dataset import load_records  # noqa: E402
from lpr.evaluate import count_match, iou, position_hits  # noqa: E402
from lpr.io_utils import read_image  # noqa: E402
from lpr.localize.edge import localize_edge  # noqa: E402
from lpr.localize.hog_svm import load_model, score_candidates  # noqa: E402
from lpr.preprocess import to_gray  # noqa: E402
from lpr.rectify import quad_from_candidate, rectify  # noqa: E402
from lpr.segment import segment  # noqa: E402
from lpr.visualize import draw_char_boxes  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})


def rgb(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im


def band(h, y1, y2, frac=0.28):
    """Dải hàng quanh biển (chỉ để hiển thị)."""
    cy, half = (y1 + y2) / 2, h * frac / 2
    return max(0, int(cy - half)), min(h, int(cy + half))


def fig_steps(rec, cfg, out):
    img = read_image(rec.path)
    cands, dbg = localize_edge(img, cfg, return_debug=True)
    imgs = dbg.images
    scale = imgs["resized"].shape[1] / img.shape[1]
    r0, r1 = band(imgs["resized"].shape[0], rec.bbox[1] * scale, rec.bbox[3] * scale)
    cand_vis = imgs["candidates"].copy()
    lc = cfg["localize"]
    panels = [
        ("1. Sobel-x $|G_x|$", imgs["sobel"], "gray"),
        ("2. Otsu", imgs["otsu"], "gray"),
        (f"3. close {lc['close_kernel'][0]}×{lc['close_kernel'][1]} + open", imgs["morph"], "gray"),
        ("4. Ứng viên (xanh lá)", cand_vis, None),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 2.7))
    for ax, (t, im, cm) in zip(axes, panels):
        ax.imshow(rgb(im[r0:r1]), cmap=cm, vmin=0, vmax=255)
        ax.set_title(t, fontsize=14)
        ax.axis("off")
    plt.tight_layout(pad=0.5)
    fig.savefig(out, dpi=130, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("steps:", rec.image_id, "->", out, f"({len(cands)} candidates after NMS)")


def fig_e2e(rec, cfg, svm, out):
    if not (rec.split == "test" and rec.source == "ccpd"):
        sys.exit(f"{rec.image_id}: e2e image must be a CCPD test-split image")
    img = read_image(rec.path)
    rk = score_candidates(img, localize_edge(img, cfg), svm, cfg)
    t = rk[0]
    ov = iou(t.bbox, rec.bbox)
    quad = quad_from_candidate(img, t, cfg["rectify"]["quad_method"])
    plate = rectify(img, t.bbox, quad, "quad", cfg)
    bm = cfg["binarize"]["method"]
    binary = clean_binary(ensure_text_white(binarize_plate(to_gray(plate), bm, cfg["binarize"].get(bm, {}))))
    boxes = segment(binary, cfg["segment"]["method"], cfg)
    ok_loc = ov >= cfg["evaluate"]["iou_threshold"]
    ok_seg = count_match(boxes, rec.text) and all(position_hits(boxes, cfg))
    if not (ok_loc and ok_seg):
        sys.exit(f"{rec.image_id}: not all_correct (IoU={ov:.2f}, {len(boxes)} boxes)")
    vis = img.copy()
    cv2.polylines(vis, [cv2.convexHull(quad.astype("int32")).reshape(-1, 1, 2)], True, (0, 0, 255), 4)
    x1, y1, x2, y2 = t.bbox
    cv2.rectangle(vis, (x1, y1), (x2 - 1, y2 - 1), (0, 0, 255), 3)
    r0, r1 = band(img.shape[0], y1, y2, frac=0.30)
    fig = plt.figure(figsize=(11, 4.0))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.5, 1], hspace=0.4, wspace=0.03)
    a0 = fig.add_subplot(gs[:, 0])
    a0.imshow(rgb(vis[r0:r1]))
    a0.set_title(f"Ảnh gốc + hộp dự đoán (đỏ), IoU {ov:.2f}", fontsize=14)
    a0.axis("off")
    for i, (tt, im) in enumerate([("Biển nắn 220×70", plate), ("Nhị phân (Otsu)", binary),
                                  (f"Tách ký tự (CCA): {len(boxes)} hộp", draw_char_boxes(plate, boxes))]):
        a = fig.add_subplot(gs[i, 1])
        a.imshow(rgb(im), cmap="gray", vmin=0, vmax=255)
        a.set_title(tt, fontsize=13, pad=3)
        a.axis("off")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("e2e:", rec.image_id, "->", out, f"IoU={ov:.2f}, {len(boxes)} boxes, tilt={rec.meta.get('tilt_h')}/{rec.meta.get('tilt_v')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps-id", default="base_0027")
    ap.add_argument("--e2e-id", default="base_0027")
    ap.add_argument("--data-dir", default=REPO)
    ap.add_argument("--out-dir", default=os.path.join(REPO, "slides", "figures"))
    a = ap.parse_args()
    # Đổi sang tuyệt đối trước khi chdir(data-dir), nếu không đường dẫn tương đối lệch chỗ.
    a.data_dir = os.path.abspath(a.data_dir)
    a.out_dir = os.path.abspath(a.out_dir)
    cfg = load_config(os.path.join(REPO, "config", "default.yaml"))
    os.chdir(a.data_dir)
    recs = {r.image_id: r for r in load_records(cfg, subsets=["base", "tilt", "blur", "db", "challenge"])}
    svm = load_model(os.path.join(cfg["paths"]["models"], "svm.joblib"))
    for i in (a.steps_id, a.e2e_id):
        if i not in recs:
            sys.exit(f"image id not found: {i}")
    os.makedirs(a.out_dir, exist_ok=True)
    fig_steps(recs[a.steps_id], cfg, os.path.join(a.out_dir, "loc_steps.png"))
    fig_e2e(recs[a.e2e_id], cfg, svm, os.path.join(a.out_dir, "e2e_success.png"))


if __name__ == "__main__":
    main()
