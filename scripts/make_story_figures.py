"""Hình cho mạch kể của slide cuối kỳ: một ảnh tune đi qua từng khâu, cách cũ so với cách mới. Ghi vào slides/figures/.

  story_hook.jpg  ảnh xe, hộp giữa kỳ chọn (lưới tản nhiệt, chỉ dính một phần biển)
  story_q1.jpg    giữa kỳ chọn -> mặt nạ xanh -> cuối kỳ chọn
  story_q2.png    bốn góc, biển đã nắn, các mảnh CCA: approxpoly so với lines (cùng ứng viên)
  story_q3.png    hộp ký tự và chuỗi đọc: CCA so với khuôn 7 ô (cùng biển đã nắn)
  story_q4.png    7 ô chữ, ký tự kNN đọc được và xác suất
  story_end.jpg   ảnh xe, hộp cuối kỳ chọn

q2 và q3 đổi đúng một khâu, các khâu trước đó đã là bản cuối kỳ (thứ tự của experiments/ablate_steps.py), nên nhãn là
"cách cũ / cách mới" của khâu đó, không phải cả pipeline giữa kỳ. Hàng "Khuôn 7 ô" của q3 chạy
bản đầy đủ (có chọn giả thuyết), nhưng với ảnh này giả thuyết được chọn vẫn dùng đúng bốn góc của hàng trên. Script dừng nếu ảnh không còn
đúng như lời kể (giữa kỳ định vị sai, CCA đọc sai, cuối kỳ đọc đúng). Chỉ dùng ảnh tune.

Dùng (từ gốc repo, cần data/, models/): PYTHONPATH=src python scripts/make_story_figures.py
"""
from __future__ import annotations

import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.evaluate import iou
from lpr.io_utils import read_image
from lpr.localize.color import blue_mask
from lpr.ocr import crop_char, normalize_plate
from lpr.pipeline import load_models, run_pipeline

IMAGE_ID = "tilt_0016"
OUT = os.path.join("slides", "figures")
VIEW = (0, 290, 720, 770)                  # khung nhìn quanh xe (x1, y1, x2, y2), bỏ người đi bộ phía sau
RED, GREEN = "#d64550", "#1fa463"
INK = "#262a34"
plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "savefig.dpi": 220})


def show(ax, img, view=None):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img, cmap="gray")
    if view:
        ax.set_xlim(view[0], view[2])
        ax.set_ylim(view[3], view[1])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def box(ax, b, color, lw=3.0):
    ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=color, lw=lw))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("đã ghi", os.path.join(OUT, name))


def main() -> None:
    cfg = load_config("config/default.yaml")
    rec = next(r for r in load_records(cfg, "tune") if r.image_id == IMAGE_ID)
    img = read_image(rec.path)

    def run(loc, quad, seg):
        return run_pipeline(img, cfg, load_models(cfg, loc), localizer=loc, quad_method=quad, segmenter=seg)

    mid = run("edge_svm", "approxpoly", "cca")
    loc = run("ranked", "approxpoly", "cca")
    rect = run("ranked", "lines", "cca")
    end = run("ranked", None, "template")
    if not (iou(mid["bbox"], rec.bbox) < 0.5 <= iou(end["bbox"], rec.bbox) and rect["text"] != rec.text
            and (len(loc["boxes"]), len(rect["boxes"])) == (5, 7)
            and end["text"] == rec.text and end["status"] == "ok"
            and np.allclose(rect["quad"], end["quad"]) and loc["bbox"] == rect["bbox"] == end["bbox"]):
        raise SystemExit(f"{IMAGE_ID} không còn đúng như lời kể: {mid['text']} {loc['text']} {rect['text']} {end['text']}")
    ratio = (VIEW[3] - VIEW[1]) / (VIEW[2] - VIEW[0])

    fig, ax = plt.subplots(figsize=(4.6, 4.6 * ratio))
    show(ax, img, VIEW)
    box(ax, mid["bbox"], RED, 4)
    save(fig, "story_hook.jpg")

    color = cfg["localize_color"]
    mask = blue_mask(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), color["h_range"], *color["sv_levels"][0])
    fig, axes = plt.subplots(1, 3, figsize=(11, 11 / 3 * ratio + 0.35))
    for ax, im, t, c in zip(axes, [img, mask, img], ["Giữa kỳ: nhìn cạnh", "Thêm: chỗ nào xanh như biển?", "Cuối kỳ: chọn lại"],
                            [RED, INK, GREEN]):
        show(ax, im, VIEW)
        ax.set_title(t, fontsize=14, color=c, fontweight="bold")
    box(axes[0], mid["bbox"], RED)
    box(axes[2], end["bbox"], GREEN)
    fig.subplots_adjust(wspace=0.04)
    save(fig, "story_q1.jpg")

    x1, y1, x2, y2 = rec.bbox
    zoom = (x1 - 25, y1 - 20, x2 + 25, y2 + 20)
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.1), gridspec_kw={"width_ratios": [1, 1.9]})
    for line, o, c, t in zip(axes, [loc, rect], [RED, GREEN], ["Cách cũ", "Cách mới"]):
        show(line[0], img, zoom)
        line[0].add_patch(plt.Polygon(o["quad"], closed=True, fill=False, ec=c, lw=3))
        line[0].set_ylabel(t, fontsize=15, color=c, fontweight="bold")
        show(line[1], o["plate"])
        for b in o["boxes"]:
            box(line[1], (b.x1, b.y1, b.x2, b.y2), c, 2.4)
        line[1].set_title(f"cắt được {len(o['boxes'])} mảnh", fontsize=14, color=c, fontweight="bold", pad=4)
    fig.subplots_adjust(hspace=0.22, wspace=0.04)
    save(fig, "story_q2.png")

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 4.6))
    for ax, o, c, t in zip(axes, [rect, end], [RED, GREEN], ["Cách cũ", "Khuôn 7 ô"]):
        show(ax, o["plate"])
        for b in o["boxes"]:
            box(ax, (b.x1, b.y1, b.x2, b.y2), c, 2.6)
        ax.set_title(f"{t}: đọc ra {o['text']}", fontsize=16, color=c, fontweight="bold")
    fig.subplots_adjust(hspace=0.3)
    save(fig, "story_q3.png")

    gray, _ = normalize_plate(end["plate"], cfg)
    fig, axes = plt.subplots(1, 7, figsize=(9, 2.9))
    low = int(np.argmin(end["char_probs"]))
    for i, (ax, b, ch, p) in enumerate(zip(axes, end["boxes"], end["text"], end["char_probs"])):
        show(ax, crop_char(gray, b))
        c = RED if i == low else INK
        ax.set_xlabel(f"{ch}\n", fontsize=30, color=c, fontweight="bold")
        ax.text(0.5, -0.62, f"{p * 100:.0f}%", transform=ax.transAxes, ha="center", fontsize=15, color=c)
    save(fig, "story_q4.png")

    fig, ax = plt.subplots(figsize=(4.6, 4.6 * ratio))
    show(ax, img, VIEW)
    box(ax, end["bbox"], GREEN, 4)
    save(fig, "story_end.jpg")
    print("giữa kỳ IoU", round(iou(mid["bbox"], rec.bbox), 2), "| cuối kỳ IoU", round(iou(end["bbox"], rec.bbox), 2),
          "| sai số góc", [round(float(np.linalg.norm(o["quad"] - rec.quad, axis=1).mean()), 1) for o in (loc, rect)],
          "|", rect["text"], "->", end["text"], [round(float(p), 2) for p in end["char_probs"]], end["hypothesis"])


if __name__ == "__main__":
    main()
