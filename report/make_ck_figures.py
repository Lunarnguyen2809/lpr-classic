"""Hai hình của báo cáo, vẽ từ tập tune và bốn góc thật:

    ck_template_profile.png  khuôn 7 ô chồng lên profile cột trung bình của 198 biển
    e6_segment.png           ví dụ CCA, projection và khuôn 7 ô bằng bản chốt tách ký tự, nhị phân Otsu

Dùng: PYTHONPATH=src python report/make_ck_figures.py report
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
import run_all  # noqa: E402

from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.io_utils import read_image
from lpr.ocr import normalize_plate
from lpr.preprocess import to_gray
from lpr.rectify import rectify, warp_plate
from lpr.segment import _without_noise


# mỗi nhóm lấy ảnh đầu tiên theo tên (chấm bằng khuôn giữa kỳ, như bảng E6): (CCA đạt, projection đạt) -> số ảnh
E6_GROUPS = {(True, True): 1, (False, True): 1, (True, False): 1, (False, False): 2}
E6_COLS = [("cca", "CCA"), ("projection", "Projection"), ("template", "Khuôn 7 ô (cuối kỳ)")]


def segment_figure(recs: list, cfg: dict, path: Path) -> None:
    """Ví dụ E6: ảnh biển và hộp ký tự của ba cách tách, xanh lá = đủ 7 hộp và khớp khuôn, đỏ = không."""
    ruler = {"cca": run_all._midterm_ruler(cfg), "projection": run_all._midterm_ruler(cfg), "template": cfg}
    left, rows = dict(E6_GROUPS), []
    for r in sorted(recs, key=lambda r: r.image_id):
        gray = to_gray(rectify(read_image(r.path), r.bbox, r.quad, "quad", cfg))
        out = {}
        for m, _ in E6_COLS:
            boxes = run_all._segment_gray(gray, "otsu", m, cfg)
            out[m] = boxes, run_all.count_match(boxes, r.text) and all(run_all.position_hits(boxes, ruler[m]))
        key = (out["cca"][1], out["projection"][1])
        if left[key]:
            left[key] -= 1
            rows.append((list(E6_GROUPS).index(key), r.image_id, gray, out))
        if not any(left.values()):
            break
    rows.sort(key=lambda x: x[:2])
    fig, axes = plt.subplots(len(rows), 4, figsize=(9.6, 1.06 * len(rows) + 0.35), dpi=200)
    for line, (_, image_id, gray, out) in zip(axes, rows):
        line[0].imshow(gray, cmap="gray")
        line[0].set_xlabel(image_id, fontsize=12)
        for ax, (m, _) in zip(line[1:], E6_COLS):
            boxes, ok = out[m]
            binary = run_all.ensure_text_white(run_all.binarize_plate(gray, "otsu", {}))
            if m != "template":                       # đúng ảnh mà từng cách tách nhận, xem run_all._segment_gray
                binary = run_all.clean_binary(binary)
            ax.imshow(binary // 2, cmap="gray", vmin=0, vmax=255)
            color = "#22c55e" if ok else "#ff3b30"
            for b in boxes:
                ax.add_patch(plt.Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, fill=False, ec=color, lw=1.6))
            ax.set_xlabel(f"{len(boxes)} hộp, {'đạt' if ok else 'không đạt'}", fontsize=12)
        for ax in line:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, name in zip(axes[0], ["Ảnh biển"] + [n for _, n in E6_COLS]):
        ax.set_title(name, fontsize=13)
    fig.tight_layout(pad=0.4, h_pad=0.3, w_pad=0.5)
    fig.savefig(path)
    print("E6:", [(i, {m: (len(b), ok) for m, (b, ok) in out.items()}) for _, i, _, out in rows])


def main() -> None:
    rep = Path(sys.argv[1] if len(sys.argv) > 1 else "report")
    cfg = load_config("config/default.yaml")
    tp = cfg["segment"]["template"]
    y0, y1 = tp["y_range_px"]
    recs = load_records(cfg, split="tune")
    prof = np.mean([(_without_noise(normalize_plate(warp_plate(read_image(r.path), r.quad, (220, 70)), cfg)[1])
                     [y0:y1] > 0).mean(0) for r in recs], axis=0)
    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=200)
    half = tp["char_width_px"] / 2
    for i, c in enumerate(tp["centers_px"]):
        ax.axvspan(c - half, c + half, color="#dce8fa", lw=0)
        ax.text(c, 0.72, f"ô {i}", ha="center", va="center", fontsize=8, color="#191919")
    ax.plot(np.arange(220) + 0.5, prof, color="#257de0", lw=1.8)
    ax.set_xlim(0, 220)
    ax.set_ylim(0, 0.77)
    ax.set_xlabel("Cột trên ảnh biển đã nắn (px)", fontsize=9)
    ax.set_ylabel("Tỉ lệ pixel chữ", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(rep / "figures" / "ck_template_profile.png")
    print(f"n={len(recs)}, đỉnh profile {prof.max():.3f}")
    segment_figure(recs, cfg, rep / "figures" / "e6_segment.png")


if __name__ == "__main__":
    main()
