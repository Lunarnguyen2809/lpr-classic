"""Hình cho phần cuối kỳ của báo cáo: khuôn 7 ô chồng lên profile cột trung bình (tune, bốn góc thật).

Hình chỉ có số trung bình của 198 biển nên không lộ biển số nào.

Dùng: PYTHONPATH=src python report/make_ck_figures.py report
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.io_utils import read_image
from lpr.ocr import normalize_plate
from lpr.rectify import warp_plate
from lpr.segment import _without_noise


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


if __name__ == "__main__":
    main()
