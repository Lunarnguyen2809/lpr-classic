"""Bốn hình của báo cáo cho góp ý 6 của thầy (issue #69), ghi vào <report>/figures/:

    morph_steps.png  cạnh -> đóng 21×5 -> mở 3×3 -> vùng còn lại sau lọc, một biển nghiêng và một biển nhỏ (tune)
    morph_open.png   phép mở 2×2 trên ảnh chữ và 3×3 trên ảnh cạnh, tô đỏ phần bị xóa (tune)
    blur_0013.png    đủ 7 hộp nhưng chỉ một vị trí khớp khuôn (test giữa kỳ, đúng cấu hình giữa kỳ đã báo cáo)
    e8_cases.jpg     năm ca tiêu biểu của E8 (ảnh VN thuộc e8.figure_sources)

Hình vẽ đúng khổ in (rộng 6.5 inch) nên cỡ chữ trong code là cỡ chữ trên giấy khi chèn width=\\textwidth.

Dùng (cần data/, models/svm.joblib): PYTHONPATH=src python report/make_step_figures.py report
Thêm --stats để in số đếm trên tune dùng trong lời văn (tác dụng của từng phép mở).
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
import run_all  # noqa: E402

from lpr.config import load_config
from lpr.data.dataset import load_records, load_vn_records
from lpr.evaluate import count_match, iou, position_hits, template_intervals
from lpr.io_utils import read_image
from lpr.localize.edge import (binarize_edges, candidate_features, extract_regions, filter_candidates, localize_edge,
                               morph_plate_regions, sobel_x_map)
from lpr.localize.hog_svm import score_candidates
from lpr.preprocess import preprocess, to_gray
from lpr.rectify import quad_from_candidate, rectify
from lpr.segment import segment

W = 6.5                                    # inch, bằng \textwidth của main.tex (16.5 cm)
GREEN, RED, YELLOW, BLUE = "#22c55e", "#ff3b30", "#facc15", "#38bdf8"
FS = 9

# ảnh -> các mũi tên (cột, đầu mũi tên, đuôi mũi tên); tọa độ theo ảnh rộng 800 px
STEP_CASES = {"tilt_0019": [(2, (222, 684), (320, 640)), (3, (222, 684), (320, 640))],          # nền dính vào biển
              "challenge_0019": [(1, (392, 598), (392, 530)), (2, (392, 598), (392, 530))]}     # khe giữa hai mảnh chữ
OPEN_PLATES = ["base_0222", "base_0131"]   # một ca phép mở 2×2 cứu được, một ca nó làm hỏng (CCA)
OPEN_EDGES = [("base_0063", (21, 5)), ("blur_0012", (33, 7))]   # tương tự với mở 3×3, kèm kernel đóng có thay đổi
E8_IDS = ["vn_0075", "vn_0092", "vn_0109", "vn_0049", "vn_0079"]


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def clean_axes(axes):
    for ax in np.ravel(axes):
        ax.set_xticks([])
        ax.set_yticks([])


def edge_steps(rec, cfg, close=None) -> dict:
    """Các ảnh trung gian của localize_edge với một kernel đóng (mặc định kernel chính), trên ảnh rộng 800 px."""
    lc = cfg["localize"]
    close = tuple(close or lc["close_kernel"])
    gray, scale, _ = preprocess(read_image(rec.path), cfg)
    edge = binarize_edges(sobel_x_map(gray, lc["sobel_ksize"]))
    close_se = cv2.getStructuringElement(cv2.MORPH_RECT, close)
    closed = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, close_se)
    opened = morph_plate_regions(edge, close, tuple(lc["open_kernel"]))
    return {"gray": gray, "edge": edge, "closed": closed, "opened": opened, "quad": rec.quad * scale,
            "bbox": tuple(int(v * scale) for v in rec.bbox),
            "cands": filter_candidates(extract_regions(opened), gray.shape[:2], edge, opened, cfg),
            "cands_closed": filter_candidates(extract_regions(closed), gray.shape[:2], edge, closed, cfg)}


def best_iou(cands, gt) -> float:
    return max((iou(c.bbox, gt) for c in cands), default=0.0)


def window(quad, shape, margin=0.5, ratio=0.56):
    """Khung nhìn quanh biển: (x1, y1, x2, y2), cao = ratio × rộng."""
    (x1, y1), (x2, y2) = quad.min(0), quad.max(0)
    m = (x2 - x1) * margin
    a, b = max(0, int(x1 - m)), min(shape[1], int(x2 + m))
    c, h = (y1 + y2) / 2, (b - a) * ratio / 2
    return a, max(0, int(c - h)), b, min(shape[0], int(c + h))


def outline(ax, quad, color, lw=1.2, ls="-"):
    ax.add_patch(plt.Polygon(quad, closed=True, fill=False, ec=color, lw=lw, ls=ls))


def plate_region(s: dict, cfg: dict):
    """Vùng của mặt nạ sau mở phủ biển nhiều nhất: (mặt nạ vùng, minAreaRect, đặc trưng, các ngưỡng bị vi phạm)."""
    lc = cfg["localize"]
    inside = np.zeros_like(s["opened"])
    cv2.fillPoly(inside, [np.round(s["quad"]).astype(np.int32)], 1)
    _, lab = cv2.connectedComponents(s["opened"])
    k = np.bincount(lab[(inside > 0) & (lab > 0)]).argmax()
    region = (lab == k).astype(np.uint8)
    cs, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rect = cv2.minAreaRect(max(cs, key=cv2.contourArea))
    f = candidate_features(rect, s["gray"].shape[:2], s["edge"], s["opened"])
    bad = [k for k, ok in {
        "aspect": lc["aspect_range"][0] <= f["aspect"] <= lc["aspect_range"][1],
        "area_ratio": lc["area_ratio_range"][0] <= f["area_ratio"] <= lc["area_ratio_range"][1],
        "fill_ratio": f["fill_ratio"] >= lc["min_fill_ratio"],
        "edge_density": f["edge_density"] >= lc["min_edge_density"],
        "angle": abs(f["angle"]) <= lc["max_angle"]}.items() if not ok]
    return region, rect, f, bad


def steps_figure(recs: dict, cfg: dict, path: Path) -> None:
    cols = ["Ảnh xám", "Cạnh (Sobel, Otsu)", "Sau đóng 21×5", "Sau mở 3×3", "Sau bộ lọc"]
    fig, axes = plt.subplots(len(STEP_CASES), 5, figsize=(W, 0.93 * len(STEP_CASES)), dpi=300)
    for line, (iid, arrows) in zip(axes, STEP_CASES.items()):
        s = edge_steps(recs[iid], cfg)
        x1, y1, x2, y2 = window(s["quad"], s["gray"].shape)
        region, rect, f, bad = plate_region(s, cfg)
        kept = np.zeros_like(s["opened"])
        for c in s["cands"]:
            cv2.fillPoly(kept, [np.round(c.quad).astype(np.int32)], 255)
        kept &= s["opened"]
        shown = np.where(kept > 0, 255, s["opened"] // 3).astype(np.uint8)       # xám tối: vùng bị loại
        for ax, im in zip(line, [s["gray"], s["edge"], s["closed"], s["opened"], shown]):
            ax.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            outline(ax, s["quad"], GREEN, 1.0)
            ax.set_xlim(x1, x2)
            ax.set_ylim(y2, y1)
        outline(line[3], cv2.boxPoints(rect), RED, 1.0, "--")
        for col, tip, tail in arrows:
            line[col].annotate("", tip, tail, arrowprops={"arrowstyle": "-|>", "color": YELLOW, "lw": 1.6, "mutation_scale": 9,
                                                          "shrinkA": 0, "shrinkB": 0})
        line[0].set_ylabel(iid.replace("_", "_\n"), fontsize=FS - 1)
        print("steps", iid, "khung", (x1, y1, x2, y2), {k: round(float(v), 3) for k, v in f.items()}, "vi phạm", bad,
              "| ứng viên kernel chính (IoU):", round(best_iou(s["cands"], s["bbox"]), 2),
              "| localize_edge:", [round(iou(c.bbox, recs[iid].bbox), 2) for c in localize_edge(read_image(recs[iid].path), cfg)])
    clean_axes(axes)
    for ax, t in zip(axes[0], cols):
        ax.set_title(t, fontsize=FS - 1, pad=3)
    fig.tight_layout(pad=0.2, h_pad=0.4, w_pad=0.3)
    fig.savefig(path)
    plt.close(fig)


def removed_overlay(before, after):
    """RGB: trắng = còn lại, đỏ = bị phép mở xóa."""
    out = cv2.merge([after, after, after])
    out[(before > 0) & (after == 0)] = (255, 59, 48)
    return out


def open_text(binary):
    """clean_binary, đã dịch lại 1 px: OpenCV không lật kernel khi giãn nên mở bằng kernel chẵn làm ảnh lệch 1 px
    sang phải và xuống dưới. Chỉ dùng để tô phần bị xóa, việc tách ký tự vẫn chạy trên ảnh của clean_binary."""
    o = run_all.clean_binary(binary)
    return cv2.copyMakeBorder(o[1:, 1:], 0, 1, 0, 1, cv2.BORDER_REPLICATE)


def text_binaries(rec, cfg):
    gray = to_gray(rectify(read_image(rec.path), rec.bbox, rec.quad, "quad", cfg))
    raw = run_all.ensure_text_white(run_all.binarize_plate(gray, "otsu", {}))
    return raw, run_all.clean_binary(raw)


def draw_boxes(ax, boxes, color, lw=1.3):
    for b in boxes:
        ax.add_patch(plt.Rectangle((b.x1 - 0.5, b.y1 - 0.5), b.x2 - b.x1, b.y2 - b.y1, fill=False, ec=color, lw=lw))


def open_figure(recs: dict, cfg: dict, path: Path) -> None:
    gk = run_all._midterm_ruler(cfg)
    fig = plt.figure(figsize=(W, 4.75), dpi=300)
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.0, 2.65])
    ax = top.subplots(2, 3)
    for line, iid in zip(ax, OPEN_PLATES):
        raw, opened = text_binaries(recs[iid], cfg)
        line[1].imshow(removed_overlay(raw, open_text(raw)), interpolation="nearest")
        for a, im in ((line[0], raw), (line[2], opened)):
            boxes = segment(im, "cca", cfg)
            ok = count_match(boxes, recs[iid].text) and all(position_hits(boxes, gk))
            a.imshow(im // 2, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            draw_boxes(a, boxes, GREEN if ok else RED)
            a.set_xlabel(f"{len(boxes)} hộp, {'đạt' if ok else 'không đạt'}", fontsize=FS, labelpad=2)
            print("mở 2×2", iid, "đạt" if ok else "hỏng", len(boxes))
        line[0].set_ylabel(iid, fontsize=FS - 1)
    clean_axes(ax)
    for a, t in zip(ax[0], ["Trước mở 2×2", "Đỏ: phần bị xóa", "Sau mở 2×2"]):
        a.set_title(t, fontsize=FS, pad=3)
    ax = bottom.subplots(2, 3)
    for line, (iid, close) in zip(ax, OPEN_EDGES):
        s = edge_steps(recs[iid], cfg, close)
        x1, y1, x2, y2 = window(s["quad"], s["gray"].shape, 0.35, 0.40)
        for a, im in zip(line, [s["closed"], removed_overlay(s["closed"], s["opened"]), s["opened"]]):
            a.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            outline(a, s["quad"], GREEN, 1.0)
            a.set_xlim(x1, x2)
            a.set_ylim(y2, y1)
        for a, key in ((line[0], "cands_closed"), (line[2], "cands")):
            v = best_iou(s[key], s["bbox"])
            a.set_xlabel(f"ứng viên đúng, IoU {v:.2f}" if v >= 0.5 else "không có ứng viên đúng", fontsize=FS, labelpad=2)
        line[0].set_ylabel(f"{iid}\nđóng {close[0]}×{close[1]}", fontsize=FS - 1)
        for name in ("closed", "opened"):
            _, _, f, bad = plate_region({**s, "opened": s[name]}, cfg)
            print("mở 3×3", iid, close, name, {k: round(float(v), 4) for k, v in f.items()}, "vi phạm", bad)
    clean_axes(ax)
    for a, t in zip(ax[0], ["Trước mở 3×3 (sau đóng)", "Đỏ: phần bị xóa", "Sau mở 3×3"]):
        a.set_title(t, fontsize=FS, pad=3)
    for f in (top, bottom):
        f.subplots_adjust(left=0.065, right=0.995, top=0.90, bottom=0.10, wspace=0.04, hspace=0.25)
    fig.savefig(path)
    plt.close(fig)


def midterm_top1(rec, cfg, model):
    img = read_image(rec.path)
    cands = score_candidates(img, localize_edge(img, cfg), model, cfg)
    return img, cands


def blur_figure(rec, cfg: dict, path: Path) -> None:
    """Cấu hình giữa kỳ đã báo cáo: edge_svm + bilateral, approxpoly, Otsu, projection."""
    mc = run_all.midterm_cfg(cfg)
    ruler = run_all._midterm_ruler(cfg)
    img, cands = midterm_top1(rec, mc, run_all._load_svm(mc))
    top = cands[0]
    plate = rectify(img, top.bbox, quad_from_candidate(img, top, "approxpoly"), "quad", mc)
    gray = to_gray(plate)
    boxes = run_all._segment_gray(gray, "otsu", "projection", mc)
    hits = position_hits(boxes, ruler)
    binary = run_all.clean_binary(run_all.ensure_text_white(run_all.binarize_plate(gray, "otsu", {})))
    print("blur_0013", f"IoU {iou(top.bbox, rec.bbox):.3f}", len(boxes), "hộp, khớp", hits)
    assert len(boxes) == 7 and sum(hits) == 1
    fig, axes = plt.subplots(1, 3, figsize=(W, 0.95), dpi=300)
    axes[0].imshow(rgb(plate))
    axes[1].imshow(binary, cmap="gray", vmin=0, vmax=255)
    axes[2].imshow(plate[..., ::-1] // 2 + 60)
    for i, ((a, b), hit) in enumerate(zip(template_intervals(ruler), hits)):
        axes[2].axvspan(a, b, ymin=0, ymax=0.13, color=GREEN if hit else BLUE, lw=0)
    draw_boxes(axes[2], boxes, RED)
    for ax, t in zip(axes, ["Biển đã nắn", "Nhị phân (Otsu)", "7 hộp, khớp 1/7 ô khuôn"]):
        ax.set_title(t, fontsize=FS, pad=3)
        ax.set_xlim(-0.5, 219.5)
        ax.set_ylim(69.5, -0.5)
    clean_axes(axes)
    fig.tight_layout(pad=0.2, w_pad=0.5)
    fig.savefig(path)
    plt.close(fig)


def e8_figure(cfg: dict, path: Path) -> None:
    mc = run_all.midterm_cfg(cfg)
    model, meta = run_all._load_svm(mc), run_all._vn_meta(cfg)
    recs = {r.image_id: r for r in load_vn_records(cfg)}
    pool = run_all.filter_figure_pool(pd.DataFrame({"image_id": E8_IDS}), meta, cfg["e8"]["figure_sources"])
    assert list(pool["image_id"]) == E8_IDS, "có ảnh nằm ngoài e8.figure_sources"
    fig, axes = plt.subplots(len(E8_IDS), 3, figsize=(W, 1.33 * len(E8_IDS)), dpi=250,
                             gridspec_kw={"width_ratios": [1.0, 1.25, 1.25]})
    for line, iid in zip(axes, E8_IDS):
        rec = recs[iid]
        img, cands = midterm_top1(rec, mc, model)
        res = run_all.vn_image_result(img, rec, cands, mc)
        row = run_all.vn_row(rec, meta[iid], res)
        print("E8", {k: row[k] for k in ("image_id", "n_lines", "iou", "loc_ok", "n_chars_pred", "lines_pred", "n_chars_gt", "lines_gt")})
        x1, y1, x2, y2 = rec.bbox
        boxes = [rec.bbox] + ([res["top1"].bbox] if res["top1"] else [])
        m = 0.35 * max(x2 - x1, y2 - y1)
        a, b = min(q[0] for q in boxes) - m, max(q[2] for q in boxes) + m
        c, d = min(q[1] for q in boxes) - m, max(q[3] for q in boxes) + m
        need = max(b - a, (d - c) * 1.45)                        # khung nhìn tỉ lệ 1.45:1, chứa cả hai hộp
        cx, cy = (a + b) / 2, (c + d) / 2
        line[0].imshow(rgb(img))
        line[0].set_xlim(max(-0.5, cx - need / 2), min(img.shape[1] - 0.5, cx + need / 2))
        line[0].set_ylim(min(img.shape[0] - 0.5, cy + need / 2.9), max(-0.5, cy - need / 2.9))
        line[0].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=GREEN, lw=1.8))
        if res["top1"]:
            outline(line[0], res["top1"].quad, RED, 1.8)
        line[0].set_ylabel(iid, fontsize=FS)
        for ax, src in ((line[1], "pred"), (line[2], "gt")):
            if res[f"rect_{src}"] is None:
                ax.text(0.5, 0.5, "không có ứng viên", ha="center", va="center", fontsize=FS + 1, transform=ax.transAxes)
                ax.set_aspect(70 / 220 / 1.0)
                ax.set_frame_on(False)
                continue
            ax.imshow(rgb(res[f"rect_{src}"]))
            draw_boxes(ax, res[f"boxes_{src}"], BLUE, 1.4)
            ax.set_xlabel(f"{row[f'n_chars_{src}']} hộp, {row[f'lines_{src}']} dòng", fontsize=FS, labelpad=2)
    clean_axes(axes)
    for ax, t in zip(axes[0], ["Ảnh gốc (phóng to)", "Crop pred (top-1)", "Crop gt (hộp thật)"]):
        ax.set_title(t, fontsize=FS + 1, pad=4)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.6)
    fig.savefig(path, pil_kwargs={"quality": 88})
    plt.close(fig)


def stats(recs: list, cfg: dict) -> None:
    """Tác dụng của từng phép mở trên tune: 2×2 với hai bộ tách (crop gt), 3×3 với ứng viên của localize_edge."""
    gk = run_all._midterm_ruler(cfg)
    no_open = {**cfg, "localize": {**cfg["localize"], "open_kernel": [1, 1]}}
    rows = []
    for r in recs:
        raw, opened = text_binaries(r, cfg)
        img, row = read_image(r.path), {}
        for m in ("cca", "projection"):
            for name, b in (("trước", raw), ("sau", opened), ("sau, bù lệch", open_text(raw))):
                boxes = segment(b, m, cfg)
                row[f"{m} {name}"] = count_match(boxes, r.text) and all(position_hits(boxes, gk))
        for name, c in (("trước", no_open), ("sau", cfg)):
            row[f"3×3 {name}"] = any(iou(x.bbox, r.bbox) >= 0.5 for x in localize_edge(img, c))
        rows.append(row)
    df = pd.DataFrame(rows).astype(bool)
    print(f"n={len(df)}", df.sum().to_dict())
    for m in ("cca", "projection", "3×3"):
        a, b = df[f"{m} trước"], df[f"{m} sau"]
        print(f"{m}: phép mở cứu {(~a & b).sum()}, làm mất {(a & ~b).sum()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("report", nargs="?", default="report")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    figs = Path(a.report) / "figures"
    cfg = load_config("config/default.yaml")
    tune = load_records(cfg, split="tune")
    if a.stats:
        stats(tune, cfg)
        return
    recs = {r.image_id: r for r in tune}
    steps_figure(recs, cfg, figs / "morph_steps.png")
    open_figure(recs, cfg, figs / "morph_open.png")
    blur = next(r for r in load_records(cfg, split="test") if r.image_id == "blur_0013")
    blur_figure(blur, cfg, figs / "blur_0013.png")
    e8_figure(cfg, figs / "e8_cases.jpg")


if __name__ == "__main__":
    main()
