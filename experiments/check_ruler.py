# OWNER: B
"""Thước theo khuôn (position_hits) có khớp với hộp gán tay hai chiều không? (góp ý của thầy)

30 biển test-gk đã gán tay, đúng cấu hình đã báo cáo ở giữa kỳ (edge_svm + bilateral, approxpoly, Otsu, CCA /
projection). Mặc định không chạy phương pháp cuối kỳ: test chỉ dùng một lần ở Mốc 3, khi đó thêm --final để
chấm luôn pipeline cuối kỳ (config mặc định) bằng hộp 2D.
Hai cách chấm cho cùng một biển:
    khuôn   đủ 7 hộp và cả 7 vị trí trúng khuôn theo trục x
    hộp 2D  đủ 7 hộp và cả 7 ghép một-một với hộp gán tay, IoU đa giác ≥ 0.5 trên ảnh gốc
Crop gt và pred đều được đưa về tọa độ ảnh gốc trước khi so.

Ví dụ:
    python experiments/check_ruler.py        # ghi results/tables/ruler_vs_boxes.csv, ruler_per_plate.csv
    python experiments/check_ruler.py --final        # CHỈ chạy ở Mốc 3 (tối 25/12)
Cần results/predictions_gk/segmentation.csv (dự đoán test giữa kỳ, để đối chiếu); thiếu thì dừng ngay từ đầu.
Hình: report/figures/ck_ruler.png (ba biển mà hai thước không thống nhất).
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

from lpr.binarize import binarize_plate, clean_binary, ensure_text_white
from lpr.config import load_config
from lpr.data.dataset import load_char_labels, load_records
from lpr.evaluate import boxes_to_image, iou, match_quads, position_hits, prf, template_intervals
from lpr.io_utils import read_image, write_csv
from lpr.localize.edge import localize_edge
from lpr.localize.hog_svm import load_model, score_candidates
from lpr.pipeline import load_models, run_pipeline
from lpr.preprocess import to_gray
from lpr.rectify import order_quad, quad_from_candidate, warp_plate
from lpr.segment import segment


for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")



# ví dụ cho hình: (image_id, crop, bộ tách, chú thích)
EXAMPLES = [("base_0254", "gt", "cca", "khuôn: đúng, hộp 2D: sai"), ("base_0359", "gt", "cca", "khuôn: sai, hộp 2D: đúng"),
            ("base_0354", "pred", "projection", "crop dự đoán lệch; khuôn: sai, hộp 2D: đúng")]


def score_row(rec, quad, boxes: list, label_quads: list, loc_ok: bool, rulers: dict, size: tuple, thr: float) -> dict:
    """Chấm một biển bằng cả hai thước. quad: tứ giác (ảnh gốc) đã dùng để nắn ra crop chứa boxes."""
    tp, fp, fn = match_quads(boxes_to_image(boxes, quad, size) if boxes else [], label_quads, thr)
    return {"image_id": rec.image_id, "subset": rec.subset, "loc_ok": bool(loc_ok), "n_boxes": len(boxes),
            "tp": tp, "fp": fp, "fn": fn, "box_ok": (tp, fp, fn) == (7, 0, 0),
            **{f"ruler_{k}": len(boxes) == 7 and all(position_hits(boxes, c)) for k, c in rulers.items()}}


def save_figure(panels: dict, ruler_cfg: dict, path: str) -> None:
    """Mỗi hàng một biển: hộp dự đoán (xanh lá), hộp gán tay (vàng, đưa về cùng crop), khuôn (vạch đỏ dưới)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(EXAMPLES), 1, figsize=(6.2, 2.45 * len(EXAMPLES)), dpi=200)
    for ax, (iid, src, sm, note) in zip(axes, EXAMPLES):
        plate, boxes, label_quads, m = panels[(iid, src, sm)]
        ax.imshow(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB), interpolation="nearest")
        for q in label_quads:
            p = cv2.perspectiveTransform(q.reshape(-1, 1, 2).astype(np.float32), m).reshape(-1, 2)
            ax.plot(*np.vstack([p, p[:1]]).T, color="#ffd400", lw=2.4)
        for b in boxes:
            ax.add_patch(plt.Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, fill=False, ec="#00e05a", lw=1.2))
        for a, b in template_intervals(ruler_cfg):
            ax.plot([a, b], [67, 67], color="#ff2a2a", lw=4, solid_capstyle="butt")
        ax.set_xlim(-0.5, 219.5)
        ax.set_ylim(69.5, -0.5)
        ax.set_axis_off()
        ax.set_title(f"{iid} ({src}, {sm}). {note}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def load_midterm(cfg: dict) -> pd.DataFrame:
    """Dự đoán tách ký tự của lần chạy test giữa kỳ (crop quad, Otsu). Thiếu file hoặc thiếu cột thì dừng."""
    path = os.path.join(cfg["paths"]["results"], "predictions_gk", "segmentation.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"thiếu {path}: chép dự đoán test giữa kỳ vào đó rồi chạy lại (chưa chạy gì trên ảnh)")
    old = pd.read_csv(path, dtype={"image_id": str})
    miss = {"image_id", "crop_source", "crop_method", "binarize", "segmenter", "n_boxes", "all_correct"} - set(old)
    if miss:
        raise SystemExit(f"{path} thiếu cột {sorted(miss)} (chưa chạy gì trên ảnh)")
    old = old[(old["crop_method"] == "quad") & (old["binarize"] == "otsu")]
    if old.empty:
        raise SystemExit(f"{path} thiếu dòng crop quad + Otsu (chưa chạy gì trên ảnh)")
    return old


def main() -> None:
    ap = argparse.ArgumentParser(description="So thước khuôn với hộp gán tay 2D trên 30 biển test-gk")
    ap.add_argument("--final", action="store_true", help="chấm thêm pipeline cuối kỳ, chỉ dùng ở Mốc 3")
    args = ap.parse_args()
    cfg = load_config("config/default.yaml")
    old = load_midterm(cfg)     # đọc trước khi chạy: --final chỉ được chạy một lần, không để hỏng ở bước cuối
    models = load_models(cfg) if args.final else None
    rulers = {"gk": {**cfg, "segment": {**cfg["segment"], "char_template_mm": cfg["segment"]["char_template_mm_gk"]}},
              "ck": cfg}
    labels, size = load_char_labels(cfg), tuple(cfg["rectify"]["plate_size"])
    thr = cfg["evaluate"]["char_iou_threshold"]
    model = load_model(os.path.join(cfg["paths"]["models"], "svm.joblib"))
    rows, panels = [], {}
    for r in load_records(cfg, split="test"):
        if r.image_id not in labels:
            continue
        img = read_image(r.path)
        gt = boxes_to_image(labels[r.image_id], r.quad, size)
        cands = score_candidates(img, localize_edge(img, cfg), model, cfg)
        loc_ok = bool(cands) and iou(cands[0].bbox, r.bbox) >= cfg["evaluate"]["iou_threshold"]
        quads = {"gt": r.quad, "pred": quad_from_candidate(img, cands[0], "approxpoly") if cands else None}
        for src, q in quads.items():
            for sm in ("cca", "projection"):
                boxes = []
                if q is not None:
                    gray = to_gray(warp_plate(img, q, size))
                    boxes = segment(clean_binary(ensure_text_white(binarize_plate(gray, "otsu", {}))), sm, cfg)
                rows.append({"crop_source": src, "segmenter": sm,
                             **score_row(r, q, boxes, gt, src == "gt" or loc_ok, rulers, size, thr)})
                if (r.image_id, src, sm) in [e[:3] for e in EXAMPLES]:
                    w, h = size
                    m = cv2.getPerspectiveTransform(order_quad(q), np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32))
                    panels[(r.image_id, src, sm)] = (warp_plate(img, q, size), boxes, gt, m)
        if args.final:
            res = run_pipeline(img, cfg, models)
            ok = res["bbox"] is not None and iou(res["bbox"], r.bbox) >= cfg["evaluate"]["iou_threshold"]
            rows.append({"crop_source": "pred", "segmenter": "cuoi_ky",
                         **score_row(r, res["quad"], res["boxes"], gt, ok, rulers, size, thr)})
    df = pd.DataFrame(rows)
    out = os.path.join(cfg["paths"]["results"], "tables")
    write_csv(rows, os.path.join(out, "ruler_per_plate.csv"))   # ghi trước khi đối chiếu để không mất kết quả

    mid = df[df["segmenter"] != "cuoi_ky"]
    m = mid.merge(old, on=["image_id", "crop_source", "segmenter"], suffixes=("", "_old"), validate="one_to_one")
    same = (m["n_boxes"] == m["n_boxes_old"]) & (m["ruler_gk"] == m["all_correct"])
    print(f"đối chiếu lần chạy giữa kỳ: {same.sum()}/{len(m)} dòng trùng (số hộp và all_correct)")
    if len(m) != len(mid) or not same.all():
        print(m.loc[~same, ["image_id", "crop_source", "segmenter", "n_boxes", "n_boxes_old"]].to_string(index=False))

    table = []
    for (src, sm), g in df.groupby(["crop_source", "segmenter"]):
        for k in rulers:
            ok = g[f"ruler_{k}"] & g["loc_ok"]
            table.append({"crop_source": src, "segmenter": sm, "ruler": k, "n": len(g), "ruler_ok": int(ok.sum()),
                          "box_ok": int(g["box_ok"].sum()), "ruler_only": int((ok & ~g["box_ok"]).sum()),
                          "box_only": int((~ok & g["box_ok"]).sum()),
                          "f1_2d": round(prf(*(int(g[c].sum()) for c in ("tp", "fp", "fn")))["f1"], 4)})
            for name, bad in (("khuôn đúng, hộp sai", ok & ~g["box_ok"]), ("khuôn sai, hộp đúng", ~ok & g["box_ok"])):
                if bad.any():
                    print(f"{src} {sm} thước {k}: {name}:", ", ".join(g.loc[bad, "image_id"]))
    write_csv(table, os.path.join(out, "ruler_vs_boxes.csv"))
    save_figure(panels, rulers["gk"], os.path.join("report", "figures", "ck_ruler.png"))
    print(pd.DataFrame(table).to_string(index=False))

if __name__ == "__main__":
    main()
