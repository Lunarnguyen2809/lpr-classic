# OWNER: B
"""Chấm lại số giữa kỳ trên test-gk với điều kiện định vị đúng, KHÔNG chạy lại pipeline.

Đọc dự đoán từng ảnh của lần chạy test giữa kỳ (results/predictions_gk/, bản sao ngày 4/12) và ghép theo
image_id: một ảnh chỉ đúng toàn quy trình khi IoU top-1 ≥ 0.5 và (đủ 7 hộp / đủ 7 vị trí). Cấu hình: định vị
edge_svm + bilateral, quad approxpoly, thước char_template_mm_gk. Sai số góc lấy từ predictions_gk/triage_per_image.csv,
bản sao của triage giữa kỳ: file cùng tên trong results/tables/ bị ghi đè mỗi lần chạy triage nên không dùng.

Ví dụ:
    python experiments/regrade_midterm.py
Output: results/tables/gk_end_to_end.csv, gk_corner_rel.csv và report/data/gk_test_per_image.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.io_utils import write_csv
from lpr.rectify import corner_error, plate_diag

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all import attach_loc_ok, summarize_segmentation  # noqa: E402


for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

METHOD, DENOISE = "edge_svm", "bilateral"      # cấu hình crop pred của lần chạy giữa kỳ


def main() -> None:
    cfg = load_config("config/default.yaml")
    src = os.path.join(cfg["paths"]["results"], "predictions_gk")
    miss = [f for f in ("localization.csv", "segmentation.csv", "triage_per_image.csv") if not os.path.isfile(os.path.join(src, f))]
    if miss:
        raise SystemExit(f"{src} thiếu {', '.join(miss)} (bản sao của lần chạy test giữa kỳ)")
    loc = pd.read_csv(os.path.join(src, "localization.csv"), dtype={"image_id": str})
    seg = attach_loc_ok(pd.read_csv(os.path.join(src, "segmentation.csv"), dtype={"image_id": str}), loc, METHOD, DENOISE)
    recs = {r.image_id: r for r in load_records(cfg, split="test")}
    if set(seg["image_id"]) != set(recs):
        raise SystemExit("predictions_gk không khớp test-gk")
    keys = ["crop_source", "crop_method", "binarize", "segmenter"]
    table = summarize_segmentation(seg, keys)
    write_csv(table, os.path.join(cfg["paths"]["results"], "tables", "gk_end_to_end.csv"))
    t = pd.DataFrame(table)
    t = t[(t["subset"] == "ALL") & (t["crop_source"] == "pred")]
    print(t[keys[1:] + ["n", "count_match", "e2e_count", "pos0_acc", "e2e_pos0", "pos1_6_acc", "e2e_pos1_6",
                        "all_correct", "e2e_all"]].to_string(index=False))

    # sai số góc chia đường chéo biển thật; quad lấy từ triage giữa kỳ (cùng cấu hình, test-gk)
    top = loc[(loc["method"] == METHOD) & (loc["denoise"] == DENOISE) & (loc["rank"] <= 1)].set_index("image_id")
    tri = pd.read_csv(os.path.join(src, "triage_per_image.csv"), dtype={"image_id": str}).set_index("image_id")
    rows = []
    for i, a in top[top["is_tp"]].iterrows():
        q, d = recs[i].quad, plate_diag(recs[i].quad)
        box = np.array([[a.x1, a.y1], [a.x2, a.y1], [a.x2, a.y2], [a.x1, a.y2]], np.float32)
        rows.append({"image_id": i, "subset": recs[i].subset, "bbox_px": corner_error(box, q), "quad_px": tri.loc[i, "corner_error"],
                     "diag": d, "gt_ok": tri.loc[i, "gt_status"] == "ok", "stage": tri.loc[i, "stage"]})
    c = pd.DataFrame(rows)
    c["bbox_rel"], c["quad_rel"] = c["bbox_px"] / c["diag"], c["quad_px"] / c["diag"]
    out = [{"subset": s, "n": len(g), **{f"{k}_{f}": round(getattr(g[k], f)(), 4) for k in
            ("bbox_px", "quad_px", "bbox_rel", "quad_rel") for f in ("mean", "median")}}
           for s, g in [*c.groupby("subset"), ("ALL", c)]]
    write_csv(out, os.path.join(cfg["paths"]["results"], "tables", "gk_corner_rel.csv"))
    print(pd.DataFrame(out).to_string(index=False))
    print("sai số góc chuẩn hóa (trung vị) theo bước lỗi × tách đúng ở crop gt:")
    print(c.groupby(["stage", "gt_ok"])["quad_rel"].agg(["size", "median"]).round(4).to_string())

    q = seg[(seg["crop_method"] == "quad") & (seg["binarize"] == "otsu")]
    per = pd.DataFrame({"iou": top["iou"], "loc_ok": top["is_tp"]})
    per.insert(0, "subset", [recs[i].subset for i in per.index])
    for (s, m), g in q.groupby(["crop_source", "segmenter"]):
        g = g.set_index("image_id")
        name = f"{s}_{'proj' if m == 'projection' else m}"
        per[f"{name}_n_boxes"], per[f"{name}_all"] = g["n_boxes"], g["all_correct"]
        if s == "pred":
            per[f"{name}_e2e"] = g["all_correct"] & g["loc_ok"]
    path = os.path.join("report", "data", "gk_test_per_image.csv")
    write_csv(per.rename_axis("image_id").reset_index().to_dict("records"), path)
    print(f"đã ghi {path} ({len(per)} ảnh)")

if __name__ == "__main__":
    main()
