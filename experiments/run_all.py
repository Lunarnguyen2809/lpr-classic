# OWNER: B
"""Chạy các thí nghiệm E0–E8 (SPEC mục 8.13 và 10) và E9–E11 (cuối kỳ, plan/cuoi-ki.md C5b, C6a).

Ví dụ:
    python experiments/run_all.py --list
    python experiments/run_all.py --exp all --split tune
    python experiments/run_all.py --exp all --config config/test_gk.yaml                    # Mốc 3, test giữa kỳ
    python experiments/run_all.py --exp all --config config/test_ck.yaml --split test_ck    # Mốc 3, test cuối kỳ
Hai tập test ghi cùng tên file nên mỗi tập có thư mục kết quả riêng; ghép sai config với --split thì script dừng.
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
from collections import Counter
from contextlib import contextmanager
from typing import Callable

import cv2
import numpy as np
import pandas as pd

import lpr.localize.edge as edge_module
from lpr.binarize import binarize_plate, clean_binary, ensure_text_white
from lpr.config import get, load_config
from lpr.data.dataset import load_char_labels, load_no_plate_images, load_records, load_vn_records
from lpr.evaluate import (bootstrap_ci, char_accuracy, count_match, iou, match_detections, plate_correct, poly_iou,
                          position_hits, prf)
from lpr.io_utils import read_image, timer, write_csv
from lpr.localize.color import localize_color
from lpr.localize.edge import localize_edge
from lpr.localize.hog_svm import load_model, score_candidates
from lpr.localize.ranker import localize_ranked
from lpr.ocr import crop_char, normalize_plate
from lpr.pipeline import MODEL_SCRIPT, STATUSES, STEP_NAMES, load_model as load_pipeline_model, load_models, run_pipeline
from lpr.preprocess import preprocess, to_gray
from lpr.rectify import approx_falls_back, corner_error, plate_diag, quad_from_candidate, rectify, warp_plate
from lpr.segment import segment
from lpr.types import Candidate, CharBox, PlateRecord
from lpr.visualize import draw_candidates, draw_char_boxes

for _s in (sys.stdout, sys.stderr):  # console Windows mặc định cp1252, không in được tiếng Việt
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

# Thứ tự cột theo SPEC 10.1 / 10.2. Ghi theo đúng thứ tự này để Châu Anh đọc bằng pandas không phải đổi.
LOC_COLS = ["image_id", "subset", "method", "denoise", "rank", "x1", "y1", "x2", "y2",
            "score", "iou", "is_tp", "ms", "iou_poly"]   # iou_poly: cuối kỳ C2b (IoU quad ứng viên vs quad thật)
SEG_COLS = ["image_id", "subset", "crop_source", "crop_method", "binarize", "segmenter",
            "n_boxes", "n_expected", "count_match", "pos0_hit", "pos1_6_hits", "all_correct", "ms",
            "loc_ok",          # IoU top-1 ≥ ngưỡng (crop gt luôn True), để tính các cột e2e_*
            "all_correct_gk"]  # all_correct chấm bằng khuôn giữa kỳ (char_template_mm_gk), để đối chiếu số đã báo cáo

DENOISES = ["none", "gaussian", "median", "bilateral"]
LOC_METHODS = ["edge", "edge_svm"]   # thứ tự cố định cho E3 (hòa F1 thì chọn method đứng trước)
FINAL_LOC_METHODS = ["color", "ranked"]   # cuối kỳ: chỉ để so ở E3, không tham gia `chosen` (E0, E4, E7 giữa kỳ dùng nó)
CROP_METHODS = ["bbox", "quad"]
FINAL_CROPS = ["bbox", "approxpoly", "lines"]   # cách lấy crop từ top-1 của ranked ở E4
BINARIZE_METHODS = ["otsu", "adaptive"]
SEGMENTERS = ["cca", "projection"]
FINAL_SEGMENTERS = [*SEGMENTERS, "template"]
MIDTERM_QUAD = "approxpoly"   # cách nắn của lần chạy giữa kỳ; mặc định trong config đã đổi sang lines (C2a)


def midterm_cfg(cfg: dict) -> dict:
    """Bản sao cfg với cách nắn của giữa kỳ, để các dòng giữa kỳ không bị đổi theo mặc định mới trong config."""
    return {**cfg, "rectify": {**cfg["rectify"], "quad_method": MIDTERM_QUAD}}


def _midterm_ruler(cfg: dict) -> dict:
    """Bản sao cfg có thước position_hits dùng khuôn giữa kỳ."""
    seg = cfg["segment"]
    return {**cfg, "segment": {**seg, "char_template_mm": seg["char_template_mm_gk"]}}


def localization_rows(rec: PlateRecord, cands: list[Candidate], ms: float, method: str,
                      denoise: str, cfg: dict) -> list[dict]:
    """Một dòng cho mỗi ứng viên trong top_k (rank từ 1).

    Không có ứng viên nào thì vẫn ghi 1 dòng rank = 0, tọa độ trống, is_tp = False, để ảnh
    bị bỏ sót không biến mất khỏi file (đếm FN cần nó).
    """
    thr = get(cfg, "evaluate.iou_threshold", 0.5)
    base = {"image_id": rec.image_id, "subset": rec.subset, "method": method, "denoise": denoise}
    if not cands:
        return [{**base, "rank": 0, "x1": None, "y1": None, "x2": None, "y2": None,
                 "score": None, "iou": 0.0, "is_tp": False, "ms": round(ms, 2), "iou_poly": 0.0}]
    rows = []
    for rank, c in enumerate(cands[: get(cfg, "localize.top_k", 5)], start=1):
        v = iou(c.bbox, rec.bbox)
        rows.append({**base, "rank": rank, "x1": c.bbox[0], "y1": c.bbox[1], "x2": c.bbox[2],
                     "y2": c.bbox[3], "score": round(float(c.score), 4), "iou": round(v, 4),
                     "is_tp": v >= thr, "ms": round(ms, 2),
                     "iou_poly": round(poly_iou(c.quad, rec.quad), 4) if rec.quad is not None else None})
    return rows


def _plate_crops(img: np.ndarray, rec: PlateRecord, top1: Candidate | None,
                 cfg: dict) -> dict[tuple[str, str], np.ndarray | None]:
    """Ảnh xám 220×70 cho từng (crop_source, crop_method). None khi crop pred mà không có ứng viên."""
    crops: dict[tuple[str, str], np.ndarray | None] = {}
    for m in CROP_METHODS:
        crops[("gt", m)] = to_gray(rectify(img, rec.bbox, rec.quad, m, cfg))
        if top1 is None:
            crops[("pred", m)] = None
        else:
            # quad pred lấy theo rectify.quad_method trong config (giống pipeline thật), không dùng quad GT
            quad = quad_from_candidate(img, top1, cfg["rectify"]["quad_method"]) if m == "quad" else None
            crops[("pred", m)] = to_gray(rectify(img, top1.bbox, quad, m, cfg))
    return crops


def _segment_gray(gray: np.ndarray, bin_m: str, seg_m: str, cfg: dict) -> list[CharBox]:
    """Nhị phân hóa + tách ký tự trên ảnh xám 220×70.

    template không qua clean_binary, giống lpr.ocr.normalize_plate mà run_pipeline dùng; cca / projection
    giữ bước đó như giữa kỳ.
    """
    b = ensure_text_white(binarize_plate(gray, bin_m, cfg["binarize"].get(bin_m, {})))
    return segment(b if seg_m == "template" else clean_binary(b), seg_m, cfg)


def _seg_row(base: dict, gray: np.ndarray | None, rec: PlateRecord, loc_ok: bool, cfg: dict) -> dict:
    """Một dòng SEG_COLS. base có image_id .. segmenter; gray = None (không có ứng viên) thì mọi cột đúng/sai = False."""
    n_exp = len(rec.text or "")
    if gray is None:
        return {**base, "n_boxes": 0, "n_expected": n_exp, "count_match": False, "pos0_hit": False,
                "pos1_6_hits": 0, "all_correct": False, "ms": 0.0, "loc_ok": loc_ok, "all_correct_gk": False}
    with timer() as t:
        boxes = _segment_gray(gray, base["binarize"], base["segmenter"], cfg)
    hits = position_hits(boxes, cfg)
    cm_ok = count_match(boxes, rec.text or "")
    return {**base, "n_boxes": len(boxes), "n_expected": n_exp, "count_match": cm_ok, "pos0_hit": hits[0],
            "pos1_6_hits": sum(hits[1:]), "all_correct": cm_ok and all(hits), "ms": round(t.ms, 2),
            "loc_ok": loc_ok, "all_correct_gk": cm_ok and all(position_hits(boxes, _midterm_ruler(cfg)))}


def segmentation_rows(rec: PlateRecord, img: np.ndarray, top1: Candidate | None,
                      cfg: dict) -> list[dict]:
    """Một dòng cho mỗi tổ hợp crop_source × crop_method × binarize × segmenter (16 dòng / ảnh).

    ms = thời gian binarize + segment (không gồm crop) để so riêng hai bước này ở E7.
    Crop pred khi không có ứng viên: n_boxes = 0, mọi cột đúng/sai = False.
    Các cột đúng/sai chỉ chấm trên crop, kể cả khi crop nằm sai chỗ; loc_ok ghi riêng việc định vị
    đúng hay không, để summarize_segmentation tính được tỉ lệ toàn quy trình (e2e_*).
    """
    pred_ok = _top1_ok(rec, top1, cfg)
    rows = []
    for (src, cm), gray in _plate_crops(img, rec, top1, cfg).items():
        for bm in BINARIZE_METHODS:
            for sm in SEGMENTERS:
                base = {"image_id": rec.image_id, "subset": rec.subset, "crop_source": src,
                        "crop_method": cm, "binarize": bm, "segmenter": sm}
                rows.append(_seg_row(base, gray, rec, src == "gt" or pred_ok, cfg))
    return rows


def final_segmentation_rows(rec: PlateRecord, img: np.ndarray, top1: Candidate | None, cfg: dict,
                            crops: list[str], segmenters: list[str]) -> list[dict]:
    """Dòng cuối kỳ của một ảnh, cùng cột với `segmentation_rows`; top1 = ứng viên đầu của localize_ranked.

    crop gt: quad thật + template (cca / projection trên crop này đã có ở dòng giữa kỳ). crop pred: mọi tổ hợp
    crops × segmenters, crop_method là "bbox" hoặc tên cách nắn (approxpoly, lines). Nhị phân theo config.
    """
    pred_ok = _top1_ok(rec, top1, cfg)
    base = {"image_id": rec.image_id, "subset": rec.subset}
    bm = cfg["binarize"]["method"]
    gray = to_gray(rectify(img, rec.bbox, rec.quad, "quad", cfg))
    rows = [_seg_row({**base, "crop_source": "gt", "crop_method": "quad", "binarize": bm, "segmenter": "template"},
                     gray, rec, True, cfg)]
    for cm in crops:
        gray = None
        if top1 is not None:
            quad = None if cm == "bbox" else quad_from_candidate(img, top1, cm)
            gray = to_gray(rectify(img, top1.bbox, quad, "bbox" if cm == "bbox" else "quad", cfg))
        rows += [_seg_row({**base, "crop_source": "pred", "crop_method": cm, "binarize": bm, "segmenter": sm},
                          gray, rec, pred_ok, cfg) for sm in segmenters]
    return rows


def _top1_ok(rec: PlateRecord, top1: Candidate | None, cfg: dict) -> bool:
    return top1 is not None and iou(top1.bbox, rec.bbox) >= get(cfg, "evaluate.iou_threshold", 0.5)


def final_localization(rec: PlateRecord, img: np.ndarray, ranker, cfg: dict) -> tuple[list[dict], Candidate | None]:
    """Dòng localization của `color` (chỉ nguồn màu, điểm heuristic) và `ranked` (cạnh + màu, xếp hạng lại).

    Dùng cfg như run_pipeline, denoise lấy từ config. Output: (dòng, top-1 của ranked).
    """
    dn = cfg["preprocess"]["denoise"]
    with timer() as t_color:
        color = localize_color(img, cfg)
    with timer() as t_rank:
        ranked = localize_ranked(img, ranker, cfg)
    rows = (localization_rows(rec, color, t_color.ms, "color", dn, cfg)
            + localization_rows(rec, ranked, t_rank.ms, "ranked", dn, cfg))
    return rows, ranked[0] if ranked else None


def exp_predict(cfg: dict, args: argparse.Namespace) -> None:
    """E0: chạy pipeline trên split đã chọn, ghi localization.csv, segmentation.csv, segmentation_final.csv.

    - localization: method {edge, edge_svm} × 4 denoise. edge_svm = SVM chấm lại đúng danh sách ứng viên
      của edge (giống E3), ms = localize_edge + chấm SVM.
    - segmentation: crop_source gt/pred × crop_method bbox/quad × binarize × segmenter.
      Crop pred = top-1 của phương pháp tốt nhất (SPEC 9.5): method E3 chọn, denoise E2 chọn, cả hai chọn
      trên tune và đọc từ bảng e3 / e2 (thiếu hoặc không khớp lần chạy thì tự chạy E2 / E3 trước).
      Đây là cấu hình giữa kỳ: nắn luôn bằng approxpoly, không theo rectify.quad_method.
    - cuối kỳ: localization.csv có thêm method color và ranked; segmentation_final.csv (cùng schema) có
      template trên crop gt, và ba bộ tách trên crop ranked + rectify.quad_method.
    """
    recs = load_records(cfg, split=args.split)[: args.limit]
    best_method = _chosen(cfg, "e3_localization.csv", "method", exp_localization, args)
    best_dn = _chosen(cfg, "e2_filters.csv", "denoise", exp_filters, args)
    out_dir = os.path.join(cfg["paths"]["results"], "predictions")
    loc_rows: list[dict] = []
    seg_rows: list[dict] = []
    dcfgs = {dn: load_config(args.config, {"preprocess": {"denoise": dn}}) for dn in DENOISES}
    model, ranker = _load_svm(cfg), load_pipeline_model("ranker", cfg)
    gk = midterm_cfg(cfg)
    final_rows: list[dict] = []
    print(f"split={args.split} n={len(recs)} method={LOC_METHODS + FINAL_LOC_METHODS} denoise={DENOISES} "
          f"crop pred = {best_method} + {best_dn}")
    for i, r in enumerate(recs, 1):
        img = read_image(r.path)
        top1 = None
        for dn, dcfg in dcfgs.items():
            with timer() as t_edge:
                cands = localize_edge(img, dcfg)
            with timer() as t_svm:
                svm = score_candidates(img, cands, model, dcfg)
            loc_rows += localization_rows(r, cands, t_edge.ms, "edge", dn, cfg)
            loc_rows += localization_rows(r, svm, t_edge.ms + t_svm.ms, "edge_svm", dn, cfg)
            if dn == best_dn:
                best = svm if best_method == "edge_svm" else cands
                top1 = best[0] if best else None
        seg_rows += segmentation_rows(r, img, top1, gk)
        rows, final_top1 = final_localization(r, img, ranker, cfg)
        loc_rows += rows
        final_rows += final_segmentation_rows(r, img, final_top1, cfg, [cfg["rectify"]["quad_method"]],
                                              FINAL_SEGMENTERS)
        if i % 25 == 0 or i == len(recs):
            print(f"  {i}/{len(recs)}")

    # sắp cột theo schema; write_csv lấy thứ tự khóa của dòng đầu
    write_csv([{k: row[k] for k in LOC_COLS} for row in loc_rows], os.path.join(out_dir, "localization.csv"))
    write_csv([{k: row[k] for k in SEG_COLS} for row in seg_rows], os.path.join(out_dir, "segmentation.csv"))
    write_csv([{k: row[k] for k in SEG_COLS} for row in final_rows], os.path.join(out_dir, "segmentation_final.csv"))
    print(f"đã ghi {len(loc_rows)} dòng localization.csv, {len(seg_rows)} dòng segmentation.csv, "
          f"{len(final_rows)} dòng segmentation_final.csv vào {out_dir}")


COLOR_CHANNELS = ["gray", "H", "S", "V", "L", "a", "b"]
COLOR_BINS = 64


def color_table(sep: pd.DataFrame) -> list[dict]:
    """Gom độ tách theo kênh × subset (+ ALL), xếp hạng trong từng subset (1 = tách tốt nhất).

    Input: DataFrame cột image_id, subset, channel, separability.
    """
    rows = []
    for sub in SUBSET_ORDER:
        g = sep if sub == "ALL" else sep[sep["subset"] == sub]
        if g.empty:
            continue
        agg = g.groupby("channel")["separability"].agg(["count", "mean", "std"])
        agg = agg.sort_values("mean", ascending=False)
        for rank, (ch, a) in enumerate(agg.iterrows(), 1):
            rows.append({"channel": ch, "subset": sub, "n": int(a["count"]),
                         "mean_separability": round(a["mean"], 4),
                         "std": round(0.0 if pd.isna(a["std"]) else a["std"], 4), "rank": rank})
    return rows


def exp_color(cfg: dict, args: argparse.Namespace) -> None:
    """E1: so sánh độ tách của các kênh màu, ghi tables/e1_color.csv và figures/e1_hist.png.

    Luôn chạy trên split tune: E1 dùng để chọn kênh cho tiền xử lý, chọn trên test là rò dữ liệu.
    Độ tách = khoảng cách Bhattacharyya giữa histogram trong bbox biển và phần ảnh còn lại.
    Hình: histogram trung bình trong / ngoài biển của từng kênh.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lpr.color_analysis import CHANNEL_RANGE, DEFAULT_RANGE, channel_histograms, separability

    if args.split != "tune":
        print(f"E1 bỏ qua --split {args.split}, luôn dùng tune")
    recs = load_records(cfg, split="tune")[: args.limit]
    sums = {ch: [np.zeros(COLOR_BINS), np.zeros(COLOR_BINS)] for ch in COLOR_CHANNELS}
    rows = []
    for r in recs:
        for ch, (h_in, h_out) in channel_histograms(read_image(r.path), r.bbox, COLOR_CHANNELS, COLOR_BINS).items():
            sums[ch][0] += h_in
            sums[ch][1] += h_out
            rows.append({"image_id": r.image_id, "subset": r.subset, "channel": ch,
                         "separability": separability(h_in, h_out)})
    table = color_table(pd.DataFrame(rows))
    tpath = os.path.join(cfg["paths"]["results"], "tables", "e1_color.csv")
    write_csv(table, tpath)

    mean_all = {t["channel"]: t["mean_separability"] for t in table if t["subset"] == "ALL"}
    # vẽ gần khổ in (rộng 16 cm trong báo cáo) để chữ còn khoảng 9 pt trên giấy; tiêu đề chung nằm ở chú thích hình
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.0))
    for ax, ch in zip(axes.flat, sorted(COLOR_CHANNELS, key=lambda c: -mean_all[c])):
        lo, hi = CHANNEL_RANGE.get(ch, DEFAULT_RANGE)
        x = np.linspace(lo, hi, COLOR_BINS, endpoint=False) + (hi - lo) / COLOR_BINS / 2
        ax.plot(x, sums[ch][0] / len(recs), label="trong biển", color="tab:blue", lw=1.8)
        ax.plot(x, sums[ch][1] / len(recs), label="ngoài biển", color="tab:gray", lw=1.5)
        ax.set_title(f"{'xám' if ch == 'gray' else ch}  (D = {mean_all[ch]:.3f})", fontsize=14)
        ax.set_xlim(lo, hi)
        ax.locator_params(nbins=4)
        ax.tick_params(labelsize=12)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", fontsize=14, frameon=False)
    fig.tight_layout()
    fpath = os.path.join(cfg["paths"]["results"], "figures", "e1_hist.png")
    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    fig.savefig(fpath, dpi=200)
    plt.close(fig)

    print(f"E1 split=tune n={len(recs)}, bins={COLOR_BINS}")
    _print_table([t for t in table if t["subset"] == "ALL"], ["rank", "channel", "mean_separability", "std"])
    print(f"đã ghi {tpath} và {fpath}")


SUBSET_ORDER = ["base", "blur", "challenge", "db", "tilt", "fn", "rotate", "weather", "ALL"]  # fn/rotate/weather: test_ck
E5_CROP = "quad"   # SPEC 10: E5 cố định crop gt; dùng quad vì E4 / tune cho thấy quad hơn bbox rõ


def attach_loc_ok(seg: pd.DataFrame, loc: pd.DataFrame, method: str, denoise: str) -> pd.DataFrame:
    """Thêm cột loc_ok cho segmentation.csv ghi trước khi có cột này, ghép với localization.csv theo image_id.

    method, denoise: cấu hình định vị đã tạo crop pred. Mỗi ảnh phải có đúng một dòng top-1 (rank 1, hoặc
    rank 0 khi không có ứng viên); thiếu hoặc trùng thì ValueError, không đoán.
    """
    t = loc[(loc["method"] == method) & (loc["denoise"] == denoise) & (loc["rank"] <= 1)]
    dup = t.loc[t["image_id"].duplicated(), "image_id"].tolist()
    missing = sorted(set(seg["image_id"]) - set(t["image_id"]))
    if dup or missing:
        raise ValueError(f"localization.csv ({method} + {denoise}): {len(dup)} ảnh trùng top-1, "
                         f"{len(missing)} ảnh thiếu top-1, ví dụ {(dup + missing)[:3]}")
    ok = seg["image_id"].map(t.set_index("image_id")["is_tp"].astype(bool))
    return seg.assign(loc_ok=(seg["crop_source"] == "gt") | ok.astype(bool))


def check_segmentation_schema(df: pd.DataFrame, path: str) -> None:
    """Dừng nếu file dự đoán tách ký tự được ghi trước #64 (thiếu all_correct_gk).

    File cũ có thể nắn bằng cách khác nên không dùng lẫn được. Không tự chạy lại E0 vì sẽ ghi đè file đó, mà nó
    có thể là dự đoán test giữa kỳ duy nhất.
    """
    if "all_correct_gk" not in df:
        raise SystemExit(f"{path} được ghi bằng bản code cũ (thiếu cột all_correct_gk). Sao lưu nếu cần giữ, "
                         "rồi chạy lại: python experiments/run_all.py --exp predict --split <split> "
                         "--config <config>")


def _segmentation_df(cfg: dict, args: argparse.Namespace, name: str = "segmentation.csv") -> pd.DataFrame:
    """Đọc results/predictions/<name> (segmentation.csv: giữa kỳ, segmentation_final.csv: cuối kỳ).

    E5, E6 chỉ gom số từ đây để mọi bảng dùng chung một lần chạy pipeline. Hai file phải cùng một lần chạy E0:
    thiếu một file, khác tập ảnh của split, hoặc file cuối kỳ nắn khác config thì chạy lại E0 (ghi cả hai).
    File của bản code cũ thì dừng, xem check_segmentation_schema.
    """
    pdir = os.path.join(cfg["paths"]["results"], "predictions")
    names = ("segmentation.csv", "segmentation_final.csv")
    want = {r.image_id for r in load_records(cfg, split=args.split)[: args.limit]}
    dfs = {}
    for n in names:
        path = os.path.join(pdir, n)
        if os.path.isfile(path):
            dfs[n] = pd.read_csv(path, dtype={"image_id": str})
            check_segmentation_schema(dfs[n], path)
    ok = len(dfs) == 2 and all(set(d["image_id"]) == want for d in dfs.values())
    if ok:
        final = dfs["segmentation_final.csv"]
        ok = set(final.loc[final["crop_source"] == "pred", "crop_method"]) == {cfg["rectify"]["quad_method"]}
    if ok:
        return dfs[name]
    print(f"{pdir}: {' / '.join(names)} thiếu hoặc không khớp split={args.split} (limit={args.limit}), chạy E0")
    exp_predict(cfg, args)
    return pd.read_csv(os.path.join(pdir, name), dtype={"image_id": str})


def summarize_segmentation(df: pd.DataFrame, by: list[str]) -> list[dict]:
    """Gom metric SPEC 9.3 theo `by` × subset, thêm dòng subset = ALL cho mỗi nhóm.

    Output: list dict cột by..., subset, n, count_match, pos0_acc, pos1_6_acc, all_correct, ms_mean.
    Có cột loc_ok thì thêm e2e_count, e2e_pos0, e2e_pos1_6, e2e_all: cùng độ đo nhưng ảnh định vị sai
    (IoU < ngưỡng) tính là hỏng, mẫu số vẫn là mọi ảnh. Bốn cột đầu chỉ chẩn đoán trên crop: một crop
    nằm sai chỗ vẫn có thể có đủ 7 hộp.
    Có cột all_correct_gk thì thêm all_correct_gk và e2e_all_gk (chấm bằng khuôn giữa kỳ).
    """
    rows = []
    for key, g in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        parts = [(s, g[g["subset"] == s]) for s in SUBSET_ORDER[:-1]] + [("ALL", g)]
        for sub, gs in parts:
            if gs.empty:
                continue
            n = len(gs)
            _, lo, hi = bootstrap_ci(gs["all_correct"].astype(bool).astype(float))
            rows.append({**dict(zip(by, key)), "subset": sub, "n": n,
                         "count_match": round(gs["count_match"].astype(bool).mean(), 4),
                         "pos0_acc": round(gs["pos0_hit"].astype(bool).mean(), 4),
                         "pos1_6_acc": round(gs["pos1_6_hits"].sum() / (6 * n), 4),
                         "all_correct": round(gs["all_correct"].astype(bool).mean(), 4),
                         "all_correct_lo": round(lo, 4), "all_correct_hi": round(hi, 4),
                         "ms_mean": round(gs["ms"].mean(), 3)})
            if "loc_ok" in gs:
                ok = gs["loc_ok"].astype(bool)
                rows[-1].update({"e2e_count": round((ok & gs["count_match"].astype(bool)).mean(), 4),
                                 "e2e_pos0": round((ok & gs["pos0_hit"].astype(bool)).mean(), 4),
                                 "e2e_pos1_6": round(gs.loc[ok, "pos1_6_hits"].sum() / (6 * n), 4),
                                 "e2e_all": round((ok & gs["all_correct"].astype(bool)).mean(), 4)})
                if "all_correct_gk" in gs:
                    old = gs["all_correct_gk"].astype(bool)
                    rows[-1].update({"all_correct_gk": round(old.mean(), 4), "e2e_all_gk": round((ok & old).mean(), 4)})
    return rows


def _print_table(rows: list[dict], cols: list[str]) -> None:
    print("  ".join(f"{c:>12}" for c in cols))
    for r in rows:
        print("  ".join(f"{r[c]:>12.3f}" if isinstance(r[c], float) else f"{str(r[c]):>12}" for c in cols))


POLY_IOU_THR = 0.5   # ngưỡng IoU đa giác (cùng evaluate.iou_threshold mặc định)
LOC_KS = (1, 3, 5)   # Recall@k báo trong E2/E3 (top_k trong config = 5)


def summarize_localization(df: pd.DataFrame, by: list[str]) -> list[dict]:
    """Gom metric SPEC 9.1 theo `by` × subset (+ ALL). Input: dòng kiểu `localization_rows`.

    Mỗi ảnh = 1 mẫu: top-1 là dòng rank 1 (rank 0 = không có ứng viên). TP nếu top-1 đúng, FP nếu có
    top-1 mà sai, FN nếu không có TP (kể cả không có ứng viên) nên TP + FN = n. Recall@k = có ít nhất
    một dòng rank 1..k đúng. ms = thời gian cả ảnh (lặp ở mọi rank nên lấy dòng đầu của ảnh).
    Cuối kỳ C2b: thêm recall_at_1_lo / _hi (CI 95% bootstrap theo ảnh, seed cố định) và recall_at_1_poly
    (top-1 có IoU đa giác ≥ POLY_IOU_THR; None khi bảng thiếu cột iou_poly hoặc ảnh không có quad thật).
    Output: list dict cột by..., subset, n, tp, fp, fn, precision, recall, f1, recall_at_1/3/5,
    recall_at_1_lo, recall_at_1_hi, recall_at_1_poly, ms_mean.
    """
    img_rows = []
    for key, g in df.groupby(by + ["image_id"], sort=True):
        hit = g[g["rank"] >= 1]
        tp_ranks = hit.loc[hit["is_tp"].astype(bool), "rank"]
        first_tp = int(tp_ranks.min()) if len(tp_ranks) else 0
        r1 = g[g["rank"] == 1]
        if "iou_poly" not in g:            # bảng cũ (giữa kỳ) không có cột này
            poly_ok = None
        elif not len(r1):                  # không ứng viên → sai
            poly_ok = False
        else:
            v = r1["iou_poly"].iloc[0]
            poly_ok = None if pd.isna(v) else bool(v >= POLY_IOU_THR)
        img_rows.append({**dict(zip(by, key[:-1])), "subset": g["subset"].iloc[0],
                         "has_top1": bool((g["rank"] == 1).any()), "top1_ok": first_tp == 1,
                         "first_tp": first_tp, "ms": float(g["ms"].iloc[0]), "top1_poly_ok": poly_ok})
    per = pd.DataFrame(img_rows)
    rows = []
    for key, g in per.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        parts = [(s, g[g["subset"] == s]) for s in SUBSET_ORDER[:-1]] + [("ALL", g)]
        for sub, gs in parts:
            if gs.empty:
                continue
            tp = int(gs["top1_ok"].sum())
            fp = int((gs["has_top1"] & ~gs["top1_ok"]).sum())
            m = prf(tp, fp, len(gs) - tp)
            row = {**dict(zip(by, key)), "subset": sub, "n": len(gs), "tp": tp, "fp": fp,
                   "fn": len(gs) - tp, "precision": round(m["precision"], 4),
                   "recall": round(m["recall"], 4), "f1": round(m["f1"], 4)}
            for k in LOC_KS:
                row[f"recall_at_{k}"] = round(float(((gs["first_tp"] >= 1) & (gs["first_tp"] <= k)).mean()), 4)
            # cuối kỳ C2b: CI 95% bootstrap theo ảnh cho R@1, và R@1 theo IoU đa giác (biển nghiêng)
            _, lo, hi = bootstrap_ci(gs["top1_ok"].astype(float))
            row["recall_at_1_lo"], row["recall_at_1_hi"] = round(lo, 4), round(hi, 4)
            pv = gs["top1_poly_ok"].dropna()
            row["recall_at_1_poly"] = round(float(pv.astype(bool).mean()), 4) if len(pv) == len(gs) else None
            row["ms_mean"] = round(gs["ms"].mean(), 2)
            rows.append(row)
    return rows


def pick_best(rows: list[dict], col: str, split: str = "tune", order: list[str] | None = None) -> str:
    """Giá trị `col` có F1 cao nhất ở dòng subset = ALL của `split`.

    Hòa F1 thì chọn giá trị đứng trước trong `order` (thứ tự cố định theo config/danh sách phương pháp,
    mặc định thứ tự xuất hiện trong `rows`), không phụ thuộc tốc độ nên kết quả không đổi giữa các lần chạy.
    Chọn tham số CHỈ trên tune (SPEC 10: không chọn trên test).
    """
    cand = [r for r in rows if r["subset"] == "ALL" and r["split"] == split]
    if not cand:
        raise ValueError(f"không có dòng ALL của split {split} để chọn {col}")
    seq = list(order) if order is not None else list(dict.fromkeys(r[col] for r in rows))
    return min(cand, key=lambda r: (-r["f1"], seq.index(r[col]) if r[col] in seq else len(seq)))[col]


def _splits(args: argparse.Namespace) -> list[str]:
    """Tune (để chọn) rồi tới split báo cáo; trùng thì chỉ một."""
    return ["tune"] if args.split == "tune" else ["tune", args.split]


def _records(cfg: dict, split: str, limit: int | None, exp: str) -> list[PlateRecord]:
    """Record của split sau --limit; từ chối split qual (không có gt) và danh sách rỗng bằng thông báo rõ."""
    if split == "qual":
        raise SystemExit(f"{exp} cần nhãn bbox/quad nên không chạy được với --split qual (ảnh VN không có gt); "
                         "dùng --split test hoặc tune")
    recs = load_records(cfg, split=split)[:limit]
    if not recs:
        raise SystemExit(f"{exp}: split={split} không có record nào (limit={limit}), kiểm tra data/splits.csv")
    return recs


def choose_from_table(df: pd.DataFrame, col: str, n_tune: int) -> tuple[str, int] | None:
    """Giá trị `col` ở dòng `chosen` của bảng E2/E3, nếu bảng khớp lần chạy hiện tại; không khớp thì None.

    Khớp = có cột split và chosen, có dòng ALL của tune, và mọi dòng ALL của tune đều có n = n_tune (số
    record tune hiện tại sau --limit). Trả (giá trị, n) để người gọi in nguồn của lựa chọn.
    """
    if "split" not in df.columns or "chosen" not in df.columns:
        return None
    tune = df[(df["split"] == "tune") & (df["subset"] == "ALL")]
    if tune.empty or not (tune["n"] == n_tune).all():
        return None
    hit = df[df["chosen"].astype(bool)]
    if hit.empty:
        return None
    return str(hit[col].iloc[0]), int(tune["n"].iloc[0])


def _chosen(cfg: dict, name: str, col: str, runner, args: argparse.Namespace) -> str:
    """Đọc giá trị đã chọn (cột `chosen` = True) từ bảng E2/E3.

    Dùng lại file có sẵn chỉ khi n của dòng ALL tune bằng số record tune hiện tại (choose_from_table);
    thiếu file hoặc không khớp thì chạy lại `runner` (thí nghiệm tiền nhiệm). Luôn in file và n nguồn.
    """
    path = os.path.join(cfg["paths"]["results"], "tables", name)
    n_tune = len(_records(cfg, "tune", args.limit, name))
    exists = os.path.isfile(path)
    got = choose_from_table(pd.read_csv(path), col, n_tune) if exists else None
    if got is None:
        why = f"không khớp lần chạy này (n tune hiện tại = {n_tune})" if exists else "chưa có"
        print(f"{path} {why}, chạy lại thí nghiệm tiền nhiệm")
        runner(cfg, args)
        got = choose_from_table(pd.read_csv(path), col, n_tune)
        if got is None:
            raise RuntimeError(f"{path} vẫn không khớp sau khi chạy lại")
    print(f"chọn {col} = {got[0]} từ {path} (tune n={got[1]})")
    return got[0]


def _load_svm(cfg: dict):
    path = os.path.join(cfg["paths"]["models"], "svm.joblib")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"thiếu {path}; chạy: PYTHONPATH=src python experiments/train_hog_svm.py")
    return load_model(path)


def exp_filters(cfg: dict, args: argparse.Namespace) -> None:
    """E2: so sánh bộ lọc khử nhiễu với localize_edge (P/R/F1, ms/ảnh), ghi tables/e2_filters.csv.

    Chạy trên tune (để chọn) và split báo cáo (cột `split`). Cột `chosen` = True ở denoise có F1 ALL
    cao nhất trên tune; E3 dùng giá trị này.
    """
    dcfgs = {dn: load_config(args.config, {"preprocess": {"denoise": dn}}) for dn in DENOISES}
    table: list[dict] = []
    for split in _splits(args):
        recs = _records(cfg, split, args.limit, "E2")
        print(f"E2 split={split} n={len(recs)} denoise={DENOISES}")
        rows: list[dict] = []
        for i, r in enumerate(recs, 1):
            img = read_image(r.path)
            for dn, dcfg in dcfgs.items():
                with timer() as t:
                    cands = localize_edge(img, dcfg)
                rows += localization_rows(r, cands, t.ms, "edge", dn, cfg)
            if i % 50 == 0 or i == len(recs):
                print(f"  {i}/{len(recs)}")
        table += [{"split": split, **x} for x in summarize_localization(pd.DataFrame(rows), ["method", "denoise"])]
    best = pick_best(table, "denoise", order=DENOISES)
    for x in table:
        x["chosen"] = x["denoise"] == best
    path = os.path.join(cfg["paths"]["results"], "tables", "e2_filters.csv")
    write_csv(table, path)
    print(f"E2 chọn denoise = {best} (F1 cao nhất trên tune)")
    cols = ["split", "denoise", "n", "precision", "recall", "f1", "recall_at_5", "ms_mean"]
    _print_table([x for x in table if x["subset"] == "ALL"], cols)
    print(f"đã ghi {path}")


def exp_localization(cfg: dict, args: argparse.Namespace) -> None:
    """E3: edge, edge_svm, color, ranked (P/R/F1, Recall@k theo subset), ghi tables/e3_localization.csv.

    Denoise = giá trị E2 chọn trên tune. SVM chấm lại đúng danh sách ứng viên của edge, top-1 không lọc
    theo score_threshold (giữ Recall@k). ms edge_svm = localize_edge + chấm SVM. Chạy trên tune và split
    báo cáo; cột `chosen` = True ở method có F1 ALL cao nhất trên tune (E4 dùng), chỉ chọn trong LOC_METHODS:
    các thí nghiệm đọc `chosen` là phần giữa kỳ. color, ranked (cuối kỳ) chạy với denoise của config như
    run_pipeline. SVM và ranker đều đã thấy ảnh tune (ranker: chọn cấu hình), nên số tune lạc quan.
    """
    _records(cfg, args.split, args.limit, "E3")   # từ chối split qual / rỗng trước khi chạy E2
    dn = _chosen(cfg, "e2_filters.csv", "denoise", exp_filters, args)
    dcfg = load_config(args.config, {"preprocess": {"denoise": dn}})
    model, ranker = _load_svm(dcfg), load_pipeline_model("ranker", cfg)
    table: list[dict] = []
    for split in _splits(args):
        recs = _records(cfg, split, args.limit, "E3")
        print(f"E3 split={split} n={len(recs)} denoise={dn}")
        rows: list[dict] = []
        for i, r in enumerate(recs, 1):
            img = read_image(r.path)
            with timer() as t_edge:
                cands = localize_edge(img, dcfg)
            with timer() as t_svm:
                svm = score_candidates(img, cands, model, dcfg)
            rows += localization_rows(r, cands, t_edge.ms, "edge", dn, cfg)
            rows += localization_rows(r, svm, t_edge.ms + t_svm.ms, "edge_svm", dn, cfg)
            rows += final_localization(r, img, ranker, cfg)[0]
            if i % 50 == 0 or i == len(recs):
                print(f"  {i}/{len(recs)}")
        table += [{"split": split, **x} for x in summarize_localization(pd.DataFrame(rows), ["method"])]
    best = pick_best([x for x in table if x["method"] in LOC_METHODS], "method", order=LOC_METHODS)
    for x in table:
        x["denoise"] = cfg["preprocess"]["denoise"] if x["method"] in FINAL_LOC_METHODS else dn
        x["chosen"] = x["method"] == best
    path = os.path.join(cfg["paths"]["results"], "tables", "e3_localization.csv")
    write_csv(table, path)
    print(f"E3 chọn method giữa kỳ = {best} (F1 cao nhất trên tune, trong {LOC_METHODS})")
    cols = ["split", "method", "subset", "n", "precision", "recall", "f1", "recall_at_1", "recall_at_3",
            "recall_at_5", "ms_mean"]
    _print_table(table, cols)
    print(f"đã ghi {path}")


def rectify_image_rows(seg_rows: list[dict], corner: dict[str, float | None], loc_ok: bool,
                       diag: float | None = None, config: str = "giua_ky") -> list[dict]:
    """Dòng E4 của một ảnh. config "giua_ky": từ `segmentation_rows`, giữ binarize = otsu, segmenter = cca
    (SPEC 10 cố định). config "cuoi_ky": từ `final_segmentation_rows`, giữ mọi dòng.

    corner = {crop_method: corner_error hoặc None}, chỉ gắn cho crop_source = pred (crop gt dùng quad
    thật nên không có sai số góc). loc_ok = top-1 định vị đúng (IoU ≥ ngưỡng): khi True, mỗi dòng pred
    được nhân thêm một dòng crop_source = pred_tp, để so bbox/quad trên đúng các ảnh đã định vị được.
    diag: đường chéo biển thật (px), để tính corner_rel = corner_error / diag (so được giữa biển to và nhỏ).
    """
    out = []
    for r in seg_rows:
        if config == "giua_ky" and (r["binarize"] != "otsu" or r["segmenter"] != "cca"):
            continue
        row = {"config": config, **{k: r[k] for k in ("image_id", "subset", "crop_source", "crop_method", "segmenter",
                                                      "n_boxes", "count_match", "pos0_hit", "pos1_6_hits",
                                                      "all_correct", "all_correct_gk", "ms") if k in r}}
        ce = corner.get(r["crop_method"]) if r["crop_source"] == "pred" else None
        row["corner_error"] = ce
        row["corner_rel"] = ce / diag if ce is not None and diag else None
        row["loc_ok"] = r["crop_source"] == "gt" or bool(loc_ok)
        out.append(row)
        if r["crop_source"] == "pred" and loc_ok:
            out.append({**row, "crop_source": "pred_tp"})
    return out


def rectify_table(df: pd.DataFrame) -> list[dict]:
    """Gom E4 theo config × crop_source × crop_method × segmenter × subset (+ ALL): metric 9.3 + corner_error (9.2).

    corner_n / corner_mean / corner_median tính trên các dòng có corner_error (ảnh định vị đúng, có quad).
    """
    keys = ["config", "crop_source", "crop_method", "segmenter"]
    rows = summarize_segmentation(df, keys)
    rows.sort(key=lambda r: r["config"] != "giua_ky")      # giữa kỳ trước, thứ tự còn lại giữ nguyên
    for r in rows:
        g = df[(df[keys] == [r[k] for k in keys]).all(axis=1)]
        if r["subset"] != "ALL":
            g = g[g["subset"] == r["subset"]]
        ce = g["corner_error"].dropna()
        r["corner_n"] = len(ce)
        r["corner_mean"] = round(float(ce.mean()), 2) if len(ce) else None
        r["corner_median"] = round(float(ce.median()), 2) if len(ce) else None
        rel = g["corner_rel"].dropna()
        r["corner_rel_median"] = round(float(rel.median()), 4) if len(rel) else None
    return rows


def _corner_errors(rec: PlateRecord, img: np.ndarray, top1: Candidate, crops: dict[str, str]) -> dict[str, float]:
    """Sai số góc của từng crop. crops: {tên crop: "bbox" (4 góc bbox ngang) hoặc cách nắn}."""
    x1, y1, x2, y2 = top1.bbox
    box = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    return {name: corner_error(box if how == "bbox" else quad_from_candidate(img, top1, how), rec.quad)
            for name, how in crops.items()}


def exp_rectify(cfg: dict, args: argparse.Namespace) -> None:
    """E4: crop bbox vs warp quad (corner_error, count_match, pos acc), ghi tables/e4_rectify.csv.

    Binarize Otsu + CCA cố định. Ứng viên top-1 = method E3 chọn trên tune (denoise của E2). crop_source:
    gt (crop từ bbox/quad thật), pred (top-1, mọi ảnh; cột e2e_* mới tính định vị sai là hỏng), pred_tp
    (chỉ ảnh top-1 đúng IoU ≥ 0.5). corner_error (pixel ảnh gốc, SPEC 9.2): quad pred = quad_from_candidate; với crop
    bbox, quad ngầm là 4 góc bbox pred. Chỉ tính trên ảnh định vị đúng.
    Cột config: "giua_ky" như trên, nắn bằng approxpoly (crop_method = quad). "cuoi_ky" = top-1 của ranked,
    crop bbox / approxpoly / lines × cca / template; so lines + template với giua_ky là so trước / sau, các dòng
    khác tách riêng ảnh hưởng của định vị, nắn và bộ tách. Một giả thuyết; bản có chọn giả thuyết ở E10.
    template luôn trả 7 hộp nên count_match của nó luôn đúng, chỉ so bằng all_correct.
    """
    _records(cfg, args.split, args.limit, "E4")   # từ chối split qual / rỗng trước khi chạy E2/E3
    method = _chosen(cfg, "e3_localization.csv", "method", exp_localization, args)
    dn = _chosen(cfg, "e2_filters.csv", "denoise", exp_filters, args)
    dcfg = midterm_cfg(load_config(args.config, {"preprocess": {"denoise": dn}}))
    model = _load_svm(dcfg) if method == "edge_svm" else None
    ranker = load_pipeline_model("ranker", cfg)
    recs = _records(cfg, args.split, args.limit, "E4")
    print(f"E4 split={args.split} n={len(recs)} giữa kỳ: {method} + {dn}, {MIDTERM_QUAD}, otsu, cca; "
          f"cuối kỳ: ranked, {FINAL_CROPS}")
    rows: list[dict] = []
    for i, r in enumerate(recs, 1):
        img = read_image(r.path)
        cands = localize_edge(img, dcfg)
        if model is not None:
            cands = score_candidates(img, cands, model, dcfg)
        top1 = cands[0] if cands else None
        loc_ok = _top1_ok(r, top1, cfg)
        diag = plate_diag(r.quad)
        corner = _corner_errors(r, img, top1, {"bbox": "bbox", "quad": MIDTERM_QUAD}) if loc_ok else {}
        rows += rectify_image_rows(segmentation_rows(r, img, top1, dcfg), corner, loc_ok, diag)
        cands = localize_ranked(img, ranker, cfg)
        top1 = cands[0] if cands else None
        loc_ok = _top1_ok(r, top1, cfg)
        corner = _corner_errors(r, img, top1, {c: c for c in FINAL_CROPS}) if loc_ok else {}
        final = final_segmentation_rows(r, img, top1, cfg, FINAL_CROPS, ["cca", "template"])
        rows += rectify_image_rows(final, corner, loc_ok, diag, "cuoi_ky")
        if i % 50 == 0 or i == len(recs):
            print(f"  {i}/{len(recs)}")
    table = rectify_table(pd.DataFrame(rows))
    path = os.path.join(cfg["paths"]["results"], "tables", "e4_rectify.csv")
    write_csv(table, path)
    _print_table([t for t in table if t["subset"] == "ALL"],
                 ["config", "crop_source", "crop_method", "segmenter", "n", "corner_n", "corner_mean",
                  "corner_median", "corner_rel_median", "count_match", "all_correct", "e2e_count", "e2e_all",
                  "e2e_all_gk"])
    print(f"đã ghi {path}")


def char_box_rows(cfg: dict, args: argparse.Namespace, bin_m: str) -> dict[tuple[str, str], dict]:
    """SPEC 9.4: P/R/F1 theo hộp ký tự trên các biển đã gán tay (crop gt + quad, binarize bin_m).

    Hộp gán tay nằm trong tọa độ biển nắn từ quad thật nên chỉ tính cho crop_source = gt.
    Cộng dồn TP/FP/FN của mọi biển rồi mới tính P/R/F1 (micro). Output: {(segmenter, subset): {...}}.
    """
    labels = load_char_labels(cfg)
    recs = [r for r in load_records(cfg, split=args.split)[: args.limit] if r.image_id in labels]
    if not recs:
        return {}
    thr = get(cfg, "evaluate.char_iou_threshold", 0.5)
    acc: dict[tuple[str, str], list[int]] = {}
    for r in recs:
        gray = to_gray(rectify(read_image(r.path), r.bbox, r.quad, "quad", cfg))
        for sm in FINAL_SEGMENTERS:
            pred = _segment_gray(gray, bin_m, sm, cfg)
            tp, fp, fn = match_detections([(c.x1, c.y1, c.x2, c.y2) for c in pred],
                                          [(c.x1, c.y1, c.x2, c.y2) for c in labels[r.image_id]], thr)
            for sub in (r.subset, "ALL"):
                a = acc.setdefault((sm, sub), [0, 0, 0, 0])
                a[0] += 1
                a[1] += tp
                a[2] += fp
                a[3] += fn
    out = {}
    for k, (n, tp, fp, fn) in acc.items():
        m = prf(tp, fp, fn)
        out[k] = {"char_n": n, "char_precision": round(m["precision"], 4),
                  "char_recall": round(m["recall"], 4), "char_f1": round(m["f1"], 4)}
    return out


def exp_binarize(cfg: dict, args: argparse.Namespace) -> None:
    """E5: otsu vs adaptive trên crop gt + CCA, ghi tables/e5_binarize.csv.

    Crop gt bằng quad (E5_CROP). Số lấy từ segmentation.csv của E0, chia theo subset.
    """
    df = _segmentation_df(cfg, args)
    df = df[(df["crop_source"] == "gt") & (df["crop_method"] == E5_CROP) & (df["segmenter"] == "cca")]
    rows = summarize_segmentation(df, ["binarize"])
    path = os.path.join(cfg["paths"]["results"], "tables", "e5_binarize.csv")
    write_csv(rows, path)
    print(f"E5 split={args.split}: crop gt + {E5_CROP}, segment cca")
    _print_table(rows, ["binarize", "subset", "n", "count_match", "pos0_acc", "pos1_6_acc", "all_correct"])
    print(f"đã ghi {path}")


def exp_segmentation(cfg: dict, args: argparse.Namespace) -> None:
    """E6: cca, projection, template × crop_source gt/pred (metric 9.3 + 9.4), ghi tables/e6_segmentation.csv.

    Binarize cố định theo cfg["binarize"]["method"] (không chọn lại theo kết quả trên test),
    crop quad. Cột char_* (SPEC 9.4) chỉ có ở crop gt và chỉ khi data/char_labels có biển của split.
    Cột config: "giua_ky" = cca / projection, crop pred từ edge_svm + approxpoly. "cuoi_ky" = template trên crop gt,
    và cả ba bộ tách trên crop pred từ ranked + rectify.quad_method.
    """
    bin_m = cfg["binarize"]["method"]
    df = _segmentation_df(cfg, args)
    df = df[(df["binarize"] == bin_m) & (df["crop_method"] == "quad")]
    final = _segmentation_df(cfg, args, "segmentation_final.csv")
    both = pd.concat([df.assign(config="giua_ky"), final.assign(config="cuoi_ky")], ignore_index=True)
    rows = [r for c in ("giua_ky", "cuoi_ky")
            for r in summarize_segmentation(both[both["config"] == c], ["config", "segmenter", "crop_source"])]
    chars = char_box_rows(cfg, args, bin_m)
    empty = {"char_n": 0, "char_precision": None, "char_recall": None, "char_f1": None}
    for r in rows:
        r.update(chars.get((r["segmenter"], r["subset"]), empty) if r["crop_source"] == "gt" else empty)
    path = os.path.join(cfg["paths"]["results"], "tables", "e6_segmentation.csv")
    write_csv(rows, path)
    print(f"E6 split={args.split}: binarize {bin_m}, giữa kỳ nắn {MIDTERM_QUAD}, cuối kỳ nắn {cfg['rectify']['quad_method']}")
    _print_table(rows, ["config", "segmenter", "crop_source", "subset", "n", "count_match", "pos0_acc",
                        "pos1_6_acc", "all_correct"]
                 + [c for c in ("e2e_count", "e2e_all", "all_correct_gk", "e2e_all_gk") if all(c in r for r in rows)])
    if chars:
        print("SPEC 9.4 (crop gt):")
        for (sm, sub), m in sorted(chars.items()):
            print(f"  {sm:<11}{sub:<10} n={m['char_n']:<3} P={m['char_precision']:.3f} "
                  f"R={m['char_recall']:.3f} F1={m['char_f1']:.3f}")
    else:
        print("SPEC 9.4: chưa có biển nào của split này trong data/char_labels/char_boxes.csv, cột char_* để trống")
    print(f"đã ghi {path}")


# total = đồng hồ riêng bao cả lượt chạy; unaccounted = total - tổng các bước; total_no_ocr để so với giữa kỳ (không có OCR)
RUNTIME_STEPS = ["preprocess", "localize_other", "hog_svm", "localize", "quad", "rectify", "binarize", "segment", "ocr",
                 "unaccounted", "total_edge", "total_no_ocr", "total"]
RUNTIME_FINAL = ("cuoi_ky_1gt", "cuoi_ky")   # cấu hình cuối kỳ đo ở E7, tham số trong E10_CONFIGS


def runtime_table(df: pd.DataFrame) -> list[dict]:
    """Gom thời gian theo config × bước × subset (+ ALL). Input: cột image_id, subset, config, step, ms.

    Output: config, step, subset, n (số ảnh có bước đó), ms_mean, ms_median, ms_p95. Bước theo thứ tự RUNTIME_STEPS.
    """
    rows = []
    for name, by_config in df.groupby("config", sort=False):
        for step in RUNTIME_STEPS:
            d = by_config[by_config["step"] == step]
            for sub in SUBSET_ORDER:
                g = d if sub == "ALL" else d[d["subset"] == sub]
                if g.empty:
                    continue
                rows.append({"config": name, "step": step, "subset": sub, "n": len(g),
                             "ms_mean": round(float(g["ms"].mean()), 2), "ms_median": round(float(g["ms"].median()), 2),
                             "ms_p95": round(float(np.percentile(g["ms"], 95)), 2)})
    return rows


@contextmanager
def _time_preprocess(ms: dict[str, float]):
    """Trong khối with, mỗi lần localize_edge gọi preprocess thì thời gian được cộng vào ms["preprocess"].

    Nhờ vậy đo được tiền xử lý ngay trong lượt chạy thật, không phải gọi thêm một lần để ước lượng.
    """
    real = edge_module.preprocess

    def timed(img, cfg):
        with timer() as t:
            out = real(img, cfg)
        ms["preprocess"] = ms.get("preprocess", 0.0) + t.ms
        return out

    edge_module.preprocess = timed
    try:
        yield
    finally:
        edge_module.preprocess = real


def _runtime_one(img: np.ndarray, cfg: dict, model) -> dict[str, float]:
    """Thời gian (ms) từng bước pipeline giữa kỳ (edge_svm, nắn theo cfg, CCA) trong MỘT lượt chạy trên một ảnh.

    Bước không chạy được thì vắng khỏi dict. localize_other = localize_edge trừ phần preprocess đo ngay bên trong
    chính lần gọi đó (Sobel, nhị phân cạnh, morph, lọc ứng viên, NMS). model = None (E3 chọn edge): bỏ bước hog_svm.
    total đo trực tiếp cả lượt; unaccounted = total - tổng các bước (chi phí của đồng hồ, gọi hàm);
    total_edge = total - hog_svm.
    """
    ms: dict[str, float] = {}
    with timer() as t_all:
        with _time_preprocess(ms), timer() as t:
            cands = localize_edge(img, cfg)
        ms["localize_other"] = t.ms - ms["preprocess"]
        if model is not None:
            with timer() as t:
                cands = score_candidates(img, cands, model, cfg)
            ms["hog_svm"] = t.ms
        if cands:
            top1 = cands[0]
            with timer() as t:
                quad = quad_from_candidate(img, top1, cfg["rectify"]["quad_method"])
            ms["quad"] = t.ms
            with timer() as t:
                gray = to_gray(rectify(img, top1.bbox, quad, "quad", cfg))
            ms["rectify"] = t.ms
            bm = cfg["binarize"]["method"]
            with timer() as t:
                b = clean_binary(ensure_text_white(binarize_plate(gray, bm, cfg["binarize"].get(bm, {}))))
            ms["binarize"] = t.ms
            with timer() as t:
                segment(b, "cca", cfg)
            ms["segment"] = t.ms
    ms["unaccounted"] = t_all.ms - sum(ms.values())
    ms["total_edge"] = t_all.ms - ms.get("hog_svm", 0.0)
    ms["total_no_ocr"] = ms["total"] = t_all.ms
    return ms


def _runtime_final(img: np.ndarray, cfg: dict, models: dict, kw: dict) -> dict[str, float]:
    """Thời gian (ms) từng bước của run_pipeline (STEP_NAMES; rectify gồm tìm 4 góc và warp, segment gồm nhị phân).

    Nhiều giả thuyết thì các bước cộng dồn qua mọi giả thuyết đã thử.
    """
    with timer() as t:
        res = run_pipeline(img, cfg, models, **kw)
    ms = dict(res["ms"])
    ms["unaccounted"] = t.ms - sum(ms.values())
    ms["total_no_ocr"] = t.ms - ms.get("ocr", 0.0)
    ms["total"] = t.ms
    return ms


def machine_name() -> str:
    """Loại CPU, số luồng và hệ điều hành của máy đo. Không ghi tên máy tính hay tên người dùng."""
    cpu = platform.processor() or platform.machine()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        pass
    return f"{cpu}, {os.cpu_count()} luồng, {platform.system()} {platform.release()}"


def exp_runtime(cfg: dict, args: argparse.Namespace) -> None:
    """E7: thời gian từng bước, giữa kỳ và cuối kỳ (ms/ảnh trung bình, trung vị, p95), ghi tables/e7_runtime.csv.

    config "giua_ky": denoise E2 chọn, method E3 chọn (đọc qua _chosen), nắn approxpoly, CCA, không OCR.
    "cuoi_ky_1gt", "cuoi_ky": run_pipeline như E10, có OCR; so với giữa kỳ thì dùng total_no_ocr.
    Mỗi ảnh chạy mọi cấu hình liền nhau, xoay thứ tự theo ảnh để tải máy và xung nhịp ảnh hưởng đều. Ảnh đầu chạy
    thêm một lượt khởi động không tính. Một tiến trình; bilateral và nguồn cạnh / màu của cuối kỳ dùng nhiều luồng.
    Cả hai đều chạy code hiện tại, nên số giữa kỳ khác số đã báo cáo (đo trước đợt tối ưu tốc độ). Số tuyệt đối phụ
    thuộc máy (cột machine). Từng ảnh: predictions/runtime.csv.
    """
    recs = _records(cfg, args.split, args.limit, "E7")
    method = _chosen(cfg, "e3_localization.csv", "method", exp_localization, args)
    dn = _chosen(cfg, "e2_filters.csv", "denoise", exp_filters, args)
    dcfg = midterm_cfg(load_config(args.config, {"preprocess": {"denoise": dn}}))
    svm = _load_svm(dcfg) if method == "edge_svm" else None
    runs: dict[str, Callable] = {"giua_ky": lambda im: _runtime_one(im, dcfg, svm)}
    info = {"giua_ky": {"localizer": method, "quad_method": MIDTERM_QUAD, "segmenter": "cca", "ocr": ""}}
    for name in RUNTIME_FINAL:
        kw = E10_CONFIGS[name]
        models = load_models(cfg, kw["localizer"])
        runs[name] = lambda im, m=models, k=kw: _runtime_final(im, cfg, m, k)
        info[name] = {"localizer": kw["localizer"], "quad_method": kw["quad_method"] or "chọn giả thuyết",
                      "segmenter": kw["segmenter"], "ocr": cfg["ocr"]["method"]}
    machine = machine_name()
    print(f"E7 split={args.split} n={len(recs)} giữa kỳ: {method} + {dn}; máy: {machine}")
    rows: list[dict] = []
    names = list(runs)
    for i, r in enumerate(recs):
        img = read_image(r.path)
        if i == 0:
            for run in runs.values():
                run(img)              # khởi động (nạp thư viện, cache), bỏ
        for name in names[i % len(names):] + names[:i % len(names)]:
            rows += [{"image_id": r.image_id, "subset": r.subset, "config": name, "step": step, "ms": round(v, 4)}
                     for step, v in runs[name](img).items()]
        if (i + 1) % 100 == 0 or i + 1 == len(recs):
            print(f"  {i + 1}/{len(recs)}")
    df = pd.DataFrame(rows)
    df = df.sort_values("config", key=lambda col: col.map(names.index), kind="stable")   # giữa kỳ đứng trước
    out = cfg["paths"]["results"]
    write_csv(rows, os.path.join(out, "predictions", "runtime.csv"))
    table = [{"split": args.split, **t, **info[t["config"]], "machine": machine} for t in runtime_table(df)]
    path = os.path.join(out, "tables", "e7_runtime.csv")
    write_csv(table, path)
    _print_table([t for t in table if t["subset"] == "ALL"], ["config", "step", "n", "ms_mean", "ms_median", "ms_p95"])
    print(f"đã ghi {path}")


E8_SEGMENTER = "projection"        # pipeline tốt nhất của báo cáo; chiếu dọc tách được biển 2 dòng (CCA coi biển 1 dòng)
E8_CHARS = (7, 10)                 # số ký tự hợp lý của một biển VN (7 biển cũ, 8-9 biển thường)
E8_ROWS = 6                        # số ví dụ (hàng) mỗi hình
E8_CROP_W = 480                    # bề rộng hiển thị ảnh gốc đã cắt quanh biển
VN_COLS = ["image_id", "plate_colour", "vehicle", "n_lines", "conditions", "score", "iou", "loc_ok",
           "n_chars_gt", "n_chars_pred", "lines_gt", "lines_pred", "seg_ok_gt", "seg_ok_pred", "aspect",
           "quad_fallback"]
E8_SQUARE = 1.5                    # hộp thật có rộng/cao dưới mức này = biển gần vuông


def _vn_meta(cfg: dict) -> dict[str, dict]:
    """Thẻ mô tả từng ảnh VN từ sources.csv (cùng thư mục annotations VN): image_id -> dict. Thiếu file thì {}."""
    vn = get(cfg, "paths.vn")
    path = os.path.join(os.path.dirname(vn), "sources.csv") if vn else ""
    if not path or not os.path.isfile(path):
        return {}
    df = pd.read_csv(path, dtype=str).fillna("")
    return {r["image_id"]: r for r in df.to_dict("records")}


def _vn_stage(gray: np.ndarray, cfg: dict) -> tuple[np.ndarray, list[CharBox]]:
    """Binarize (cfg) + segment (E8_SEGMENTER) một crop xám. Output: (ảnh nhị phân chữ trắng, hộp ký tự)."""
    bm = cfg["binarize"]["method"]
    b = clean_binary(ensure_text_white(binarize_plate(gray, bm, cfg["binarize"].get(bm, {}))))
    return b, segment(b, E8_SEGMENTER, cfg)


def _seg_plausible(boxes: list[CharBox], n_lines: int) -> bool:
    """Số hộp trong E8_CHARS và số dòng tìm được khớp n_lines. Chỉ là kiểm tra thô (VN không có nhãn ký tự)."""
    return E8_CHARS[0] <= len(boxes) <= E8_CHARS[1] and len({b.line for b in boxes}) == n_lines


def vn_image_result(img: np.ndarray, rec: PlateRecord, cands: list[Candidate], cfg: dict) -> dict:
    """Chạy phần sau định vị của pipeline cho một ảnh VN, trên crop top-1 (pred) và crop bbox thật (gt).

    Pred: quad_from_candidate -> nắn quad -> binarize -> segment. Gt: ảnh VN không có quad nên cắt bbox thật
    (rectify lùi về bbox) -> binarize -> segment; tách lỗi định vị khỏi lỗi tách ký tự.
    quad_fallback: approxpoly phải lùi về minAreaRect (None nếu không có ứng viên).
    Output: dict gồm top1, iou, loc_ok, quad_fallback và, cho mỗi nguồn p thuộc {pred, gt}, rect_<p> (BGR 220×70, None nếu
    pred không có ứng viên), bin_<p>, boxes_<p>.
    """
    thr = get(cfg, "evaluate.iou_threshold", 0.5)
    top1 = cands[0] if cands else None
    v = iou(top1.bbox, rec.bbox) if top1 else 0.0
    out: dict = {"top1": top1, "iou": v, "loc_ok": top1 is not None and v >= thr}
    rect_gt = rectify(img, rec.bbox, None, "bbox", cfg)
    out["rect_gt"] = rect_gt
    out["bin_gt"], out["boxes_gt"] = _vn_stage(to_gray(rect_gt), cfg)
    if top1 is None:
        out.update(rect_pred=None, bin_pred=None, boxes_pred=[], quad_fallback=None)
    else:
        quad = quad_from_candidate(img, top1, cfg["rectify"]["quad_method"])
        rect = rectify(img, top1.bbox, quad, "quad", cfg)
        out["rect_pred"] = rect
        out["quad_fallback"] = approx_falls_back(img, top1)
        out["bin_pred"], out["boxes_pred"] = _vn_stage(to_gray(rect), cfg)
    return out


def vn_row(rec: PlateRecord, meta: dict, res: dict) -> dict:
    """Một dòng e8_vn.csv của ảnh. seg_ok_* = _seg_plausible trên crop gt / pred."""
    top1 = res["top1"]
    return {"image_id": rec.image_id, "plate_colour": meta.get("plate_colour", ""),
            "vehicle": meta.get("vehicle", ""), "n_lines": rec.n_lines,
            "conditions": meta.get("conditions", ""),
            "score": None if top1 is None else round(float(top1.score), 4),
            "iou": round(res["iou"], 4), "loc_ok": bool(res["loc_ok"]),
            "n_chars_gt": len(res["boxes_gt"]), "n_chars_pred": len(res["boxes_pred"]),
            "lines_gt": len({b.line for b in res["boxes_gt"]}),
            "lines_pred": len({b.line for b in res["boxes_pred"]}),
            "seg_ok_gt": _seg_plausible(res["boxes_gt"], rec.n_lines),
            "seg_ok_pred": _seg_plausible(res["boxes_pred"], rec.n_lines),
            "aspect": round((rec.bbox[2] - rec.bbox[0]) / max(1, rec.bbox[3] - rec.bbox[1]), 3),
            "quad_fallback": res["quad_fallback"]}


def vn_groups(df: pd.DataFrame) -> list[dict]:
    """Bảng e8_vn_groups.csv: số ảnh (không phải tỉ lệ) theo nhóm.

    n_cand: có ứng viên; both: vừa định vị đúng vừa tách đạt sơ bộ trên crop pred; square: hộp thật có
    rộng/cao < E8_SQUARE; fallback / fallback_loc_ok: phải lùi về minAreaRect, trên ảnh có ứng viên / ảnh định vị đúng.
    """
    car = df["vehicle"] == "car"
    groups = {"ALL": df["image_id"].notna(), "1 dòng": df["n_lines"] == 1, "2 dòng": df["n_lines"] == 2,
              "ô tô 1 dòng": car & (df["n_lines"] == 1), "ô tô 2 dòng": car & (df["n_lines"] == 2),
              **{f"xe {v}": df["vehicle"] == v for v in sorted(set(df["vehicle"]))},
              **{f"biển {c}": df["plate_colour"] == c for c in sorted(set(df["plate_colour"]))}}
    rows = []
    for name, mask in groups.items():
        g = df[mask]
        ok, seg = g["loc_ok"].astype(bool), g["seg_ok_pred"].astype(bool)
        fb = g["quad_fallback"].map(lambda v: v is not None and v == True)  # noqa: E712  (None / NaN = không có ứng viên)
        rows.append({"group": name, "n": len(g), "n_cand": int(g["quad_fallback"].notna().sum()), "loc_ok": int(ok.sum()),
                     "seg_ok_gt": int(g["seg_ok_gt"].astype(bool).sum()), "seg_ok_pred": int(seg.sum()),
                     "both": int((ok & seg).sum()), "square": int((g["aspect"] < E8_SQUARE).sum()),
                     "fallback": int(fb.sum()), "fallback_loc_ok": int((fb & ok).sum())})
    return rows


def ccpd_fallback_row(cfg: dict, model) -> dict | None:
    """Mốc đối chiếu cho vn_groups: cùng định vị, cùng cách nắn trên CCPD tune (biển xanh).

    Luôn chạy cả tune, không theo --limit. Thiếu ảnh CCPD (chỉ có ảnh VN) thì báo và trả None, E8 vẫn chạy tiếp.
    """
    recs = load_records(cfg, split="tune")
    if not recs or not all(os.path.isfile(r.path) for r in recs):
        print("thiếu ảnh CCPD tune: bỏ dòng đối chiếu trong e8_vn_groups.csv")
        return None
    n_cand = loc = fb = fb_ok = 0
    for r in recs:
        img = read_image(r.path)
        cands = localize_edge(img, cfg)
        if model is not None:
            cands = score_candidates(img, cands, model, cfg)
        if not cands:
            continue
        ok = iou(cands[0].bbox, r.bbox) >= get(cfg, "evaluate.iou_threshold", 0.5)
        back = approx_falls_back(img, cands[0])
        n_cand, loc, fb, fb_ok = n_cand + 1, loc + ok, fb + back, fb_ok + (ok and back)
    return {"group": "CCPD tune", "n": len(recs), "n_cand": n_cand, "loc_ok": int(loc), "fallback": int(fb),
            "fallback_loc_ok": int(fb_ok)}


def summarize_vn(df: pd.DataFrame, by: str) -> list[dict]:
    """Gom e8_vn theo một cột thẻ: n, tỉ lệ loc_ok, seg_ok_gt, seg_ok_pred, trung vị số ký tự gt / pred.

    Chỉ để viết nhận xét định tính, không vào bảng kết quả chính.
    """
    rows = []
    for key, g in df.groupby(by, sort=True):
        rows.append({by: key, "n": len(g), "loc_ok": round(float(g["loc_ok"].astype(bool).mean()), 3),
                     "seg_ok_gt": round(float(g["seg_ok_gt"].astype(bool).mean()), 3),
                     "seg_ok_pred": round(float(g["seg_ok_pred"].astype(bool).mean()), 3),
                     "chars_gt_med": float(g["n_chars_gt"].median()),
                     "chars_pred_med": float(g["n_chars_pred"].median())})
    return rows


def pick_spread(ids: list[str], n: int) -> list[str]:
    """Chọn tối đa n phần tử cách đều trong ids đã sắp (xác định, không ngẫu nhiên)."""
    ids = sorted(ids)
    if len(ids) <= n:
        return ids
    return [ids[int(i)] for i in np.linspace(0, len(ids) - 1, n).round()]


def vn_selections(df: pd.DataFrame) -> dict[str, list[str]]:
    """Tên hình -> image_id các ví dụ (tối đa E8_ROWS). Nhóm rỗng thì bỏ.

    success: định vị đúng và tách hợp lý; loc_fail: top-1 IoU < ngưỡng; seg_fail: định vị đúng nhưng tách
    không hợp lý; two_line: biển 2 dòng (nửa đầu hợp lý, nửa sau không); colour: biển màu (vàng, xanh, đỏ,
    ngoại giao); night: ảnh thẻ night.
    """
    ok, seg = df["loc_ok"].astype(bool), df["seg_ok_pred"].astype(bool)
    two = df["n_lines"] == 2
    two_ids = pick_spread(list(df[two & ok & seg]["image_id"]), E8_ROWS // 2)
    two_ids += pick_spread([i for i in df[two & ~(ok & seg)]["image_id"] if i not in two_ids],
                           E8_ROWS - len(two_ids))
    col_ids: list[str] = []
    for colour, q in (("yellow", 2), ("blue", 1), ("red", 1), ("diplomatic", 2)):
        col_ids += pick_spread(list(df[df["plate_colour"] == colour]["image_id"]), q)
    sel = {"success": pick_spread(list(df[ok & seg]["image_id"]), E8_ROWS),
           "loc_fail": pick_spread(list(df[~ok]["image_id"]), E8_ROWS),
           "seg_fail": pick_spread(list(df[ok & ~seg]["image_id"]), E8_ROWS),
           "two_line": sorted(two_ids), "colour": col_ids,
           "night": pick_spread(list(df[df["conditions"].str.contains("night")]["image_id"]), E8_ROWS)}
    return {k: v for k, v in sel.items() if v}


def filter_figure_pool(df: pd.DataFrame, meta: dict[str, dict], sources: list[str]) -> pd.DataFrame:
    """Giới hạn nhóm ứng viên cho hình minh họa theo cột source của sources.csv (sources rỗng = giữ hết).

    Chỉ ảnh hưởng việc chọn ví dụ vẽ hình; bảng e8_vn.csv và thống kê vẫn tính trên mọi ảnh."""
    if isinstance(sources, str):
        raise ValueError(f"e8.figure_sources phải là danh sách (list), nhận chuỗi {sources!r}; ví dụ [{sources!r}]")
    if not sources:
        return df
    allowed = set(sources)
    out = df[df["image_id"].map(lambda i: meta.get(i, {}).get("source", "") in allowed)]
    if out.empty:
        print(f"CẢNH BÁO: không ảnh nào thuộc nguồn {sorted(allowed)}, hình minh họa sẽ trống (kiểm tra e8.figure_sources)")
    return out


def _scaled_roi(img: np.ndarray, rec: PlateRecord, top1: Candidate | None):
    """Cắt ảnh quanh bbox thật (+ top-1) với lề bằng cạnh dài của biển, co về E8_CROP_W.

    Output: (ảnh BGR đã co, bbox gt mới, Candidate top-1 mới hoặc None) trong tọa độ ảnh đã co.
    """
    h, w = img.shape[:2]
    boxes = [rec.bbox] + ([top1.bbox] if top1 else [])
    m = max(rec.bbox[2] - rec.bbox[0], rec.bbox[3] - rec.bbox[1])
    x1, y1 = max(0, min(b[0] for b in boxes) - m), max(0, min(b[1] for b in boxes) - m)
    x2, y2 = min(w, max(b[2] for b in boxes) + m), min(h, max(b[3] for b in boxes) + m)
    s = E8_CROP_W / (x2 - x1)
    roi = cv2.resize(img[y1:y2, x1:x2], None, fx=s, fy=s,
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)

    def box(b):
        return (int((b[0] - x1) * s), int((b[1] - y1) * s), int((b[2] - x1) * s), int((b[3] - y1) * s))

    cand = None
    if top1 is not None:
        cand = Candidate(bbox=box(top1.bbox), quad=(top1.quad - [x1, y1]) * s, score=top1.score,
                         method=top1.method)
    return roi, box(rec.bbox), cand


def save_vn_figure(items: list[tuple[PlateRecord, dict, dict, np.ndarray]], path: str, title: str) -> None:
    """Lưới hàng = ví dụ, 5 cột: ảnh gốc (GT xanh lá, top-1 đỏ) | nắn quad pred | nhị phân pred |
    hộp ký tự pred | hộp ký tự trên crop bbox thật (GT). items = (record, dòng csv, kết quả, ảnh gốc)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(items)
    fig, axes = plt.subplots(n, 5, figsize=(13, 1.9 * n + 0.6), squeeze=False,
                             gridspec_kw={"width_ratios": [2.4, 1.3, 1.3, 1.3, 1.3]})
    for ax in axes.flat:
        ax.axis("off")
    for ax_row, (rec, row, res, img) in zip(axes, items):
        roi, gt, cand = _scaled_roi(img, rec, res["top1"])
        tag = f"{row['image_id']} · {row['plate_colour']} {row['vehicle']} · {row['n_lines']} dòng"
        ax_row[0].imshow(cv2.cvtColor(draw_candidates(roi, [cand] if cand else [], gt), cv2.COLOR_BGR2RGB))
        ax_row[0].set_title(f"{tag}\nIoU={row['iou']:.2f} ({'đúng' if row['loc_ok'] else 'sai'})",
                            fontsize=7, loc="left")
        if res["rect_pred"] is None:
            ax_row[1].text(0.5, 0.5, "không có ứng viên", ha="center", va="center", fontsize=7)
        else:
            ax_row[1].imshow(cv2.cvtColor(res["rect_pred"], cv2.COLOR_BGR2RGB))
            ax_row[2].imshow(res["bin_pred"], cmap="gray", vmin=0, vmax=255)
            ax_row[3].imshow(cv2.cvtColor(draw_char_boxes(res["rect_pred"], res["boxes_pred"]), cv2.COLOR_BGR2RGB))
        ax_row[1].set_title("nắn quad", fontsize=7)
        ax_row[2].set_title("nhị phân", fontsize=7)
        ax_row[3].set_title(f"pred: {row['n_chars_pred']} ký tự, {row['lines_pred']} dòng", fontsize=7)
        ax_row[4].imshow(cv2.cvtColor(draw_char_boxes(res["rect_gt"], res["boxes_gt"]), cv2.COLOR_BGR2RGB))
        ax_row[4].set_title(f"crop GT: {row['n_chars_gt']} ký tự, {row['lines_gt']} dòng", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def exp_vn_qualitative(cfg: dict, args: argparse.Namespace) -> None:
    """E8: chạy pipeline tốt nhất trên ảnh VN (split qual), lưu ảnh minh họa vào figures/vn/.

    Luôn dùng ảnh VN (--split bị bỏ qua), --limit chỉ giới hạn số ảnh VN. Pipeline như E0: method E3 chọn,
    denoise E2 chọn (cả hai trên tune, đọc qua _chosen), nắn quad kiểu giữa kỳ (approxpoly), binarize theo cfg, segment chiếu dọc
    (E8_SEGMENTER). Chạy thêm trên crop bbox thật để tách lỗi định vị khỏi lỗi tách ký tự. Ảnh VN không có
    nhãn ký tự nên "tách hợp lý" chỉ là kiểm tra thô (_seg_plausible), không phải metric. Ghi
    tables/e8_vn.csv (từng ảnh), tables/e8_vn_groups.csv (số ảnh theo nhóm, kèm dòng CCPD tune để so tần suất lùi
    về minAreaRect) và tối đa 6 hình figures/vn/vn_{success,loc_fail,seg_fail,two_line,colour,night}.png
    (ví dụ chọn đều theo image_id, không ngẫu nhiên).
    """
    recs = load_vn_records(cfg)[: args.limit]
    if not recs:
        raise SystemExit("E8: không có ảnh VN (kiểm tra paths.vn và data/vn_custom/images/)")
    targs = argparse.Namespace(**{**vars(args), "split": "tune", "limit": None})   # nếu phải chạy lại E2/E3 thì chỉ trên tune, không đụng test
    method = _chosen(cfg, "e3_localization.csv", "method", exp_localization, targs)
    dn = _chosen(cfg, "e2_filters.csv", "denoise", exp_filters, targs)
    dcfg = midterm_cfg(load_config(args.config, {"preprocess": {"denoise": dn}}))   # nắn như bản đã báo cáo
    model = _load_svm(dcfg) if method == "edge_svm" else None
    meta = _vn_meta(cfg)
    print(f"E8 n={len(recs)} localize={method} denoise={dn} binarize={cfg['binarize']['method']} "
          f"segment={E8_SEGMENTER}")
    rows: list[dict] = []
    keep: dict[str, tuple] = {}
    for i, r in enumerate(recs, 1):
        img = read_image(r.path)
        cands = localize_edge(img, dcfg)
        if model is not None:
            cands = score_candidates(img, cands, model, dcfg)
        res = vn_image_result(img, r, cands, dcfg)
        row = vn_row(r, meta.get(r.image_id, {}), res)
        rows.append(row)
        keep[r.image_id] = (r, row, res)
        if i % 25 == 0 or i == len(recs):
            print(f"  {i}/{len(recs)}")
    tpath = os.path.join(cfg["paths"]["results"], "tables", "e8_vn.csv")
    write_csv([{k: row[k] for k in VN_COLS} for row in rows], tpath)
    df = pd.DataFrame(rows)
    print(f"loc_ok {int(df['loc_ok'].sum())}/{len(df)}, seg_ok_gt {int(df['seg_ok_gt'].sum())}, "
          f"seg_ok_pred {int(df['seg_ok_pred'].sum())}")
    groups = vn_groups(df)
    ref = ccpd_fallback_row(dcfg, model)
    groups += [ref] if ref else []
    cols = list(groups[0])
    gpath = os.path.join(cfg["paths"]["results"], "tables", "e8_vn_groups.csv")
    write_csv([{c: g.get(c) for c in cols} for g in groups], gpath)
    _print_table([{c: g.get(c) for c in cols} for g in groups], cols)
    for by in ("n_lines", "plate_colour", "vehicle"):
        print(f"-- theo {by}")
        _print_table(summarize_vn(df, by), [by, "n", "loc_ok", "seg_ok_gt", "seg_ok_pred", "chars_gt_med",
                                            "chars_pred_med"])
    titles = {"success": "định vị đúng, tách hợp lý", "loc_fail": "định vị sai (IoU < ngưỡng)",
              "seg_fail": "định vị đúng, tách không hợp lý", "two_line": "biển 2 dòng",
              "colour": "biển màu (vàng, xanh, đỏ, ngoại giao)", "night": "ảnh ban đêm"}
    fdir = os.path.join(cfg["paths"]["results"], "figures", "vn")
    fdf = filter_figure_pool(df, meta, get(cfg, "e8.figure_sources", []))
    print(f"hình minh họa: chọn ví dụ từ {len(fdf)}/{len(df)} ảnh (nguồn {get(cfg, 'e8.figure_sources', []) or 'mọi nguồn'})")
    for name, ids in vn_selections(fdf).items():
        items = [(*keep[i][:2], keep[i][2], read_image(keep[i][0].path)) for i in ids]
        fpath = os.path.join(fdir, f"vn_{name}.png")
        save_vn_figure(items, fpath, f"E8 {titles[name]} (localize={method}+{dn}, segment={E8_SEGMENTER})")
        print(f"đã ghi {fpath}")
    print(f"đã ghi {tpath}, {gpath}")


OCR_METHODS = ["template", "knn", "svm"]
# E10: các cấu hình pipeline đem so; tham số truyền thẳng cho lpr.pipeline.run_pipeline
E10_CONFIGS: dict[str, dict] = {
    # định vị, nắn, tách của giữa kỳ, nối thêm OCR cuối kỳ (giữa kỳ chưa có OCR)
    "giua_ky": {"localizer": "edge_svm", "quad_method": "approxpoly", "segmenter": "cca"},
    # nêu quad_method cụ thể = chỉ một giả thuyết (ứng viên đầu)
    "cuoi_ky_1gt": {"localizer": "ranked", "quad_method": "lines", "segmenter": "template"},
    # quad_method None = chọn giả thuyết theo config, đúng pipeline của app và batch_read
    "cuoi_ky": {"localizer": "ranked", "quad_method": None, "segmenter": "template"},
}
E10_MAIN = "cuoi_ky"
E10_PER_KIND = 4      # số ví dụ mỗi loại trong hình


def _tags(rec: PlateRecord) -> str:
    """Tập nhóm của ảnh, vd. "blur|challenge" (dữ liệu cuối kỳ); dữ liệu giữa kỳ chỉ có một nhóm."""
    return str(rec.meta.get("tags") or rec.subset)


def _tag_parts(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Tách bảng từng ảnh theo nhóm trong cột `tags` + ALL. Ảnh nhiều nhãn được đếm ở mọi nhóm của nó."""
    sets = df["tags"].str.split("|")
    parts = [(s, df[[s in t for t in sets]]) for s in SUBSET_ORDER[:-1]]
    return [(s, g) for s, g in parts if len(g)] + [("ALL", df)]


def ocr_table(df: pd.DataFrame) -> list[dict]:
    """Bảng E9 theo crop_source × method × constrain × nhóm.

    Input: một dòng mỗi ảnh × cấu hình, cột crop_source, method, constrain, tags, text, pred_text ("" = không đọc
    được, tính là sai mọi ô). Output: n (biển), char_acc, acc_pos0 (Hán), acc_pos1_6, plate_acc + CI 95%.
    """
    df = df.copy()
    ok = np.array([[i < len(p) and p[i] == c for i, c in enumerate(g)] for p, g in zip(df["pred_text"], df["text"])])
    df["pos0"], df["pos1_6"], df["char"], df["plate"] = ok[:, 0], ok[:, 1:].mean(1), ok.mean(1), ok.all(1)
    rows = []
    for (src, m, con), g in df.groupby(["crop_source", "method", "constrain"], sort=False):
        for sub, gs in _tag_parts(g):
            acc, lo, hi = bootstrap_ci(gs["plate"].astype(float))
            rows.append({"crop_source": src, "method": m, "constrain": bool(con), "subset": sub, "n": len(gs),
                         "char_acc": round(gs["char"].mean(), 4), "acc_pos0": round(gs["pos0"].mean(), 4),
                         "acc_pos1_6": round(gs["pos1_6"].mean(), 4), "plate_acc": round(acc, 4),
                         "plate_acc_lo": round(lo, 4), "plate_acc_hi": round(hi, 4)})
    return rows


def confusion_table(df: pd.DataFrame) -> list[dict]:
    """Các cặp nhầm (thật → đoán) theo crop_source × method, chỉ dòng có ràng buộc, nhiều nhất trước."""
    rows = []
    for (src, m), g in df[df["constrain"]].groupby(["crop_source", "method"], sort=False):
        wrong = Counter((a, b) for p, t in zip(g["pred_text"], g["text"]) for a, b in zip(t, p) if a != b)
        rows += [{"crop_source": src, "method": m, "gt": a, "pred": b, "n": n} for (a, b), n in wrong.most_common()]
    return rows


def exp_ocr(cfg: dict, args: argparse.Namespace) -> None:
    """E9: OCR template / kNN / SVM, có và không ràng buộc vị trí, ghi tables/e9_ocr.csv, e9_confusion.csv.

    Tách bằng khớp khuôn 7 ô. crop gt = nắn theo quad thật (đo riêng OCR + tách); crop pred = top-1 của
    localize_ranked + rectify.quad_method, một giả thuyết. Ảnh không có ứng viên tính là sai. Model đã học
    trên train-ck (experiments/train_ocr.py), không chọn gì ở đây.
    """
    recs = _records(cfg, args.split, args.limit, "E9")
    ranker = load_pipeline_model("ranker", cfg)
    models = {m: load_pipeline_model(f"ocr_{m}", cfg) for m in OCR_METHODS}
    size = tuple(cfg["rectify"]["plate_size"])
    print(f"E9 split={args.split} n={len(recs)} method={OCR_METHODS}")
    chars: list[np.ndarray] = []                       # 7 ảnh ký tự liền nhau cho mỗi crop đọc được
    crops: list[tuple[PlateRecord, str, bool]] = []    # (ảnh, crop_source, có crop không)
    for i, r in enumerate(recs, 1):
        img = read_image(r.path)
        cands = localize_ranked(img, ranker, cfg)
        pred = quad_from_candidate(img, cands[0], cfg["rectify"]["quad_method"]) if cands else None
        for src, quad in (("gt", r.quad), ("pred", pred)):
            crops.append((r, src, quad is not None))
            if quad is not None:
                gray, binary = normalize_plate(warp_plate(img, quad, size), cfg)
                chars += [crop_char(gray, b) for b in segment(binary, "template", cfg)]
        if i % 50 == 0 or i == len(recs):
            print(f"  {i}/{len(recs)}")
    X, pos = np.stack(chars), list(range(7)) * (len(chars) // 7)
    rows = []
    for name, model in models.items():
        with timer() as t:
            proba = model.predict_proba(X, constrain=False)      # tính một lần, ràng buộc áp sau
        print(f"  {name}: {t.ms / len(X):.2f} ms/ký tự (cả lô)")
        for constrain in (False, True):
            p = model.apply_constraint(proba, pos) if constrain else proba
            labels = [model.classes_[k] for k in p.argmax(1)]
            texts = iter("".join(labels[k:k + 7]) for k in range(0, len(labels), 7))
            for r, src, ok in crops:
                rows.append({"image_id": r.image_id, "subset": r.subset, "tags": _tags(r), "crop_source": src,
                             "method": name, "constrain": constrain, "text": r.text,
                             "pred_text": next(texts) if ok else ""})
    df = pd.DataFrame(rows)
    table = [{"split": args.split, **x} for x in ocr_table(df)]
    res = cfg["paths"]["results"]
    write_csv(rows, os.path.join(res, "predictions", "ocr.csv"))
    write_csv(table, os.path.join(res, "tables", "e9_ocr.csv"))
    conf = [{"split": args.split, **x} for x in confusion_table(df)]
    if conf:
        write_csv(conf, os.path.join(res, "tables", "e9_confusion.csv"))
    _print_table([x for x in table if x["subset"] == "ALL"],
                 ["crop_source", "method", "constrain", "n", "char_acc", "acc_pos0", "acc_pos1_6", "plate_acc",
                  "plate_acc_lo", "plate_acc_hi"])
    print(f"đã ghi {res}/tables/e9_ocr.csv, e9_confusion.csv, {res}/predictions/ocr.csv")


def end_to_end_row(rec: PlateRecord, res: dict, name: str, cfg: dict) -> dict:
    """Một dòng predictions/end_to_end.csv: đúng / sai từng khâu + điều kiện ảnh (cho C6a sensitivity, C6b triage)."""
    v = iou(res["bbox"], rec.bbox) if res["bbox"] is not None else 0.0
    hits = position_hits(res["boxes"], cfg) if res["boxes"] else [False] * 7
    hyp = res.get("hypothesis") or {}
    ok = plate_correct(res["text"], rec.text)
    return {"image_id": rec.image_id, "subset": rec.subset, "tags": _tags(rec), "config": name,
            "status": res["status"], "text": rec.text, "pred_text": res["text"] or "",
            "confidence": round(float(res["confidence"]), 4), "iou": round(v, 4),
            "loc_ok": v >= get(cfg, "evaluate.iou_threshold", 0.5),
            "corner_error": round(corner_error(res["quad"], rec.quad), 2) if res["quad"] is not None else None,
            "seg_ok": count_match(res["boxes"], rec.text) and all(hits),
            "seg_ok_gk": count_match(res["boxes"], rec.text) and all(position_hits(res["boxes"], _midterm_ruler(cfg))),
            "n_boxes": len(res["boxes"]),
            "char_acc": round(char_accuracy(res["text"], rec.text), 4), "plate_ok": ok,
            "accepted": res["status"] == "ok", "accepted_ok": ok and res["status"] == "ok",
            "hyp_candidate": hyp.get("candidate_rank"), "hyp_quad": hyp.get("quad_method"),
            "n_hypotheses": hyp.get("n_hypotheses", 0),
            "plate_w": round(float(np.linalg.norm(rec.quad[1] - rec.quad[0])), 1),
            **{k: rec.meta.get(k) for k in ("tilt_h", "tilt_v", "brightness", "blur")},
            **{f"ms_{s}": round(res["ms"].get(s, 0.0), 2) for s in STEP_NAMES},
            "ms": round(sum(res["ms"].values()), 2)}


def end_to_end_table(df: pd.DataFrame) -> list[dict]:
    """Bảng E10 theo config × nhóm. plate_acc tính trên MỌI ảnh (không theo ngưỡng từ chối).

    plate_loc_acc: đọc đúng VÀ định vị đúng (IoU bbox ≥ ngưỡng). Nhỏ hơn plate_acc một ít vì biển nghiêng có thể
    đọc đúng dù bbox ngang của quad dự đoán khớp kém.
    """
    rows = []
    for name, g in df.groupby("config", sort=False):
        for sub, gs in _tag_parts(g):
            acc, lo, hi = bootstrap_ci(gs["plate_ok"].astype(float))
            n_acc = int(gs["accepted"].sum())
            rows.append({"config": name, "subset": sub, "n": len(gs), "loc_ok": round(gs["loc_ok"].mean(), 4),
                         "seg_ok": round((gs["loc_ok"] & gs["seg_ok"]).mean(), 4),
                         "char_acc": round(gs["char_acc"].mean(), 4), "plate_acc": round(acc, 4),
                         "plate_acc_lo": round(lo, 4), "plate_acc_hi": round(hi, 4),
                         "plate_loc_acc": round((gs["loc_ok"] & gs["plate_ok"]).mean(), 4),
                         "accept_rate": round(n_acc / len(gs), 4),
                         "acc_on_accepted": round(int(gs["accepted_ok"].sum()) / n_acc, 4) if n_acc else None,
                         "ms_mean": round(gs["ms"].mean(), 1), "ms_p95": round(float(np.percentile(gs["ms"], 95)), 1)})
    return rows


def pick_examples(df: pd.DataFrame, k: int) -> dict[str, list[str]]:
    """image_id ví dụ cho mỗi loại kết quả của một cấu hình, trải đều theo thứ tự ảnh (không chọn tay)."""
    kinds = {"đọc đúng": df["accepted_ok"], "từ chối": df["status"] == "rejected",
             "nhận nhưng sai": df["accepted"] & ~df["plate_ok"]}
    return {name: pick_spread(list(df.loc[m, "image_id"]), k) for name, m in kinds.items()}


def save_end_to_end_figure(df: pd.DataFrame, recs: dict[str, PlateRecord], keep: dict[str, dict], path: str,
                           title: str) -> None:
    """Lưới ví dụ: mỗi hàng một loại kết quả, mỗi ô là ảnh cắt quanh biển có bbox (đỏ), quad (xanh lá), chuỗi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = {k: v for k, v in pick_examples(df, E10_PER_KIND).items() if v}
    if not picks:                          # --limit quá nhỏ: không có ví dụ loại nào
        print("không có ví dụ nào để vẽ hình")
        return
    by_id = df.set_index("image_id")
    # DejaVu không có chữ Hán: lùi về font CJK có sẵn trên máy
    with plt.rc_context({"font.family": ["DejaVu Sans", "Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]}):
        fig, axes = plt.subplots(len(picks), E10_PER_KIND, figsize=(4 * E10_PER_KIND, 3.4 * len(picks)), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for row, (kind, ids) in zip(axes, picks.items()):
            for ax, i in zip(row, ids):
                res, r, d = keep[i], recs[i], by_id.loc[i]
                img = read_image(r.path)
                th = max(2, img.shape[1] // 300)
                x1, y1, x2, y2 = (int(v) for v in res["bbox"])
                cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), (0, 0, 255), th)
                cv2.polylines(img, [np.round(res["quad"]).astype(np.int32)], True, (0, 255, 0), th)
                bx = (min(x1, r.bbox[0]), min(y1, r.bbox[1]), max(x2, r.bbox[2]), max(y2, r.bbox[3]))
                pad = (bx[2] - bx[0]) // 3
                roi = img[max(0, bx[1] - pad):bx[3] + pad, max(0, bx[0] - pad):bx[2] + pad]
                ax.imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
                ax.set_title(f"{kind} ({d['confidence']:.2f})\nđọc {d['pred_text']}  thật {d['text']}", fontsize=10)
        fig.suptitle(title)
        fig.tight_layout()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=110)
        plt.close(fig)


def no_plate_table(rows: list[dict]) -> dict:
    """Báo nhầm trên ảnh không có biển: đọc ra và NHẬN một chuỗi là báo nhầm; từ chối / không thấy là đúng."""
    n = len(rows)
    fa, lo, hi = bootstrap_ci([float(r["status"] == "ok") for r in rows])
    return {"n": n, "false_accept": round(fa, 4), "false_accept_lo": round(lo, 4), "false_accept_hi": round(hi, 4),
            **{s: sum(r["status"] == s for r in rows) for s in STATUSES}}


def exp_end_to_end(cfg: dict, args: argparse.Namespace) -> None:
    """E10: ảnh → chuỗi 7 ký tự, giữa kỳ + OCR so với cuối kỳ, ghi tables/e10_end_to_end.csv.

    Mọi cấu hình (E10_CONFIGS) gọi lpr.pipeline.run_pipeline với OCR và ngưỡng từ chối trong config. Từng ảnh ghi
    predictions/end_to_end.csv để C6 không phải chạy lại test. Split test_ck: chạy thêm ảnh không biển (np), ghi
    tables/e10_no_plate.csv. Hình: figures/e10_examples.png. Thời gian đo một tiến trình, chỉ so các cấu hình
    với nhau (đo xen kẽ trên cùng ảnh); số tuyệt đối phụ thuộc máy.
    """
    recs = _records(cfg, args.split, args.limit, "E10")
    models = {n: load_models(cfg, kw["localizer"]) for n, kw in E10_CONFIGS.items()}
    print(f"E10 split={args.split} n={len(recs)} config={list(E10_CONFIGS)}")
    rows: list[dict] = []
    keep: dict[str, dict] = {}
    for i, r in enumerate(recs, 1):
        img = read_image(r.path)
        for name, kw in E10_CONFIGS.items():
            if i == 1:
                run_pipeline(img, cfg, models[name], **kw)      # khởi động (cache), không tính giờ
            res = run_pipeline(img, cfg, models[name], **kw)
            rows.append(end_to_end_row(r, res, name, cfg))
            if name == E10_MAIN:
                keep[r.image_id] = {"bbox": res["bbox"], "quad": res["quad"]}
        if i % 50 == 0 or i == len(recs):
            print(f"  {i}/{len(recs)}")
    df = pd.DataFrame(rows)
    out = cfg["paths"]["results"]
    write_csv(rows, os.path.join(out, "predictions", "end_to_end.csv"))
    table = [{"split": args.split, **x} for x in end_to_end_table(df)]
    write_csv(table, os.path.join(out, "tables", "e10_end_to_end.csv"))
    _print_table(table, ["config", "subset", "n", "loc_ok", "seg_ok", "char_acc", "plate_acc", "plate_acc_lo",
                         "plate_acc_hi", "accept_rate", "acc_on_accepted", "ms_mean"])
    main_df = df[df["config"] == E10_MAIN]
    save_end_to_end_figure(main_df, {r.image_id: r for r in recs}, keep, os.path.join(out, "figures", "e10_examples.png"),
                           f"E10 ví dụ ({args.split}, n={len(recs)}): đỏ = bbox, xanh lá = 4 góc, (độ tin cậy)")
    print(f"đã ghi {out}/tables/e10_end_to_end.csv, {out}/predictions/end_to_end.csv, {out}/figures/e10_examples.png")

    np_images = load_no_plate_images(cfg, args.split)[: args.limit]
    if not np_images:
        return
    np_rows = []
    for name, kw in E10_CONFIGS.items():
        for image_id, path in np_images:
            res = run_pipeline(read_image(path), cfg, models[name], **kw)
            np_rows.append({"image_id": image_id, "config": name, "status": res["status"],
                            "pred_text": res["text"] or "", "confidence": round(float(res["confidence"]), 4)})
    write_csv(np_rows, os.path.join(out, "predictions", "no_plate.csv"))
    np_table = [{"split": args.split, "config": n, **no_plate_table([r for r in np_rows if r["config"] == n])}
                for n in E10_CONFIGS]
    write_csv(np_table, os.path.join(out, "tables", "e10_no_plate.csv"))
    _print_table(np_table, ["config", "n", "false_accept", "false_accept_lo", "false_accept_hi", *STATUSES])
    print(f"đã ghi {out}/tables/e10_no_plate.csv, {out}/predictions/no_plate.csv")


# E11 (C6a): điều kiện ảnh → (nhãn trục x, tên file hình). Thứ tự nhóm luôn từ giá trị thấp lên cao.
SENS_CONDITIONS: dict[str, tuple[str, str]] = {
    "plate_w": ("Độ rộng biển (px): nhỏ → lớn", "width"),
    "tilt_deg": ("Độ nghiêng của biển (độ): thẳng → nghiêng", "tilt"),
    "brightness": ("Mã độ sáng CCPD: tối → sáng", "brightness"),
    "blur": ("Mã độ mờ CCPD: mờ → nét", "blur"),
}
# độ đo → (cấu hình E10 lấy số, nhãn, màu). R@1 lấy theo ứng viên đầu của bộ xếp hạng (như E3), không theo
# giả thuyết được chọn.
SENS_METRICS: dict[str, tuple[str, str, str]] = {
    "r_at_1": ("cuoi_ky_1gt", "Tìm đúng biển (R@1)", "#257de0"),
    "ok": ("cuoi_ky", "Tìm đúng và tách đúng 7/7", "#f47230"),
    "plate_acc": ("cuoi_ky", "Đọc đúng trọn biển", "#00b894"),
}
SENS_BINS = 4


def plate_tilt(quad: np.ndarray) -> float:
    """Độ nghiêng (độ) của biển: độ lệch lớn hơn giữa cặp cạnh ngang so với phương ngang và cặp cạnh dọc so với
    phương dọc. Tính từ quad thật (TL, TR, BR, BL).

    Không dùng mã tilt_h / tilt_v của CCPD: mã 0 và 90 cùng nghĩa là không nghiêng nên không xếp thứ tự được.
    """
    tl, tr, br, bl = np.asarray(quad, dtype=float)
    horizontal = [np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])) for a, b in ((tl, tr), (bl, br))]
    vertical = [np.degrees(np.arctan2(a[0] - b[0], b[1] - a[1])) for a, b in ((tl, bl), (tr, br))]
    return float(max(abs(np.mean(horizontal)), abs(np.mean(vertical))))


def sensitivity_data(df: pd.DataFrame, recs: list[PlateRecord]) -> pd.DataFrame:
    """Một dòng mỗi ảnh: 4 điều kiện + 3 độ đo (bool), từ predictions/end_to_end.csv của E10 trên đúng `recs`."""
    main = df[df["config"] == E10_MAIN].set_index("image_id")
    top1 = df[df["config"] == SENS_METRICS["r_at_1"][0]].set_index("image_id").loc[main.index]
    out = main[["plate_w", "brightness", "blur"]].copy()
    out["tilt_deg"] = pd.Series({r.image_id: plate_tilt(r.quad) for r in recs})
    out["r_at_1"] = top1["loc_ok"].astype(bool)
    out["ok"] = main["loc_ok"].astype(bool) & main["seg_ok"].astype(bool)
    out["plate_acc"] = main["plate_ok"].astype(bool)
    return out


def sensitivity_tables(data: pd.DataFrame, n_bins: int = SENS_BINS) -> tuple[list[dict], list[dict]]:
    """(bảng theo nhóm, bảng chênh lệch) của mọi điều kiện × độ đo.

    Nhóm = tứ phân vị của điều kiện trên chính split này (ảnh cùng giá trị luôn cùng nhóm). Bảng chênh lệch:
    nhóm cao nhất − nhóm thấp nhất, CI 95% bootstrap hai mẫu độc lập; CI không chứa 0 thì coi là có khác biệt.
    """
    rows, diffs = [], []
    for cond in SENS_CONDITIONS:
        if data[cond].nunique() < 2:            # qcut trả toàn NaN khi mọi ảnh cùng giá trị
            groups = [data]
        else:
            groups = [g for _, g in data.groupby(pd.qcut(data[cond], n_bins, labels=False, duplicates="drop"))]
        for k, g in enumerate(groups, 1):
            for metric in SENS_METRICS:
                m, lo, hi = bootstrap_ci(g[metric].astype(float))
                rows.append({"condition": cond, "bin": k, "lo": round(float(g[cond].min()), 1),
                             "hi": round(float(g[cond].max()), 1), "n": len(g), "metric": metric,
                             "value": round(m, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
        if len(groups) < 2:
            continue
        rng = np.random.default_rng(42)
        for metric in SENS_METRICS:
            a, b = (g[metric].to_numpy(float) for g in (groups[0], groups[-1]))
            boot = [v[rng.integers(0, len(v), (2000, len(v)))].mean(1) for v in (a, b)]
            lo, hi = np.quantile(boot[1] - boot[0], [0.025, 0.975])
            diffs.append({"condition": cond, "metric": metric, "low_bin": round(a.mean(), 4),
                          "high_bin": round(b.mean(), 4), "diff": round(b.mean() - a.mean(), 4),
                          "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
                          "differs": bool(lo > 0 or hi < 0)})
    return rows, diffs


def _spread(values: list[float], gap: float) -> list[float]:
    """Đẩy các tung độ cách nhau ít nhất `gap` (giữ thứ tự) để nhãn không đè nhau."""
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return list(out - max(0.0, out.max() - 1.02))


def save_sensitivity_figure(rows: list[dict], cond: str, path: str, title: str) -> None:
    """Một hình cho một điều kiện: 3 độ đo theo nhóm tứ phân vị, vạch dọc là CI 95%."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame([r for r in rows if r["condition"] == cond])
    ink, muted = "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    bins = df.drop_duplicates("bin").sort_values("bin")
    ends = []
    for j, (metric, (_, label, colour)) in enumerate(SENS_METRICS.items()):
        g = df[df["metric"] == metric].sort_values("bin")
        x = g["bin"].to_numpy(float) + (j - 1) * 0.06          # lệch nhẹ để vạch CI không chồng nhau
        ax.vlines(x, g["ci_lo"], g["ci_hi"], color=colour, lw=1.5, alpha=0.55)
        ax.plot(x, g["value"], color=colour, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=label)
        ends.append((label, float(g["value"].iloc[-1])))
    for (label, v), y in zip(ends, _spread([v for _, v in ends], 0.075)):
        ax.text(len(bins) + 0.17, y, f"{label}: {v:.2f}", color=ink, fontsize=9.5, va="center")
    fmt = (lambda v: f"{v:.1f}") if cond == "tilt_deg" else (lambda v: f"{v:.0f}")
    ax.set_xticks(bins["bin"], [f"{fmt(b.lo)}–{fmt(b.hi)}\n(n = {b.n})" for b in bins.itertuples()])
    ax.set_xlim(0.7, len(bins) + 0.12)
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xlabel(SENS_CONDITIONS[cond][0], color=ink)
    ax.set_ylabel("Tỉ lệ ảnh", color=ink)
    ax.set_title(title, loc="left", color=ink, fontsize=12)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=3, frameon=False, fontsize=9, labelcolor=ink)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def exp_sensitivity(cfg: dict, args: argparse.Namespace) -> None:
    """E11: độ nhạy theo cỡ biển, độ nghiêng, độ sáng, độ mờ (C6a), ghi tables/e11_sensitivity.csv và 4 hình.

    Chỉ đọc predictions/end_to_end.csv của E10, không chạy lại pipeline (test chỉ chạy một lần). Mỗi điều kiện
    chia tứ phân vị; đo R@1, `ok` (tìm đúng và tách đúng 7/7), plate acc kèm CI 95%. Các điều kiện có thể đi
    cùng nhau trong dữ liệu nên đây là tương quan, không tách riêng nguyên nhân.
    """
    out = cfg["paths"]["results"]
    src = os.path.join(out, "predictions", "end_to_end.csv")
    limit = f" --limit {args.limit}" if args.limit else ""
    hint = f"Chạy trước: python experiments/run_all.py --exp end_to_end --split {args.split}{limit} --config {args.config}"
    if not os.path.isfile(src):
        raise SystemExit(f"Thiếu {src}. {hint}")
    recs = _records(cfg, args.split, args.limit, "E11")
    df = pd.read_csv(src, dtype={"image_id": str})
    if set(df["image_id"]) != {r.image_id for r in recs}:
        raise SystemExit(f"{src} không phải của split / limit này. {hint}")
    data = sensitivity_data(df, recs)
    rows, diffs = sensitivity_tables(data)
    write_csv([{"split": args.split, **r} for r in rows], os.path.join(out, "tables", "e11_sensitivity.csv"))
    write_csv([{"split": args.split, **r} for r in diffs], os.path.join(out, "tables", "e11_sensitivity_diff.csv"))
    print(f"E11 split={args.split} n={len(data)}")
    _print_table(rows, ["condition", "bin", "lo", "hi", "n", "metric", "value", "ci_lo", "ci_hi"])
    print("nhóm cao nhất − nhóm thấp nhất:")
    _print_table(diffs, ["condition", "metric", "low_bin", "high_bin", "diff", "ci_lo", "ci_hi", "differs"])
    for cond, (label, name) in SENS_CONDITIONS.items():
        save_sensitivity_figure(rows, cond, os.path.join(out, "figures", f"e11_sens_{name}.png"),
                                f"Độ chính xác theo {label.split(' (')[0].split(':')[0].lower().replace('ccpd', 'CCPD')}"
                                f" ({args.split}, n = {len(data)})")
    print(f"đã ghi {out}/tables/e11_sensitivity.csv, e11_sensitivity_diff.csv, {out}/figures/e11_sens_*.png")


EXPERIMENTS: dict[str, Callable[[dict, argparse.Namespace], None]] = {
    "predict": exp_predict,
    "color": exp_color,
    "filters": exp_filters,
    "localization": exp_localization,
    "rectify": exp_rectify,
    "binarize": exp_binarize,
    "segmentation": exp_segmentation,
    "runtime": exp_runtime,
    "vn_qualitative": exp_vn_qualitative,
    "ocr": exp_ocr,
    "end_to_end": exp_end_to_end,
    "sensitivity": exp_sensitivity,
}


# Model (tên file trong paths.models, không đuôi) từng thí nghiệm có thể cần; "ocr" = bộ OCR của ocr.method.
# Thí nghiệm không có ở đây chỉ dùng ảnh hoặc đọc CSV. Chạy riêng mà thiếu CSV của thí nghiệm tiền nhiệm thì
# model của thí nghiệm đó do hàm nạp kiểm; `--exp all` luôn đủ vì gồm mọi thí nghiệm.
EXP_MODELS: dict[str, list[str]] = {
    "predict": ["svm", "ranker"], "localization": ["svm", "ranker"], "rectify": ["svm", "ranker"],
    "runtime": ["svm", "ranker", "ocr"], "vn_qualitative": ["svm"], "ocr": ["ranker", *(f"ocr_{m}" for m in OCR_METHODS)],
    "end_to_end": ["svm", "ranker", "ocr"],
}
TEST_CONFIGS = {"test": "config/test_gk.yaml", "test_ck": "config/test_ck.yaml"}


def check_split_config(cfg: dict, split: str) -> None:
    """Dừng nếu config không dành cho split này (khóa report_split), trước khi chạy hay ghi bất cứ gì.

    test và test_ck phải dùng config riêng (TEST_CONFIGS) để không ghi đè nhau hay ghi đè kết quả tune; config của một
    tập test cũng không dùng cho split khác. Config không có report_split (default.yaml) dùng cho tune và qual.
    """
    want = cfg.get("report_split")
    if want is None and split in TEST_CONFIGS:
        raise SystemExit(f"--split {split} phải chạy với --config {TEST_CONFIGS[split]} để kết quả nằm ở thư mục riêng "
                         "(chưa chạy gì). Muốn thử thì dùng --split tune.")
    if want is not None and want != split:
        raise SystemExit(f"config này chỉ dùng cho --split {want}, đang chạy --split {split} (chưa chạy gì)")


def check_models(cfg: dict, names: list[str]) -> None:
    """Dừng trước khi chạy nếu thiếu file model của bất kỳ thí nghiệm nào trong names, kèm lệnh dựng từng file."""
    need = {f"ocr_{cfg['ocr']['method']}" if m == "ocr" else m for n in names for m in EXP_MODELS.get(n, [])}
    missing = [m for m in sorted(need) if not os.path.isfile(os.path.join(cfg["paths"]["models"], f"{m}.joblib"))]
    if missing:
        lines = [f"  {cfg['paths']['models']}/{m}.joblib: python {MODEL_SCRIPT[m]}" for m in missing]
        raise SystemExit("thiếu model (chưa chạy gì), dựng bằng:\n" + "\n".join(lines))


def main() -> None:
    """CLI: --exp <tên>|all [--split test] [--limit N] [--config ...] [--list]."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default=None, help="tên thí nghiệm hoặc 'all'")
    ap.add_argument("--split", default="test", choices=["tune", "test", "qual", "test_ck"])
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N ảnh đầu để thử nhanh")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--list", action="store_true", help="in danh sách thí nghiệm")
    args = ap.parse_args()

    if args.list:
        for i, (name, fn) in enumerate(EXPERIMENTS.items()):
            doc = (fn.__doc__ or "").strip().splitlines()[0]
            print(f"E{i}  {name:<15} {doc}")
        return
    if not args.exp:
        ap.error("cần --exp <tên>|all hoặc --list")
    names = list(EXPERIMENTS) if args.exp == "all" else [args.exp]
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        ap.error(f"không có thí nghiệm {unknown}; xem --list")

    cfg = load_config(args.config)
    check_split_config(cfg, args.split)
    check_models(cfg, names)
    print(f"config={args.config} split={args.split} kết quả: {cfg['paths']['results']}")
    for name in names:
        print(f"== {name} ==")
        EXPERIMENTS[name](cfg, args)


if __name__ == "__main__":
    main()
