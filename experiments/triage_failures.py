# OWNER: A
"""Triage lỗi theo bước (SPEC 2.3): mỗi ảnh gán đúng MỘT bước lỗi chính, cho ba cấu hình (#66).

    giua_ky_cca         cấu hình đã báo cáo giữa kỳ (định vị E3 chọn, nắn approxpoly, Otsu, CCA)
    giua_ky_projection  như trên, tách bằng projection
    cuoi_ky             pipeline cuối kỳ đầy đủ (ranked, chọn giả thuyết, template)

Đọc kết quả trong thư mục của config: predictions/localization.csv, segmentation.csv, segmentation_final.csv (E0) và
end_to_end.csv (E10). Chỉ chạy lại định vị giữa kỳ để lấy sai số góc, và vài ảnh để vẽ lưới; cấu hình cuối kỳ lấy
số từ E10, không chạy lại.

Bước lỗi (loại trừ nhau, theo thứ tự pipeline), cùng quy tắc cho mọi cấu hình:
    loc_no_candidate  không ứng viên nào trong top_k đạt IoU >= ngưỡng (kèm nhãn phụ gt_too_small /
                      gt_too_large / other theo area_ratio của bbox thật)
    loc_rank          có ứng viên đúng nhưng ứng viên được dùng thì sai (giữa kỳ: hạng 1; cuối kỳ: của giả thuyết
                      được chọn, có thể là hạng 2)
    rectify           ứng viên đúng, sai số góc quad > ngưỡng, và không đủ hộp hoặc không khớp khuôn
    segment_count     ứng viên đúng, nắn ổn, số hộp ký tự != 7 (template luôn ra 7 hộp nên cuối kỳ không có)
    segment_position  đủ 7 hộp nhưng có vị trí không trúng khuôn
    ok                ứng viên đúng, đủ hộp và khớp khuôn (chưa xét đọc đúng chữ hay không)

Ngưỡng sai số góc: phân vị 95 của corner_error trên các ảnh tune mà giua_ky_cca đạt ok, chấm bằng khuôn giữa kỳ.
Một ngưỡng dùng chung cho mọi cấu hình và cả hai khuôn. Đây chỉ là quy ước chẩn đoán để chia nhóm, không chứng minh
nguyên nhân của từng ảnh.

Khuôn chấm (cột ruler): gk = khuôn giữa kỳ, ck = khuôn đo lại cuối kỳ. Chỉ so các cấu hình trong cùng một khuôn.

Output trong tables/: triage_{stage_counts,gt_vs_pred,loc_subtags,stage_meta,per_image,thresholds}.csv cho giua_ky_cca
với khuôn gk (bảng của báo cáo giữa kỳ); triage_compare{,_gt_vs_pred,_per_image}.csv cho mọi cấu hình × khuôn;
triage_transition.csv (giua_ky_cca → cuoi_ky theo từng ảnh); triage_reading.csv (đọc đúng biển theo bước lỗi).
Ảnh: failures/<bước>/ (giua_ky_cca), failures/cuoi_ky/<bước>/, figures/triage_stages.png, figures/triage_compare.png.

Ví dụ:
    PYTHONPATH=src python experiments/triage_failures.py --split tune
    PYTHONPATH=src python experiments/triage_failures.py --config config/test_gk.yaml                    # Mốc 3
    PYTHONPATH=src python experiments/triage_failures.py --config config/test_ck.yaml --split test_ck    # Mốc 3
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all  # noqa: E402  (chỉ import hàm, không sửa)

from lpr.binarize import binarize_plate, clean_binary, ensure_text_white
from lpr.config import get, load_config
from lpr.data.dataset import load_records
from lpr.evaluate import iou
from lpr.io_utils import ensure_dir, read_image, write_image
from lpr.localize.edge import localize_edge
from lpr.localize.hog_svm import score_candidates
from lpr.localize.ranker import localize_ranked
from lpr.pipeline import load_models, run_pipeline
from lpr.preprocess import to_gray
from lpr.rectify import corner_error, quad_from_candidate, rectify
from lpr.segment import segment
from lpr.types import Candidate, PlateRecord
from lpr.visualize import draw_candidates, draw_char_boxes, save_comparison

STAGES = ["loc_no_candidate", "loc_rank", "rectify", "segment_count", "segment_position", "ok"]
GT_STATUSES = ["ok", "segment_count", "segment_position"]
SUBTAGS = ["gt_too_small", "gt_too_large", "other"]
SUBSETS = ["base", "blur", "challenge", "db", "tilt", "ALL"]   # luôn có trong bảng; test_ck thêm fn, rotate, weather
CONFIGS = ["giua_ky_cca", "giua_ky_projection", "cuoi_ky"]
CONFIG_LABELS = {"giua_ky_cca": "giữa kỳ\nCCA", "giua_ky_projection": "giữa kỳ\nprojection", "cuoi_ky": "cuối kỳ\n"}
RULERS = {"gk": "all_correct_gk", "ck": "all_correct"}         # khuôn chấm -> cột đúng / sai
FINAL_RULER = "ck"       # khuôn dùng để chọn ảnh lưới của cuoi_ky
META = ["tilt_h", "tilt_v", "brightness", "blur"]
CORNER_PCT = 95          # phân vị tune làm ngưỡng sai số góc
MAX_EXAMPLES = 12        # số ảnh tối đa mỗi bước trong results/failures/
IMG_W = 480              # bề rộng ảnh gốc thu nhỏ trong lưới debug


# ---------------------------------------------------------------- hàm thuần (có test)

def classify_segment(count_ok: bool, all_correct: bool) -> str:
    """Trạng thái tách ký tự của một crop: ok | segment_count | segment_position."""
    if all_correct:
        return "ok"
    return "segment_position" if count_ok else "segment_count"


def loc_subtag(area_ratio: float, lo: float, hi: float) -> str:
    """Nhãn phụ cho loc_no_candidate: bbox thật nằm ngoài khoảng area_ratio của bộ lọc ứng viên không?"""
    if area_ratio < lo:
        return "gt_too_small"
    if area_ratio > hi:
        return "gt_too_large"
    return "other"


def classify_stage(any_tp: bool, top1_tp: bool, corner_err: float | None, corner_thr: float,
                   count_ok: bool, all_correct: bool) -> str:
    """Bước lỗi chính của một ảnh (pipeline order, SPEC 2.3).

    any_tp: có ứng viên IoU >= ngưỡng trong top_k. top1_tp: ứng viên hạng 1 đúng. corner_err: sai số góc
    quad top-1 (pixel), None hoặc NaN khi không tính được. count_ok, all_correct: kết quả tách ký tự trên crop pred.
    Ảnh top-1 sai không bao giờ là ok, kể cả khi crop sai vị trí vô tình tách đúng.
    """
    if not any_tp:
        return "loc_no_candidate"
    if not top1_tp:
        return "loc_rank"
    if all_correct:
        return "ok"
    if corner_err is not None and corner_err > corner_thr:
        return "rectify"
    return classify_segment(count_ok, all_correct)


# ---------------------------------------------------------------- dựng dữ liệu

def _image_summary(loc: pd.DataFrame) -> pd.DataFrame:
    """Mỗi ảnh: any_tp, top1_tp, best_rank (hạng thấp nhất đúng, 0 nếu không có), n_cands."""
    rows = []
    for iid, g in loc.groupby("image_id", sort=True):
        tp = g[g["is_tp"].astype(bool) & (g["rank"] > 0)]
        rows.append({"image_id": iid, "any_tp": not tp.empty,
                     "top1_tp": bool((tp["rank"] == 1).any()),
                     "best_rank": int(tp["rank"].min()) if not tp.empty else 0,
                     "n_cands": int((g["rank"] > 0).sum())})
    return pd.DataFrame(rows)


def _top1(img: np.ndarray, cfg: dict, method: str, model) -> tuple[list[Candidate], Candidate | None]:
    cands = localize_edge(img, cfg)
    if method == "edge_svm":
        cands = score_candidates(img, cands, model, cfg)
    return cands, (cands[0] if cands else None)


def corner_threshold(cfg: dict, args: argparse.Namespace, method: str, model) -> tuple[float, dict]:
    """Ngưỡng sai số góc từ tune: phân vị CORNER_PCT của ảnh mà giua_ky_cca đúng (khuôn gk) + thống kê.

    cfg là config giữa kỳ (midterm_cfg). Khóa thống kê giữ tên cũ trong triage_thresholds.csv.
    """
    thr_iou = get(cfg, "evaluate.iou_threshold", 0.5)
    want = ("pred", "quad", cfg["binarize"]["method"], "cca")
    good, bad = [], []
    for r in load_records(cfg, split="tune")[: args.limit]:
        img = read_image(r.path)
        _, top1 = _top1(img, cfg, method, model)
        if top1 is None or iou(top1.bbox, r.bbox) < thr_iou:
            continue
        ce = corner_error(quad_from_candidate(img, top1, cfg["rectify"]["quad_method"]), r.quad)
        row = next(x for x in run_all.segmentation_rows(r, img, top1, cfg)
                   if (x["crop_source"], x["crop_method"], x["binarize"], x["segmenter"]) == want)
        (good if row[RULERS["gk"]] else bad).append(ce)
    if not good:
        raise SystemExit("tune không có ảnh nào giua_ky_cca đạt ok, không chọn được ngưỡng sai số góc")
    thr = float(np.percentile(good, CORNER_PCT))
    stats = {"tune_top1_tp_n": len(good) + len(bad), "tune_all_correct_n": len(good),
             "corner_good_median": round(float(np.median(good)), 2),
             "corner_good_p95": round(thr, 2),
             "corner_bad_median": round(float(np.median(bad)), 2) if bad else None}
    return thr, stats


def load_predictions(cfg: dict, args: argparse.Namespace, method: str, dn: str,
                     ids: set[str]) -> dict[str, pd.DataFrame]:
    """Đọc kết quả E0, E10 và kiểm tra: đúng tập ảnh, đủ cột. Lệch thì dừng kèm lệnh chạy lại, không tự ghi đè.

    Output, đều có index image_id: loc_giua_ky, loc_cuoi_ky (_image_summary), gt / pred theo tên cấu hình
    ("gt_giua_ky_cca", "pred_cuoi_ky"...) với cột count_match, all_correct, all_correct_gk, n_boxes.
    """
    pdir = os.path.join(cfg["paths"]["results"], "predictions")

    def read(name: str, exp: str, need: set[str]) -> pd.DataFrame:
        path = os.path.join(pdir, name)
        cmd = f"python experiments/run_all.py --exp {exp} --split {args.split} --config {args.config}"
        cmd += f" --limit {args.limit}" if args.limit else ""
        if not os.path.isfile(path):
            raise SystemExit(f"thiếu {path}; chạy trước: {cmd}")
        df = pd.read_csv(path, dtype={"image_id": str})
        if need - set(df):
            raise SystemExit(f"{path} được ghi bằng bản code cũ (thiếu cột {sorted(need - set(df))}). Sao lưu nếu cần "
                             f"giữ, rồi chạy lại: {cmd}")
        if set(df["image_id"]) != ids:
            raise SystemExit(f"{path} không khớp split/limit hiện tại; chạy lại: {cmd}")
        return df

    seg_need = {"all_correct_gk"}
    loc = read("localization.csv", "predict", set())
    seg = read("segmentation.csv", "predict", seg_need)
    fin = read("segmentation_final.csv", "predict", seg_need)
    e2e = read("end_to_end.csv", "end_to_end", {"seg_ok_gk", "n_boxes"})
    out = {}
    for name, m, d in (("giua_ky", method, dn), ("cuoi_ky", "ranked", cfg["preprocess"]["denoise"])):
        out[f"loc_{name}"] = _image_summary(loc[(loc["method"] == m) & (loc["denoise"] == d)]).set_index("image_id")
    seg = seg[(seg["crop_method"] == "quad") & (seg["binarize"] == cfg["binarize"]["method"])]
    for sm in ("cca", "projection"):
        for src in ("gt", "pred"):
            out[f"{src}_giua_ky_{sm}"] = seg[(seg["segmenter"] == sm) & (seg["crop_source"] == src)].set_index("image_id")
    out["gt_cuoi_ky"] = fin[(fin["segmenter"] == "template") & (fin["crop_source"] == "gt")].set_index("image_id")
    e = e2e[e2e["config"] == run_all.E10_MAIN].set_index("image_id")
    out["pred_cuoi_ky"] = e.assign(count_match=e["n_boxes"] == e["text"].str.len(), all_correct=e["seg_ok"],
                                   all_correct_gk=e["seg_ok_gk"])
    for name, df in out.items():
        if set(df.index) != ids or df.index.has_duplicates:
            raise SystemExit(f"{pdir}: {name} không có đúng một dòng cho mỗi ảnh; chạy lại E0 và E10")
    return out


def midterm_corners(cfg: dict, recs: dict[str, PlateRecord], method: str, model,
                    summ: pd.DataFrame) -> tuple[dict[str, float | None], dict[str, float], dict[str, tuple]]:
    """Chạy lại định vị giữa kỳ trên mọi ảnh. Output: sai số góc của ảnh top-1 đúng (None nếu sai), area_ratio của
    bbox thật, và cache image_id -> (candidates, top1) để vẽ lưới. Top-1 phải khớp localization.csv."""
    thr_iou = get(cfg, "evaluate.iou_threshold", 0.5)
    corner, ratio, cache = {}, {}, {}
    for n, (iid, r) in enumerate(sorted(recs.items()), 1):
        img = read_image(r.path)
        cands, top1 = _top1(img, cfg, method, model)
        ok = bool(summ.loc[iid, "top1_tp"])
        if ok != (top1 is not None and iou(top1.bbox, r.bbox) >= thr_iou):
            raise RuntimeError(f"{iid}: top-1 chạy lại không khớp localization.csv (method/denoise/model đổi?)")
        corner[iid] = (corner_error(quad_from_candidate(img, top1, cfg["rectify"]["quad_method"]), r.quad)
                       if ok else None)
        ratio[iid] = (r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1]) / (img.shape[0] * img.shape[1])
        cache[iid] = (cands, top1)
        if n % 100 == 0 or n == len(recs):
            print(f"  chạy lại định vị giữa kỳ {n}/{len(recs)}")
    return corner, ratio, cache


def stage_frame(config: str, ruler: str, recs: dict[str, PlateRecord], preds: dict[str, pd.DataFrame],
                corner: dict[str, float | None], ratio: dict[str, float], thr: float,
                area_range: tuple[float, float]) -> pd.DataFrame:
    """Bảng từng ảnh của một cấu hình, chấm bằng một khuôn. corner = sai số góc của cấu hình đó, None nếu định vị sai."""
    final = config == "cuoi_ky"
    summ = preds["loc_cuoi_ky" if final else "loc_giua_ky"]
    pred, gt = preds[f"pred_{config}"], preds[f"gt_{config}"]
    col = RULERS[ruler]
    rows = []
    for iid, r in sorted(recs.items()):
        s, p, g = summ.loc[iid], pred.loc[iid], gt.loc[iid]
        used_ok = bool(p["loc_ok"]) if final else bool(s["top1_tp"])
        if used_ok and not s["any_tp"]:
            raise RuntimeError(f"{iid}: E10 định vị đúng nhưng localization.csv không có ứng viên đúng; E0 và E10 lệch bản?")
        ce = corner[iid] if used_ok else None
        stage = classify_stage(bool(s["any_tp"]), used_ok, ce, thr, bool(p["count_match"]), bool(p[col]))
        rows.append({"config": config, "ruler": ruler, "image_id": iid, "subset": r.subset,
                     "tags": str(r.meta.get("tags") or r.subset), "stage": stage,
                     "subtag": loc_subtag(ratio[iid], *area_range) if stage == "loc_no_candidate" else "",
                     "gt_status": classify_segment(bool(g["count_match"]), bool(g[col])),
                     "best_rank": int(s["best_rank"]), "n_cands": int(s["n_cands"]),
                     "corner_error": None if ce is None else round(ce, 2),
                     "n_boxes_pred": int(p["n_boxes"]), "n_boxes_gt": int(g["n_boxes"]),
                     "area_ratio": round(ratio[iid], 4), **{k: r.meta.get(k) for k in META},
                     "plate_ok": bool(p["plate_ok"]) if final else None})
    return pd.DataFrame(rows)


def build_frames(recs: dict[str, PlateRecord], preds: dict[str, pd.DataFrame], corner: dict[str, float | None],
                 ratio: dict[str, float], thr: float,
                 area_range: tuple[float, float]) -> dict[tuple[str, str], pd.DataFrame]:
    """stage_frame cho mọi (cấu hình, khuôn). corner là của định vị giữa kỳ; cuoi_ky dùng sai số góc đã ghi ở E10."""
    final_corner = {k: None if pd.isna(v) else float(v) for k, v in preds["pred_cuoi_ky"]["corner_error"].items()}
    return {(c, k): stage_frame(c, k, recs, preds, final_corner if c == "cuoi_ky" else corner, ratio, thr, area_range)
            for k in RULERS for c in CONFIGS}


# ---------------------------------------------------------------- bảng

def with_all(df: pd.DataFrame) -> pd.DataFrame:
    """Nhân dòng theo nhóm + ALL. Có cột tags ("blur|challenge") thì ảnh nhiều nhãn được đếm ở mọi nhóm của nó."""
    parts = df.assign(subset=df["tags"].str.split("|")).explode("subset") if "tags" in df else df
    return pd.concat([parts, df.assign(subset="ALL")], ignore_index=True)


def _subsets(a: pd.DataFrame) -> list[str]:
    """Các nhóm của bảng, theo SUBSET_ORDER: 5 nhóm giữa kỳ + ALL, thêm nhóm khác nếu có ảnh."""
    return [s for s in run_all.SUBSET_ORDER if s in SUBSETS or (a["subset"] == s).any()]


def stage_counts(df: pd.DataFrame) -> pd.DataFrame:
    a = with_all(df)
    rows = []
    for sub in _subsets(a):
        g = a[a["subset"] == sub]
        for st in STAGES:
            n = int((g["stage"] == st).sum())
            rows.append({"subset": sub, "stage": st, "n": n, "n_subset": len(g),
                         "pct": round(100 * n / len(g), 1) if len(g) else None})
    return pd.DataFrame(rows)


def cross_table(df: pd.DataFrame) -> pd.DataFrame:
    a = with_all(df)
    rows = []
    for sub in _subsets(a):
        g = a[a["subset"] == sub]
        for gs in GT_STATUSES:
            for st in STAGES:
                rows.append({"subset": sub, "gt_status": gs, "pred_stage": st,
                             "n": int(((g["gt_status"] == gs) & (g["stage"] == st)).sum())})
    return pd.DataFrame(rows)


def subtag_table(df: pd.DataFrame) -> pd.DataFrame:
    a = with_all(df[df["stage"] == "loc_no_candidate"])
    full = with_all(df)
    rows = []
    for sub in _subsets(full):
        for t in SUBTAGS:
            rows.append({"subset": sub, "subtag": t,
                         "n": int(((a["subset"] == sub) & (a["subtag"] == t)).sum()),
                         "n_subset": int((full["subset"] == sub).sum())})
    return pd.DataFrame(rows)


def meta_table(df: pd.DataFrame) -> pd.DataFrame:
    """Trung bình tilt/brightness/blur/area_ratio theo bước lỗi, để so ảnh lỗi với ảnh ok."""
    cols = ["area_ratio", "tilt_h", "tilt_v", "brightness", "blur", "corner_error", "n_boxes_pred"]
    g = df.groupby("stage")[cols].mean().round(3).reset_index()
    g.insert(1, "n", df.groupby("stage").size().reindex(g["stage"]).to_numpy())
    return g


def transition_table(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Số ảnh theo (bước lỗi trước, bước lỗi sau), ghép theo image_id. Hai bảng phải cùng tập ảnh và cùng khuôn."""
    m = before.merge(after, on="image_id", suffixes=("_before", "_after"), validate="one_to_one")
    if len(m) != len(before) or len(m) != len(after):
        raise ValueError("hai bảng không cùng tập ảnh")
    n = m.groupby(["stage_before", "stage_after"]).size()
    return pd.DataFrame([{"before": b, "after": a, "n": int(n.get((b, a), 0))} for b in STAGES for a in STAGES])


def reading_table(df: pd.DataFrame) -> pd.DataFrame:
    """Với mỗi bước lỗi: số ảnh và số ảnh vẫn đọc đúng cả biển (cột plate_ok, chỉ cuoi_ky)."""
    return pd.DataFrame([{"stage": st, "n": int((df["stage"] == st).sum()),
                          "read_ok": int(df.loc[df["stage"] == st, "plate_ok"].sum())} for st in STAGES])


# ---------------------------------------------------------------- ảnh

def _fit_w(img: np.ndarray, w: int) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = w / img.shape[1]
    return cv2.resize(img, (w, max(1, int(round(img.shape[0] * s)))), interpolation=cv2.INTER_AREA)


def _crop_views(gray: np.ndarray, cfg: dict, bin_m: str, seg_m: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Crop xám + hộp ký tự (x2 phóng đại), nhị phân + hộp, số hộp."""
    b = clean_binary(ensure_text_white(binarize_plate(gray, bin_m, cfg["binarize"].get(bin_m, {}))))
    boxes = segment(b, seg_m, cfg)
    up = lambda im: cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)  # noqa: E731
    return up(draw_char_boxes(gray, boxes)), up(draw_char_boxes(b, boxes)), len(boxes)


def _pad_w(img: np.ndarray, w: int) -> np.ndarray:
    if img.shape[1] >= w:
        return img
    out = np.full((img.shape[0], w, 3), 40, np.uint8)
    out[:, :img.shape[1]] = img
    return out


def _strip(images: dict[str, np.ndarray]) -> np.ndarray:
    """Một dải ảnh có tiêu đề, dựng bằng save_comparison (visualize.py) rồi đọc lại."""
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "s.png")
        save_comparison(images, path)
        return read_image(path)


def debug_grid(rec: PlateRecord, img: np.ndarray, cands: list[Candidate], top1: Candidate | None,
               cfg: dict, crop_m: str, bin_m: str, seg_m: str, path: str, row: pd.Series) -> None:
    """Ảnh debug một ảnh lỗi, xếp dọc: [ứng viên đỏ (top-1 đậm) + bbox thật xanh | mặt nạ morph],
    [crop pred | nhị phân pred], [crop gt | nhị phân gt]. Hộp xanh là hộp ký tự tách được."""
    _, dbg = localize_edge(img, cfg, return_debug=True)
    strips = [_strip({"cands(red) gt(green)": _fit_w(draw_candidates(img, cands, rec.bbox), IMG_W),
                      "morph mask": _fit_w(dbg.images["morph"], IMG_W)})]
    if top1 is not None:
        quad = quad_from_candidate(img, top1, cfg["rectify"]["quad_method"]) if crop_m == "quad" else None
        p_box, p_bin, p_n = _crop_views(to_gray(rectify(img, top1.bbox, quad, crop_m, cfg)), cfg, bin_m, seg_m)
        strips.append(_strip({f"pred crop n={p_n}": p_box, "pred binary": p_bin}))
    gt_gray = to_gray(rectify(img, rec.bbox, rec.quad, crop_m, cfg))
    g_box, g_bin, g_n = _crop_views(gt_gray, cfg, bin_m, seg_m)
    strips.append(_strip({f"gt crop n={g_n} ({row['gt_status']})": g_box, "gt binary": g_bin}))
    head = np.full((28, 960, 3), 40, np.uint8)
    cv2.putText(head, f"{rec.image_id} [{rec.subset}] stage={row['stage']} best_rank={row['best_rank']} "
                      f"corner={row['corner_error']}", (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    strips.insert(0, head)
    w = max(x.shape[1] for x in strips)
    write_image(path, np.vstack([_pad_w(x, w) for x in strips]))


def _pick(ids: list[str], rng: np.random.Generator) -> list[str]:
    return sorted(rng.choice(ids, size=min(MAX_EXAMPLES, len(ids)), replace=False)) if ids else []


def save_failure_grids(cfg: dict, recs: dict[str, PlateRecord], df: pd.DataFrame, cache: dict) -> None:
    """Lưới ảnh lỗi của giua_ky_cca, failures/<bước>/."""
    rng = np.random.default_rng(cfg.get("seed", 42))
    base = os.path.join(cfg["paths"]["results"], "failures")
    for st in STAGES:
        if st == "ok":
            continue
        ids = sorted(df.loc[df["stage"] == st, "image_id"])
        pick = _pick(ids, rng)
        out = ensure_dir(os.path.join(base, st))
        for iid in pick:
            row = df[df["image_id"] == iid].iloc[0]
            cands, top1 = cache[iid]
            debug_grid(recs[iid], read_image(recs[iid].path), cands, top1, cfg, "quad", cfg["binarize"]["method"],
                       "cca", os.path.join(out, f"{iid}.png"), row)
        print(f"  {st}: {len(ids)} ảnh lỗi, vẽ {len(pick)} lưới -> {out}")


def final_grid(rec: PlateRecord, img: np.ndarray, models: dict, cfg: dict, path: str, row: pd.Series) -> None:
    """Lưới của cuoi_ky: [ứng viên đỏ + bbox thật xanh | quad được chọn], [crop pred | nhị phân], [crop gt | nhị phân]."""
    res = run_pipeline(img, cfg, models, **run_all.E10_CONFIGS[run_all.E10_MAIN])
    used = draw_candidates(img, [], rec.bbox)
    up = lambda im: cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)  # noqa: E731
    strips = []
    if res["quad"] is not None:
        cv2.polylines(used, [np.round(res["quad"]).astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), 3)
        strips.append(_strip({f"pred crop conf={res['confidence']:.2f}": up(draw_char_boxes(res["plate"], res["boxes"])),
                              "pred binary": up(draw_char_boxes(res["binary"], res["boxes"]))}))
    cands = localize_ranked(img, models["localizer"], cfg)
    strips.insert(0, _strip({"cands(red) gt(green)": _fit_w(draw_candidates(img, cands, rec.bbox), IMG_W),
                             "used quad(red)": _fit_w(used, IMG_W)}))
    gray = to_gray(rectify(img, rec.bbox, rec.quad, "quad", cfg))
    bin_m = cfg["binarize"]["method"]
    b = ensure_text_white(binarize_plate(gray, bin_m, cfg["binarize"].get(bin_m, {})))
    boxes = segment(b, "template", cfg)
    strips.append(_strip({f"gt crop ({row['gt_status']})": up(draw_char_boxes(gray, boxes)),
                          "gt binary": up(draw_char_boxes(b, boxes))}))
    head = np.full((28, 960, 3), 40, np.uint8)
    hyp = res.get("hypothesis") or {}
    # cv2.putText không vẽ được chữ Hán: ghi 6 ký tự sau, còn chữ Hán chỉ ghi đúng / sai
    hanzi = "ok" if (res["text"] or "")[:1] == (rec.text or "")[:1] else "WRONG"
    cv2.putText(head, f"{rec.image_id} [{row['tags']}] stage={row['stage']} corner={row['corner_error']} "
                      f"cand={hyp.get('candidate_rank')} {hyp.get('quad_method')} "
                      f"gt=?{(rec.text or '')[1:]} read=?{(res['text'] or '')[1:]} hanzi={hanzi}", (4, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    strips.insert(0, head)
    w = max(x.shape[1] for x in strips)
    write_image(path, np.vstack([_pad_w(x, w) for x in strips]))


def save_final_grids(cfg: dict, recs: dict[str, PlateRecord], df: pd.DataFrame) -> None:
    """Lưới ảnh lỗi của cuoi_ky, failures/cuoi_ky/<bước>/; thêm ok_doc_sai = bước ok nhưng đọc sai biển."""
    models = load_models(cfg, run_all.E10_CONFIGS[run_all.E10_MAIN]["localizer"])
    rng = np.random.default_rng(cfg.get("seed", 42))
    groups = {st: df["stage"] == st for st in STAGES if st != "ok"}
    groups["ok_doc_sai"] = (df["stage"] == "ok") & ~df["plate_ok"].astype(bool)
    for name, mask in groups.items():
        ids = sorted(df.loc[mask, "image_id"])
        pick = _pick(ids, rng)
        out = ensure_dir(os.path.join(cfg["paths"]["results"], "failures", "cuoi_ky", name))
        for iid in pick:
            final_grid(recs[iid], read_image(recs[iid].path), models, cfg, os.path.join(out, f"{iid}.png"),
                       df[df["image_id"] == iid].iloc[0])
        print(f"  cuoi_ky {name}: {len(ids)} ảnh, vẽ {len(pick)} lưới -> {out}")


STAGE_COLORS = {"loc_no_candidate": "#e8a0b4", "loc_rank": "#f4c6d2", "rectify": "#c3a6e0",
                "segment_count": "#9ec5f0", "segment_position": "#c9dff7", "ok": "#a8dcc4"}


def plot_bars(bars: list[tuple[str, pd.DataFrame]], path: str, title: str) -> None:
    """Cột chồng bước lỗi. bars: (nhãn trục x, các dòng của stage_counts cho cột đó)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(9, 1.5 * len(bars)), 5), dpi=150)
    bottom = np.zeros(len(bars))
    for st in STAGES:
        cells = [g[g["stage"] == st].iloc[0] for _, g in bars]
        pct = np.array([float(x["pct"] or 0) for x in cells])
        ax.bar(range(len(bars)), pct, bottom=bottom, color=STAGE_COLORS[st], label=st, edgecolor="white")
        for i, (p, x) in enumerate(zip(pct, cells)):
            if p >= 4:
                ax.text(i, bottom[i] + p / 2, str(int(x["n"])), ha="center", va="center", fontsize=8, color="#333")
        bottom += pct
    ax.set_xticks(range(len(bars)), [f"{name}\nn={int(g['n_subset'].iloc[0])}" for name, g in bars])
    ax.set_ylabel("% ảnh (số trong ô = số ảnh)")
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    ensure_dir(os.path.dirname(path))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["tune", "test", "test_ck"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--no-images", action="store_true", help="chỉ ghi bảng, bỏ qua lưới debug và biểu đồ")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_all.check_split_config(cfg, args.split)
    method = run_all._chosen(cfg, "e3_localization.csv", "method", run_all.exp_localization, args)
    dn = run_all._chosen(cfg, "e2_filters.csv", "denoise", run_all.exp_filters, args)
    recs = {r.image_id: r for r in load_records(cfg, split=args.split)[: args.limit]}
    preds = load_predictions(cfg, args, method, dn, set(recs))      # kiểm tra file trước khi chạy ảnh
    # cùng cách nắn với segmentation.csv (E0 ghim approxpoly cho cấu hình giữa kỳ)
    dcfg = run_all.midterm_cfg(load_config(args.config, {"preprocess": {"denoise": dn}}))
    model = run_all._load_svm(dcfg) if method == "edge_svm" else None
    print(f"triage split={args.split} n={len(recs)} giữa kỳ: {method} + {dn}")
    thr, tstats = corner_threshold(dcfg, args, method, model)
    print(f"ngưỡng sai số góc = {thr:.2f}px (p{CORNER_PCT} tune), thống kê: {tstats}")
    corner, ratio, cache = midterm_corners(dcfg, recs, method, model, preds["loc_giua_ky"])
    area = tuple(get(cfg, "localize.area_ratio_range", [0.008, 0.16]))
    frames = build_frames(recs, preds, corner, ratio, thr, area)

    main_df = frames[("giua_ky_cca", "gk")]
    counts = stage_counts(main_df)
    tag_all = lambda fn: pd.concat([fn(df).assign(config=c, ruler=k) for (c, k), df in frames.items()])  # noqa: E731
    compare = tag_all(stage_counts)
    outs = {"triage_stage_counts": counts, "triage_gt_vs_pred": cross_table(main_df),
            "triage_loc_subtags": subtag_table(main_df), "triage_stage_meta": meta_table(main_df),
            "triage_per_image": main_df.drop(columns=["config", "ruler", "tags", "plate_ok"]),
            "triage_thresholds": pd.DataFrame(
                [{"name": "corner_error_thr_px", "value": round(thr, 2),
                  "note": f"p{CORNER_PCT} corner_error tune, giua_ky_cca đạt ok (khuôn gk); quy ước chẩn đoán"},
                 {"name": "method", "value": method, "note": "E3 chọn trên tune"},
                 {"name": "denoise", "value": dn, "note": "E2 chọn trên tune"},
                 {"name": "crop/binarize/segmenter", "value": f"quad/{cfg['binarize']['method']}/cca", "note": ""}]
                + [{"name": k, "value": v, "note": "tune"} for k, v in tstats.items()]),
            "triage_compare": compare, "triage_compare_gt_vs_pred": tag_all(cross_table),
            "triage_compare_per_image": pd.concat(frames.values()),
            "triage_transition": pd.concat([transition_table(frames[("giua_ky_cca", k)], frames[("cuoi_ky", k)])
                                            .assign(ruler=k) for k in RULERS]),
            "triage_reading": pd.concat([reading_table(frames[("cuoi_ky", k)]).assign(ruler=k) for k in RULERS])}
    tdir = ensure_dir(os.path.join(cfg["paths"]["results"], "tables"))
    for name, t in outs.items():
        front = [x for x in ("config", "ruler") if x in t]
        t[front + [x for x in t if x not in front]].to_csv(os.path.join(tdir, f"{name}.csv"), index=False, encoding="utf-8")
    alls = compare[compare["subset"] == "ALL"]
    print(alls.pivot(index="stage", columns=["ruler", "config"], values="n").reindex(STAGES).to_string())
    print(f"đã ghi {', '.join(outs)} vào {tdir}")
    if args.no_images:
        return
    save_failure_grids(dcfg, recs, main_df, cache)
    save_final_grids(cfg, recs, frames[("cuoi_ky", FINAL_RULER)])
    fdir = os.path.join(cfg["paths"]["results"], "figures")
    plot_bars([(s, counts[counts["subset"] == s]) for s in counts["subset"].unique()],
              os.path.join(fdir, "triage_stages.png"),
              f"Triage lỗi theo bước ({args.split}, giữa kỳ + CCA, mỗi ảnh một bước lỗi chính)")
    plot_bars([(f"{CONFIG_LABELS[c]}\nkhuôn {k}", alls[(alls["config"] == c) & (alls["ruler"] == k)]) for k in RULERS for c in CONFIGS],
              os.path.join(fdir, "triage_compare.png"), f"Bước lỗi trước và sau cuối kỳ ({args.split})")
    print(f"đã ghi {fdir}/triage_stages.png, triage_compare.png")


if __name__ == "__main__":
    main()
