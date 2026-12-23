"""Test E0 (exp_predict): các hàm dựng dòng CSV theo schema SPEC 10.1 / 10.2, dùng ảnh tổng hợp."""
from __future__ import annotations

import importlib.util
import os
import pathlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from lpr.config import load_config
from lpr.types import Candidate, PlateRecord

# experiments/ không phải package nên nạp run_all.py theo đường dẫn
_spec = importlib.util.spec_from_file_location(
    "run_all", pathlib.Path(__file__).resolve().parents[1] / "experiments" / "run_all.py")
run_all = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_all)

BOX = (260, 200, 480, 270)  # 220×70, đúng tỉ lệ biển


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config("config/default.yaml")


def _record(text: str = "皖A12345") -> PlateRecord:
    x1, y1, x2, y2 = BOX
    quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    return PlateRecord(image_id="base_9999", path="", source="ccpd", subset="base", split="test",
                       bbox=BOX, quad=quad, text=text)


def _image(cfg: dict) -> np.ndarray:
    """Ảnh 400×720 nền xám, biển xanh chữ trắng đặt đúng khuôn 7 vị trí."""
    img = np.full((400, 720, 3), 120, np.uint8)
    x1, y1, x2, y2 = BOX
    img[y1:y2, x1:x2] = (160, 60, 20)                      # BGR xanh dương đậm
    scale = cfg["rectify"]["plate_size"][0] / 440
    for lo, hi in cfg["segment"]["char_template_mm"]:
        cx = x1 + (lo + hi) / 2 * scale
        cv2.rectangle(img, (int(cx - 7), y1 + 10), (int(cx + 7), y2 - 11), (255, 255, 255), -1)
    return img


def _cand(bbox, score=1.0) -> Candidate:
    x1, y1, x2, y2 = bbox
    quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    return Candidate(bbox=bbox, quad=quad, score=score, method="edge")


# ---------- localization ----------

def test_loc_rows_schema_and_tp(cfg):
    cands = [_cand(BOX, 0.9), _cand((0, 0, 50, 20), 0.5)]
    rows = run_all.localization_rows(_record(), cands, 12.3, "edge", "bilateral", cfg)
    assert [list(r) for r in rows] == [run_all.LOC_COLS] * 2
    assert [r["rank"] for r in rows] == [1, 2]
    assert rows[0]["is_tp"] and rows[0]["iou"] == pytest.approx(1.0)
    assert not rows[1]["is_tp"] and rows[1]["iou"] == 0.0
    assert all(r["ms"] == 12.3 and r["denoise"] == "bilateral" for r in rows)


def test_loc_rows_no_candidate_keeps_image(cfg):
    rows = run_all.localization_rows(_record(), [], 5.0, "edge", "none", cfg)
    assert len(rows) == 1
    assert rows[0]["rank"] == 0 and rows[0]["x1"] is None and rows[0]["is_tp"] is False


def test_loc_rows_capped_at_top_k(cfg):
    cands = [_cand((i, 0, i + 10, 10)) for i in range(10)]
    rows = run_all.localization_rows(_record(), cands, 1.0, "edge", "none", cfg)
    assert len(rows) == cfg["localize"]["top_k"]


# ---------- segmentation ----------

def test_seg_rows_all_combos(cfg):
    rows = run_all.segmentation_rows(_record(), _image(cfg), _cand(BOX), cfg)
    assert len(rows) == 16                       # 2 nguồn × 2 crop × 2 binarize × 2 segment
    assert all(list(r) == run_all.SEG_COLS for r in rows)
    combos = {(r["crop_source"], r["crop_method"], r["binarize"], r["segmenter"]) for r in rows}
    assert len(combos) == 16
    gt_quad = [r for r in rows if r["crop_source"] == "gt" and r["crop_method"] == "quad"]
    assert all(r["n_expected"] == 7 for r in rows)
    assert all(r["all_correct"] for r in gt_quad), gt_quad   # biển sạch: mọi cách đều đúng


def test_seg_rows_pred_without_candidate(cfg):
    rows = run_all.segmentation_rows(_record(), _image(cfg), None, cfg)
    pred = [r for r in rows if r["crop_source"] == "pred"]
    assert len(pred) == 8
    assert all(r["n_boxes"] == 0 and not r["count_match"] and not r["all_correct"] for r in pred)
    assert any(r["all_correct"] for r in rows if r["crop_source"] == "gt")


def test_seg_rows_consistent_columns(cfg):
    for r in run_all.segmentation_rows(_record(), _image(cfg), _cand(BOX), cfg):
        assert 0 <= r["pos1_6_hits"] <= 6
        assert r["count_match"] == (r["n_boxes"] == r["n_expected"])
        if r["all_correct"]:
            assert r["count_match"] and r["pos0_hit"] and r["pos1_6_hits"] == 6


# ---------- E5 / E6 ----------

import argparse  # noqa: E402

import pandas as pd  # noqa: E402


def _seg_df() -> pd.DataFrame:
    """2 ảnh (base, db) × đủ 16 tổ hợp; chỉ (gt, quad, otsu, cca) của base là đúng hết."""
    rows = []
    for iid, sub in (("base_0001", "base"), ("db_0001", "db")):
        for src in ("gt", "pred"):
            for cm in ("bbox", "quad"):
                for bm in ("otsu", "adaptive"):
                    for sm in ("cca", "projection"):
                        ok = (iid, src, cm, bm, sm) == ("base_0001", "gt", "quad", "otsu", "cca")
                        rows.append({"image_id": iid, "subset": sub, "crop_source": src, "crop_method": cm,
                                     "binarize": bm, "segmenter": sm, "n_boxes": 7 if ok else 5,
                                     "n_expected": 7, "count_match": ok, "pos0_hit": ok,
                                     "pos1_6_hits": 6 if ok else 3, "all_correct": ok, "ms": 1.0})
    return pd.DataFrame(rows)


def _final_seg_df() -> pd.DataFrame:
    """Dòng cuối kỳ của 2 ảnh trong _seg_df: template trên gt, ba bộ tách trên crop lines; chỉ base + template đúng."""
    return pd.DataFrame([
        {"image_id": iid, "subset": sub, "crop_source": src, "crop_method": cm, "binarize": "otsu", "segmenter": sm,
         "n_boxes": 7, "n_expected": 7, "count_match": True, "pos0_hit": True, "pos1_6_hits": 6,
         "all_correct": sm == "template" and sub == "base", "ms": 1.0, "loc_ok": True, "all_correct_gk": False}
        for iid, sub in (("base_0001", "base"), ("db_0001", "db"))
        for src, cm, sm in (("gt", "quad", "template"), ("pred", "lines", "cca"), ("pred", "lines", "projection"),
                            ("pred", "lines", "template"))])


def test_summarize_segmentation_subset_and_all():
    df = _seg_df()
    df = df[(df.crop_source == "gt") & (df.crop_method == "quad") & (df.segmenter == "cca")]
    rows = run_all.summarize_segmentation(df, ["binarize"])
    otsu = {r["subset"]: r for r in rows if r["binarize"] == "otsu"}
    assert list(otsu) == ["base", "db", "ALL"]
    assert otsu["base"]["all_correct"] == 1.0 and otsu["db"]["all_correct"] == 0.0
    assert otsu["ALL"]["n"] == 2 and otsu["ALL"]["all_correct"] == 0.5
    assert otsu["ALL"]["pos1_6_acc"] == pytest.approx((6 + 3) / 12)


@pytest.fixture
def tmp_cfg(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "_segmentation_df",
                        lambda c, a, name="segmentation.csv": _final_seg_df() if "final" in name else _seg_df())
    monkeypatch.setattr(run_all, "load_char_labels", lambda c: {})
    return {**cfg, "paths": {**cfg["paths"], "results": str(tmp_path)},
            "binarize": {**cfg["binarize"], "method": "otsu"}}


def test_exp_binarize_writes_table(tmp_cfg, tmp_path):
    run_all.exp_binarize(tmp_cfg, argparse.Namespace(split="test", limit=None))
    t = pd.read_csv(tmp_path / "tables" / "e5_binarize.csv")
    assert set(t.binarize) == {"otsu", "adaptive"}
    assert len(t) == 6                                     # 2 binarize × (base, db, ALL)
    assert t[(t.binarize == "otsu") & (t.subset == "ALL")].all_correct.item() == 0.5


def test_exp_segmentation_writes_table(tmp_cfg, tmp_path):
    run_all.exp_segmentation(tmp_cfg, argparse.Namespace(split="test", limit=None))
    t = pd.read_csv(tmp_path / "tables" / "e6_segmentation.csv")
    assert len(t[t.config == "giua_ky"]) == 12             # 2 segmenter × 2 crop_source × 3 subset
    assert len(t[t.config == "cuoi_ky"]) == 12             # (gt template + pred × 3 segmenter) × 3 subset
    assert {"char_n", "char_precision", "char_recall", "char_f1"} <= set(t.columns)
    assert t.char_precision.isna().all()                   # chưa có nhãn tay
    row = t[(t.segmenter == "cca") & (t.crop_source == "gt") & (t.subset == "ALL")]
    assert row.all_correct.item() == 0.5
    row = t[(t.config == "cuoi_ky") & (t.segmenter == "template") & (t.crop_source == "pred") & (t.subset == "ALL")]
    assert row.e2e_all.item() == 0.5 and row.e2e_all_gk.item() == 0.0


def test_char_box_rows_perfect_labels(cfg, monkeypatch):
    """SPEC 9.4 với nhãn tay = hộp thật của biển tổng hợp: cả hai cách tách phải đạt F1 = 1."""
    rec = _record()
    img = _image(cfg)
    gray = run_all.to_gray(run_all.rectify(img, rec.bbox, rec.quad, "quad", cfg))
    b = run_all.clean_binary(run_all.ensure_text_white(run_all.binarize_plate(gray, "otsu", {})))
    labels = run_all.segment(b, "cca", cfg)
    assert len(labels) == 7
    monkeypatch.setattr(run_all, "load_char_labels", lambda c: {rec.image_id: labels})
    monkeypatch.setattr(run_all, "load_records", lambda c, split=None: [rec])
    monkeypatch.setattr(run_all, "read_image", lambda p: img)
    out = run_all.char_box_rows(cfg, argparse.Namespace(split="test", limit=None), "otsu")
    assert out[("cca", "ALL")]["char_f1"] == pytest.approx(1.0)
    assert out[("cca", "base")]["char_n"] == 1
    assert out[("projection", "ALL")]["char_f1"] == pytest.approx(1.0)
    assert out[("template", "ALL")]["char_n"] == 1


def test_color_table_rank_per_subset():
    sep = pd.DataFrame([
        {"image_id": "a", "subset": "base", "channel": "S", "separability": 0.9},
        {"image_id": "a", "subset": "base", "channel": "gray", "separability": 0.3},
        {"image_id": "b", "subset": "db", "channel": "S", "separability": 0.2},
        {"image_id": "b", "subset": "db", "channel": "gray", "separability": 0.4},
    ])
    rows = run_all.color_table(sep)
    by = {(r["subset"], r["channel"]): r for r in rows}
    assert by[("base", "S")]["rank"] == 1 and by[("db", "gray")]["rank"] == 1
    assert by[("ALL", "S")]["mean_separability"] == pytest.approx(0.55)
    assert by[("ALL", "S")]["n"] == 2 and by[("base", "S")]["std"] == 0.0


# ---------- E2 / E3 / E4 / E7: hàm dựng bảng (không cần dataset) ----------

def _loc_df() -> pd.DataFrame:
    """3 ảnh: a (base) top-1 đúng; b (base) top-1 sai, rank 3 đúng; c (db) không có ứng viên."""
    def row(iid, sub, rank, tp, ms):
        return {"image_id": iid, "subset": sub, "method": "edge", "denoise": "none", "rank": rank,
                "is_tp": tp, "ms": ms}
    rows = [row("a", "base", 1, True, 10.0), row("a", "base", 2, False, 10.0),
            row("b", "base", 1, False, 20.0), row("b", "base", 2, False, 20.0), row("b", "base", 3, True, 20.0),
            row("c", "db", 0, False, 30.0)]
    return pd.DataFrame(rows)


def test_summarize_localization_counts_and_recall_at_k():
    rows = run_all.summarize_localization(_loc_df(), ["method"])
    by_sub = {r["subset"]: r for r in rows}
    assert list(by_sub) == ["base", "db", "ALL"]
    base, db, all_ = by_sub["base"], by_sub["db"], by_sub["ALL"]
    assert (base["tp"], base["fp"], base["fn"]) == (1, 1, 1)
    assert base["precision"] == 0.5 and base["recall"] == 0.5
    assert (base["recall_at_1"], base["recall_at_3"], base["recall_at_5"]) == (0.5, 1.0, 1.0)
    # ảnh không có ứng viên: FN nhưng không phải FP
    assert (db["tp"], db["fp"], db["fn"]) == (0, 0, 1)
    assert (all_["n"], all_["tp"], all_["fp"], all_["fn"]) == (3, 1, 1, 2)
    assert all_["precision"] == 0.5 and all_["recall"] == pytest.approx(1 / 3, abs=1e-4)
    assert all_["recall_at_3"] == pytest.approx(2 / 3, abs=1e-4)
    assert all_["ms_mean"] == 20.0


def test_summarize_localization_groups_by_method():
    df = _loc_df()
    df2 = df.assign(method="edge_svm", is_tp=~df["is_tp"].astype(bool) & (df["rank"] >= 1))
    rows = run_all.summarize_localization(pd.concat([df, df2]), ["method"])
    assert {r["method"] for r in rows} == {"edge", "edge_svm"}
    assert all(r["n"] == 3 for r in rows if r["subset"] == "ALL")


def test_pick_best_uses_only_tune_and_breaks_ties_by_fixed_order():
    rows = [{"split": "tune", "subset": "ALL", "f1": 0.5, "ms_mean": 30.0, "denoise": "a"},
            {"split": "tune", "subset": "ALL", "f1": 0.5, "ms_mean": 10.0, "denoise": "b"},
            {"split": "tune", "subset": "ALL", "f1": 0.4, "ms_mean": 1.0, "denoise": "c"},
            {"split": "tune", "subset": "base", "f1": 0.9, "ms_mean": 1.0, "denoise": "d"},
            {"split": "test", "subset": "ALL", "f1": 0.99, "ms_mean": 1.0, "denoise": "e"}]
    # hòa F1 giữa a và b: không xét ms_mean, theo thứ tự cố định
    assert run_all.pick_best(rows, "denoise") == "a"                      # mặc định: thứ tự xuất hiện
    assert run_all.pick_best(rows, "denoise", order=["b", "a", "c"]) == "b"
    assert run_all.pick_best(rows, "denoise", order=["c", "a", "b"]) == "a"
    assert run_all.pick_best(list(reversed(rows)), "denoise", order=["a", "b"]) == "a"   # không phụ thuộc thứ tự dòng
    with pytest.raises(ValueError):
        run_all.pick_best([r for r in rows if r["split"] == "test"], "denoise")


def _chosen_df(n_tune: int) -> pd.DataFrame:
    rows = []
    for split, n in (("tune", n_tune), ("test", 7)):
        for sub in ("ALL", "base"):
            for dn in ("none", "bilateral"):
                rows.append({"split": split, "subset": sub, "denoise": dn, "n": n,
                             "chosen": dn == "bilateral"})
    return pd.DataFrame(rows)


def test_choose_from_table_requires_matching_tune_n():
    df = _chosen_df(198)
    assert run_all.choose_from_table(df, "denoise", 198) == ("bilateral", 198)
    assert run_all.choose_from_table(df, "denoise", 20) is None            # chạy với --limit khác: không dùng lại
    assert run_all.choose_from_table(df.drop(columns=["split"]), "denoise", 198) is None
    assert run_all.choose_from_table(df[df["split"] == "test"], "denoise", 198) is None   # thiếu tune
    assert run_all.choose_from_table(df.assign(chosen=False), "denoise", 198) is None


def test_records_rejects_qual_and_empty(cfg):
    with pytest.raises(SystemExit, match="qual"):
        run_all._records(cfg, "qual", None, "E2")
    with pytest.raises(SystemExit, match="không có record"):
        run_all._records(cfg, "tune", 0, "E3")


def _seg_row(src, cm, bm="otsu", sm="cca", ok=True) -> dict:
    return {"image_id": "base_1", "subset": "base", "crop_source": src, "crop_method": cm, "binarize": bm,
            "segmenter": sm, "n_boxes": 7, "n_expected": 7, "count_match": ok, "pos0_hit": ok,
            "pos1_6_hits": 6, "all_correct": ok, "ms": 1.0}


def test_rectify_image_rows_filters_and_attaches_corner():
    seg = [_seg_row(s, c, b, m) for s in ("gt", "pred") for c in ("bbox", "quad")
           for b in ("otsu", "adaptive") for m in ("cca", "projection")]
    rows = run_all.rectify_image_rows(seg, {"bbox": 8.0, "quad": 5.0}, loc_ok=True)
    assert len(rows) == 6   # gt×2 + pred×2 + pred_tp×2, chỉ otsu + cca
    ce = {(r["crop_source"], r["crop_method"]): r["corner_error"] for r in rows}
    assert ce[("pred", "bbox")] == 8.0 and ce[("pred_tp", "quad")] == 5.0
    assert ce[("gt", "quad")] is None
    # định vị sai: không có pred_tp
    rows = run_all.rectify_image_rows(seg, {}, loc_ok=False)
    assert len(rows) == 4 and not any(r["crop_source"] == "pred_tp" for r in rows)


def test_rectify_table_corner_stats_and_all_row():
    df = pd.DataFrame(run_all.rectify_image_rows(
        [_seg_row("pred", "quad"), _seg_row("pred", "bbox")], {"bbox": 10.0, "quad": 4.0}, True)
        + [{**_seg_row("pred", "quad"), "config": "giua_ky", "image_id": "db_1", "subset": "db", "corner_error": None,
            "count_match": False, "all_correct": False}])
    rows = run_all.rectify_table(df)
    q = {(r["crop_source"], r["subset"]): r for r in rows if r["crop_method"] == "quad"}
    assert q[("pred", "ALL")]["n"] == 2 and q[("pred", "ALL")]["corner_n"] == 1
    assert q[("pred", "ALL")]["corner_mean"] == 4.0 and q[("pred", "db")]["corner_mean"] is None
    assert q[("pred_tp", "ALL")]["n"] == 1 and q[("pred", "ALL")]["count_match"] == 0.5


def test_runtime_table_mean_p95_and_subset():
    rows = [{"image_id": f"i{i}", "subset": "base" if i < 3 else "db", "step": "total", "ms": float(i * 10)}
            for i in range(1, 5)]
    rows.append({"image_id": "i1", "subset": "base", "step": "segment", "ms": 2.0})
    t = run_all.runtime_table(pd.DataFrame(rows).assign(config="giua_ky"))
    assert [r["step"] for r in t].index("segment") < [r["step"] for r in t].index("total")  # theo RUNTIME_STEPS
    tot = {r["subset"]: r for r in t if r["step"] == "total"}
    assert list(tot) == ["base", "db", "ALL"]
    assert tot["ALL"]["n"] == 4 and tot["ALL"]["ms_mean"] == 25.0 and tot["ALL"]["ms_median"] == 25.0
    assert tot["ALL"]["ms_p95"] == pytest.approx(38.5)
    assert tot["base"]["n"] == 2 and tot["db"]["ms_mean"] == 35.0


# ---------- E0 dùng phương pháp tốt nhất (E2 / E3 chọn) ----------

WRONG = (0, 0, 60, 20)   # ứng viên sai: góc trái trên, không chồng biển


@pytest.mark.parametrize("best_method, pred_ok", [("edge_svm", True), ("edge", False)])
def test_exp_predict_uses_chosen_method(cfg, tmp_path, monkeypatch, best_method, pred_ok):
    """edge xếp ứng viên sai lên đầu, SVM đảo lại. Crop pred phải lấy top-1 của method E3 chọn,
    và localization.csv có đủ cả hai method × 4 denoise."""
    rec, img = _record(), _image(cfg)
    chosen = {"method": best_method, "denoise": "bilateral"}
    monkeypatch.setattr(run_all, "_chosen", lambda c, name, col, runner, a: chosen[col])
    monkeypatch.setattr(run_all, "_load_svm", lambda c: object())
    monkeypatch.setattr(run_all, "load_records", lambda c, split=None: [rec])
    monkeypatch.setattr(run_all, "read_image", lambda p: img)
    monkeypatch.setattr(run_all, "localize_edge", lambda im, c: [_cand(WRONG, 0.9), _cand(BOX, 0.5)])
    monkeypatch.setattr(run_all, "score_candidates", lambda im, cands, m, c: list(reversed(cands)))
    monkeypatch.setattr(run_all, "load_pipeline_model", lambda name, c: object())
    monkeypatch.setattr(run_all, "localize_ranked", lambda im, m, c: [_cand(BOX, 0.9)])
    tcfg = {**cfg, "paths": {**cfg["paths"], "results": str(tmp_path)}}
    run_all.exp_predict(tcfg, argparse.Namespace(split="test", limit=None, config="config/default.yaml"))

    loc = pd.read_csv(tmp_path / "predictions" / "localization.csv")
    assert list(loc.columns) == run_all.LOC_COLS
    final = {(m, cfg["preprocess"]["denoise"]) for m in run_all.FINAL_LOC_METHODS}
    assert set(zip(loc.method, loc.denoise)) == final | {(m, d) for m in run_all.LOC_METHODS for d in run_all.DENOISES}
    top = loc[loc["rank"] == 1]
    assert not top[top.method == "edge"].is_tp.any() and top[top.method == "edge_svm"].is_tp.all()

    seg = pd.read_csv(tmp_path / "predictions" / "segmentation.csv")
    pred_quad = seg[(seg.crop_source == "pred") & (seg.crop_method == "quad")]
    assert len(seg) == 16
    assert pred_quad.n_boxes.gt(0).all() == pred_ok   # crop sai (góc ảnh nền xám) không ra ký tự nào

    fin = pd.read_csv(tmp_path / "predictions" / "segmentation_final.csv")
    assert list(fin.columns) == run_all.SEG_COLS
    assert set(zip(fin.crop_source, fin.crop_method, fin.segmenter)) == {("gt", "quad", "template")} | {
        ("pred", cfg["rectify"]["quad_method"], s) for s in run_all.FINAL_SEGMENTERS}
    assert fin.loc_ok.all()                           # crop cuối kỳ theo ranked, không theo method E3 chọn


# ---------- dòng cuối kỳ của E3 / E4 / E6 (#64) ----------

def test_midterm_rows_keep_midterm_quad(cfg, monkeypatch):
    """Config mặc định đã đổi sang lines; dòng giữa kỳ vẫn phải nắn bằng approxpoly và không sửa cfg gốc."""
    seen = []
    real = run_all.quad_from_candidate
    monkeypatch.setattr(run_all, "quad_from_candidate", lambda im, c, m: seen.append(m) or real(im, c, m))
    assert cfg["rectify"]["quad_method"] == "lines"
    run_all.segmentation_rows(_record(), _image(cfg), _cand(BOX), run_all.midterm_cfg(cfg))
    assert set(seen) == {"approxpoly"} and cfg["rectify"]["quad_method"] == "lines"


def test_final_seg_rows_combos_and_no_candidate(cfg):
    img = _image(cfg)
    rows = run_all.final_segmentation_rows(_record(), img, _cand(BOX), cfg, run_all.FINAL_CROPS, ["cca", "template"])
    assert [list(r) for r in rows] == [run_all.SEG_COLS] * 7           # gt template + 3 crop × 2 bộ tách
    assert rows[0]["crop_source"] == "gt" and rows[0]["all_correct"]
    none = run_all.final_segmentation_rows(_record(), img, None, cfg, ["lines"], run_all.FINAL_SEGMENTERS)
    assert len(none) == 4 and not any(r["loc_ok"] or r["count_match"] or r["all_correct"] for r in none[1:])


def test_template_uses_same_binary_as_pipeline(cfg):
    """E6 template phải ra đúng hộp mà run_pipeline tách (không có clean_binary)."""
    from lpr.ocr import normalize_plate
    rng = np.random.default_rng(0)
    img = np.clip(_image(cfg).astype(int) + rng.normal(0, 40, (400, 720, 3)), 0, 255).astype(np.uint8)
    plate = run_all.rectify(img, BOX, _record().quad, "quad", cfg)
    want = run_all.segment(normalize_plate(plate, cfg)[1], "template", cfg)
    assert run_all._segment_gray(run_all.to_gray(plate), "otsu", "template", cfg) == want


def test_all_correct_gk_uses_midterm_ruler(cfg):
    """Khuôn giữa kỳ dời ra ngoài biển thì all_correct_gk trượt, all_correct không đổi."""
    far = {**cfg, "segment": {**cfg["segment"], "char_template_mm_gk": [[0, 1]] * 7}}
    rows = run_all.final_segmentation_rows(_record(), _image(cfg), _cand(BOX), far, ["bbox"], ["template"])
    assert all(r["all_correct"] and not r["all_correct_gk"] for r in rows)


def test_rectify_final_rows_kept_apart_from_midterm(cfg):
    fin = run_all.final_segmentation_rows(_record(), _image(cfg), _cand(BOX), cfg, run_all.FINAL_CROPS, ["cca", "template"])
    rows = run_all.rectify_image_rows([_seg_row("pred", "bbox", ok=False)], {"bbox": 9.0}, True, 100.0)
    rows += run_all.rectify_image_rows(fin, {"bbox": 3.0, "approxpoly": 2.0, "lines": 1.0}, True, 100.0, "cuoi_ky")
    t = {(r["config"], r["crop_source"], r["crop_method"], r["segmenter"]): r
         for r in run_all.rectify_table(pd.DataFrame(rows)) if r["subset"] == "ALL"}
    assert len(t) == 2 + 1 + 2 * 6                                      # pred_tp nhân đôi các dòng pred
    assert t[("giua_ky", "pred", "bbox", "cca")]["corner_mean"] == 9.0
    assert t[("cuoi_ky", "pred", "bbox", "cca")]["corner_mean"] == 3.0
    assert t[("cuoi_ky", "pred_tp", "lines", "template")]["corner_rel_median"] == 0.01


def test_e3_never_chooses_final_method(cfg, tmp_path, monkeypatch):
    """ranked đúng hơn hẳn nhưng `chosen` vẫn là phương pháp giữa kỳ, vì E0 / E4 / E7 / triage đọc cột đó."""
    monkeypatch.setattr(run_all, "_chosen", lambda *a: "bilateral")
    monkeypatch.setattr(run_all, "_load_svm", lambda c: object())
    monkeypatch.setattr(run_all, "load_pipeline_model", lambda name, c: object())
    monkeypatch.setattr(run_all, "load_records", lambda c, split=None: [_record()])
    monkeypatch.setattr(run_all, "read_image", lambda p: _image(cfg))
    monkeypatch.setattr(run_all, "localize_edge", lambda im, c: [_cand(WRONG)])
    monkeypatch.setattr(run_all, "score_candidates", lambda im, cands, m, c: cands)
    monkeypatch.setattr(run_all, "localize_ranked", lambda im, m, c: [_cand(BOX)])
    tcfg = {**cfg, "paths": {**cfg["paths"], "results": str(tmp_path)}}
    run_all.exp_localization(tcfg, argparse.Namespace(split="tune", limit=None, config="config/default.yaml"))
    t = pd.read_csv(tmp_path / "tables" / "e3_localization.csv")
    assert set(t.method) == {"edge", "edge_svm", "color", "ranked"}
    assert set(t[t.chosen].method) == {"edge"} and t[t.method == "ranked"].f1.eq(1.0).all()


# ---------- E8 (VN định tính) ----------

def _vn_rec(image_id: str, n_lines: int = 1) -> PlateRecord:
    return PlateRecord(image_id=image_id, path="", source="vn", subset="vn", split="qual", bbox=BOX,
                       quad=None, text=None, n_lines=n_lines)


def test_vn_image_result_loc_ok_and_seg(cfg):
    img = _image(cfg)
    ok = run_all.vn_image_result(img, _vn_rec("vn_1"), [_cand(BOX)], cfg)
    assert ok["loc_ok"] and ok["iou"] == pytest.approx(1.0)
    assert len(ok["boxes_gt"]) >= 6 and len(ok["boxes_pred"]) >= 6
    assert ok["rect_pred"].shape == (70, 220, 3)
    bad = run_all.vn_image_result(img, _vn_rec("vn_2"), [_cand(WRONG)], cfg)
    assert not bad["loc_ok"] and len(bad["boxes_gt"]) >= 6      # crop gt vẫn tách được dù định vị sai
    none = run_all.vn_image_result(img, _vn_rec("vn_3"), [], cfg)
    assert none["top1"] is None and none["rect_pred"] is None and none["boxes_pred"] == []
    row = run_all.vn_row(_vn_rec("vn_3"), {"plate_colour": "white"}, none)
    assert row["iou"] == 0.0 and not row["loc_ok"] and row["n_chars_pred"] == 0 and row["score"] is None
    assert set(run_all.VN_COLS) <= set(row)


def test_vn_selections_deterministic_and_grouped():
    df = pd.DataFrame({
        "image_id": [f"vn_{i:04d}" for i in range(20)],
        "plate_colour": ["yellow"] * 3 + ["white"] * 17, "n_lines": [2] * 10 + [1] * 10,
        "conditions": ["night;far"] * 4 + ["day"] * 16,
        "loc_ok": [True] * 12 + [False] * 8, "seg_ok_pred": [True] * 6 + [False] * 14})
    sel = run_all.vn_selections(df)
    assert sel == run_all.vn_selections(df.sample(frac=1, random_state=1))   # không phụ thuộc thứ tự dòng
    assert len(sel["success"]) == 6 and set(sel["success"]) <= set(df[df.loc_ok & df.seg_ok_pred].image_id)
    assert set(sel["loc_fail"]) <= set(df[~df.loc_ok].image_id) and "vn_0019" in sel["loc_fail"]
    assert set(sel["seg_fail"]) <= set(df[df.loc_ok & ~df.seg_ok_pred].image_id)
    assert sel["colour"] == ["vn_0000", "vn_0002"]   # quota vàng = 2, chọn đầu và cuối
    assert all(df.set_index("image_id").loc[i, "n_lines"] == 2 for i in sel["two_line"])
    assert set(sel["night"]) == {"vn_0000", "vn_0001", "vn_0002", "vn_0003"}
    assert run_all.pick_spread(["b", "a", "c", "d"], 2) == ["a", "d"]


def test_summarize_vn_by_tag():
    df = pd.DataFrame({"n_lines": [1, 1, 2], "loc_ok": [True, False, True], "seg_ok_gt": [True, True, False],
                       "seg_ok_pred": [True, False, False], "n_chars_gt": [8, 9, 4], "n_chars_pred": [8, 0, 4]})
    r = {x["n_lines"]: x for x in run_all.summarize_vn(df, "n_lines")}
    assert r[1]["n"] == 2 and r[1]["loc_ok"] == 0.5 and r[1]["chars_gt_med"] == 8.5 and r[2]["seg_ok_gt"] == 0.0


def test_exp_vn_qualitative_writes_csv_and_figures(cfg, tmp_path, monkeypatch):
    img = _image(cfg)
    recs = [_vn_rec("vn_0001"), _vn_rec("vn_0002")]
    (tmp_path / "sources.csv").write_text(
        "image_id,source,plate_colour,vehicle,n_lines,conditions\n"
        "vn_0001,kaggle_tanhphp,white,car,1,day\nvn_0002,kaggle_tanhphp,yellow,truck,1,night\n", encoding="utf-8")
    chosen = {"method": "edge_svm", "denoise": "bilateral"}
    monkeypatch.setattr(run_all, "_chosen", lambda c, name, col, runner, a: chosen[col])
    monkeypatch.setattr(run_all, "_load_svm", lambda c: object())
    monkeypatch.setattr(run_all, "load_vn_records", lambda c: recs)
    monkeypatch.setattr(run_all, "read_image", lambda p: img)
    monkeypatch.setattr(run_all, "localize_edge", lambda im, c: [_cand(BOX)])
    # máy chỉ có ảnh VN: danh sách CCPD vẫn có (file CSV nằm trong git) nhưng thiếu ảnh -> bỏ dòng đối chiếu
    monkeypatch.setattr(run_all, "load_records", lambda c, split: [SimpleNamespace(path=str(tmp_path / "khong_co.jpg"))])
    quads = []
    real = run_all.quad_from_candidate
    monkeypatch.setattr(run_all, "quad_from_candidate", lambda im, c, m: quads.append(m) or real(im, c, m))
    calls = iter([[_cand(BOX)], [_cand(WRONG)]])       # ảnh 1 định vị đúng, ảnh 2 sai
    monkeypatch.setattr(run_all, "score_candidates", lambda im, cands, m, c: next(calls))
    tcfg = {**cfg, "paths": {**cfg["paths"], "results": str(tmp_path), "vn": str(tmp_path / "annotations.csv")}}
    run_all.exp_vn_qualitative(tcfg, argparse.Namespace(split="test", limit=None, config="config/default.yaml"))

    t = pd.read_csv(tmp_path / "tables" / "e8_vn.csv").set_index("image_id")
    assert list(t.columns) == run_all.VN_COLS[1:]
    assert t.loc["vn_0001", "loc_ok"] and not t.loc["vn_0002", "loc_ok"]
    assert t.loc["vn_0002", "plate_colour"] == "yellow" and t.loc["vn_0001", "n_chars_gt"] >= 6
    figs = {p.name for p in (tmp_path / "figures" / "vn").glob("*.png")}
    assert {"vn_success.png", "vn_loc_fail.png", "vn_colour.png", "vn_night.png"} <= figs
    assert "vn_seg_fail.png" not in figs                # nhóm rỗng thì không ghi hình
    assert set(quads) == {"approxpoly"}                 # ghim như bản đã báo cáo, dù config mặc định là lines
    g = pd.read_csv(tmp_path / "tables" / "e8_vn_groups.csv").set_index("group")
    assert g.loc["ALL", "n"] == 2 and g.loc["ô tô 1 dòng", "loc_ok"] == 1 and "CCPD tune" not in g.index


def test_vn_groups_counts():
    df = pd.DataFrame({"image_id": list("abcd"), "vehicle": ["car", "car", "car", "motorbike"],
                       "plate_colour": ["white"] * 4, "n_lines": [1, 1, 2, 2], "loc_ok": [True, False, True, False],
                       "seg_ok_gt": [True, True, False, False], "seg_ok_pred": [True, True, False, False],
                       "aspect": [4.0, 1.5, 1.2, 1.4], "quad_fallback": [True, True, False, None]})
    g = {r["group"]: r for r in run_all.vn_groups(df)}
    a = g["ALL"]
    assert (a["n"], a["n_cand"], a["loc_ok"], a["seg_ok_pred"], a["both"]) == (4, 3, 2, 2, 1)   # b đạt sơ bộ dù sai chỗ
    assert (a["square"], a["fallback"], a["fallback_loc_ok"]) == (2, 2, 1)
    assert g["ô tô 2 dòng"]["n"] == 1 and g["2 dòng"]["square"] == 2 and g["xe motorbike"]["n_cand"] == 0


def test_ccpd_fallback_row(cfg, tmp_path, monkeypatch):
    """Nền không xanh thì phải lùi về minAreaRect; đếm riêng ảnh định vị đúng, bỏ ảnh không có ứng viên."""
    blue = np.zeros((400, 600, 3), np.uint8)
    blue[BOX[1]:BOX[3], BOX[0]:BOX[2]] = (200, 80, 0)
    imgs = {"blue": blue, "grey": np.full_like(blue, 128), "wrong": np.full_like(blue, 128), "none": blue}
    recs = [_vn_rec(k) for k in imgs]
    for r in recs:
        r.path = str(tmp_path / r.image_id)
        (tmp_path / r.image_id).touch()
    monkeypatch.setattr(run_all, "load_records", lambda c, split: recs if split == "tune" else 1 / 0)
    monkeypatch.setattr(run_all, "read_image", lambda p: imgs[os.path.basename(p)])
    order = iter([[_cand(BOX)], [_cand(BOX)], [_cand(WRONG)], []])
    monkeypatch.setattr(run_all, "localize_edge", lambda im, c: next(order))
    r = run_all.ccpd_fallback_row(cfg, None)
    assert (r["n"], r["n_cand"], r["loc_ok"], r["fallback"], r["fallback_loc_ok"]) == (4, 3, 2, 2, 1)


def test_exp_vn_qualitative_no_images_exits(cfg, monkeypatch):
    monkeypatch.setattr(run_all, "load_vn_records", lambda c: [])
    with pytest.raises(SystemExit):
        run_all.exp_vn_qualitative(cfg, argparse.Namespace(split="test", limit=None, config="x"))


def test_filter_figure_pool_by_source():
    df = pd.DataFrame({"image_id": ["a", "b", "c"]})
    meta = {"a": {"source": "kaggle_tanhphp"}, "b": {"source": "kaggle_duydieunguyen"}}
    assert list(run_all.filter_figure_pool(df, meta, ["kaggle_tanhphp"]).image_id) == ["a"]
    assert len(run_all.filter_figure_pool(df, meta, [])) == 3


def test_filter_figure_pool_string_raises():
    df = pd.DataFrame({"image_id": ["a"]})
    with pytest.raises(ValueError, match="figure_sources"):
        run_all.filter_figure_pool(df, {}, "kaggle_tanhphp")


def test_filter_figure_pool_empty_warns(capsys):
    df = pd.DataFrame({"image_id": ["a"]})
    out = run_all.filter_figure_pool(df, {"a": {"source": "x"}}, ["kaggle_tanhphp"])
    assert out.empty
    assert "CẢNH BÁO" in capsys.readouterr().out


# ---------- cuối kỳ C2b: IoU đa giác, CI, split test_ck ----------

def test_loc_rows_poly_iou(cfg):
    x1, y1, x2, y2 = BOX
    tilted = Candidate(bbox=BOX, quad=np.array([[x1, y1 + 20], [x2, y1], [x2, y2 - 20], [x1, y2]], np.float32),
                       score=1.0, method="edge")
    rows = run_all.localization_rows(_record(), [_cand(BOX), tilted], 1.0, "edge", "none", cfg)
    assert rows[0]["iou_poly"] == pytest.approx(1.0)
    assert 0.5 < rows[1]["iou_poly"] < 1.0          # bbox giống hệt nhưng quad lệch
    assert rows[1]["iou"] == pytest.approx(1.0)
    assert run_all.localization_rows(_record(), [], 1.0, "edge", "none", cfg)[0]["iou_poly"] == 0.0


def test_summarize_localization_ci_and_poly():
    df = _loc_df()
    # thiếu cột iou_poly (bảng giữa kỳ): recall_at_1_poly = None, vẫn có CI
    rows = {r["subset"]: r for r in run_all.summarize_localization(df, ["method"])}
    assert rows["ALL"]["recall_at_1_poly"] is None
    assert rows["ALL"]["recall_at_1_lo"] <= rows["ALL"]["recall_at_1"] <= rows["ALL"]["recall_at_1_hi"]
    # có cột: a top-1 poly 0.8 (đúng), b top-1 poly 0.2 (sai), c không ứng viên (sai)
    df = df.assign(iou_poly=[0.8, 0.1, 0.2, 0.1, 0.9, 0.0])
    rows = {r["subset"]: r for r in run_all.summarize_localization(df, ["method"])}
    assert rows["ALL"]["recall_at_1_poly"] == pytest.approx(1 / 3, abs=1e-4)
    assert rows["base"]["recall_at_1_poly"] == 0.5 and rows["db"]["recall_at_1_poly"] == 0.0


def test_summarize_segmentation_has_ci():
    df = pd.DataFrame([{"image_id": str(i), "subset": "fn", "crop_source": "gt", "crop_method": "quad",
                        "count_match": True, "pos0_hit": True, "pos1_6_hits": 6, "all_correct": i % 2 == 0,
                        "ms": 1.0} for i in range(10)])
    rows = run_all.summarize_segmentation(df, ["crop_source", "crop_method"])
    assert [r["subset"] for r in rows] == ["fn", "ALL"]          # nhóm mới của test_ck có dòng riêng
    r = rows[-1]
    assert r["all_correct"] == 0.5 and r["all_correct_lo"] < 0.5 < r["all_correct_hi"]


def test_load_records_test_ck(cfg):
    from lpr.data.dataset import load_records
    recs = load_records(cfg, "test_ck")
    assert len(recs) == 2012 - 150                 # bỏ 150 ảnh np (không có biển)
    assert all(r.split == "test_ck" and r.text and len(r.text) == 7 for r in recs)
    assert {r.subset for r in recs} >= {"fn", "rotate", "weather", "base"}
    assert all("tags" in r.meta for r in recs)
    assert len(load_records(cfg, "train_ck")) == 3000
    assert {r.image_id for r in recs}.isdisjoint({r.image_id for r in load_records(cfg, "test")})


# ---------- định vị sai không được tính là thành công toàn quy trình (góp ý của thầy) ----------

@pytest.mark.parametrize("segmenter", ["cca", "projection"])
def test_wrong_region_never_counts_end_to_end(cfg, segmenter):
    """Ảnh đen 520×100, hai vùng tách rời đều có 7 vạch trắng đúng khuôn; GT bên trái, top-1 bên phải."""
    img = np.zeros((100, 520, 3), np.uint8)
    left, right = (10, 15, 230, 85), (280, 15, 500, 85)
    scale = cfg["rectify"]["plate_size"][0] / 440
    for x0 in (left[0], right[0]):
        for lo, hi in cfg["segment"]["char_template_mm"]:
            cx = int(x0 + (lo + hi) / 2 * scale)
            cv2.rectangle(img, (cx - 7, 27), (cx + 7, 72), (255, 255, 255), -1)
    x1, y1, x2, y2 = left
    rec = PlateRecord(image_id="t", path="", source="ccpd", subset="base", split="test", bbox=left,
                      quad=np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32), text="皖A12345")
    assert run_all.iou(left, right) == 0

    def summary(top1):
        df = pd.DataFrame(run_all.segmentation_rows(rec, img, top1, cfg))
        df = df[(df.crop_source == "pred") & (df.crop_method == "bbox") & (df.binarize == "otsu")
                & (df.segmenter == segmenter)]
        return run_all.summarize_segmentation(df, ["segmenter"])[-1]

    wrong, right_place = summary(_cand(right)), summary(_cand(left))
    assert wrong["all_correct"] == 1.0            # riêng crop thì tách được đủ 7 ký tự...
    for k in ("e2e_count", "e2e_pos0", "e2e_pos1_6", "e2e_all"):
        assert wrong[k] == 0.0                    # ...nhưng toàn quy trình là hỏng
        assert right_place[k] == 1.0


def test_attach_loc_ok_joins_by_image_id():
    seg = _seg_df()
    loc = pd.DataFrame([
        {"image_id": "db_0001", "method": "edge_svm", "denoise": "bilateral", "rank": 0, "is_tp": False},
        {"image_id": "base_0001", "method": "edge_svm", "denoise": "bilateral", "rank": 1, "is_tp": True},
        {"image_id": "base_0001", "method": "edge_svm", "denoise": "bilateral", "rank": 2, "is_tp": False},
        {"image_id": "base_0001", "method": "edge", "denoise": "bilateral", "rank": 1, "is_tp": False}])
    out = run_all.attach_loc_ok(seg, loc, "edge_svm", "bilateral")
    pred = out[out.crop_source == "pred"].groupby("image_id").loc_ok.agg(["min", "max"])
    assert pred.loc["base_0001"].all() and not pred.loc["db_0001"].any()
    assert out[out.crop_source == "gt"].loc_ok.all() and len(out) == len(seg)


def test_attach_loc_ok_rejects_missing_or_duplicate_top1():
    one = {"image_id": "base_0001", "method": "edge", "denoise": "none", "rank": 1, "is_tp": True}
    with pytest.raises(ValueError, match="1 ảnh thiếu"):
        run_all.attach_loc_ok(_seg_df(), pd.DataFrame([one]), "edge", "none")
    with pytest.raises(ValueError, match="1 ảnh trùng"):
        run_all.attach_loc_ok(_seg_df(), pd.DataFrame([one, one, {**one, "image_id": "db_0001"}]), "edge", "none")


def test_rectify_rows_gate_pred_and_normalize_corner():
    seg = [_seg_row("gt", "quad"), _seg_row("pred", "quad")]
    bad = run_all.rectify_table(pd.DataFrame(run_all.rectify_image_rows(seg, {}, False, 100.0)))
    e2e = {r["crop_source"]: r["e2e_all"] for r in bad if r["subset"] == "ALL"}
    assert e2e == {"gt": 1.0, "pred": 0.0}
    good = run_all.rectify_table(pd.DataFrame(run_all.rectify_image_rows(seg, {"quad": 5.0}, True, 100.0)))
    r = next(r for r in good if r["crop_source"] == "pred" and r["subset"] == "ALL")
    assert r["e2e_all"] == 1.0 and r["corner_rel_median"] == 0.05


@pytest.fixture
def pred_dir(cfg, tmp_path, monkeypatch):
    """Thư mục predictions tạm với E0 giả: ghi cả hai file bằng dữ liệu mới và đếm số lần chạy."""
    d = tmp_path / "predictions"
    d.mkdir()
    calls = []

    def write(seg=None, final=None):
        (_seg_df().assign(loc_ok=True, all_correct_gk=False) if seg is None else seg).to_csv(d / "segmentation.csv", index=False)
        (_final_seg_df() if final is None else final).to_csv(d / "segmentation_final.csv", index=False)

    recs = [argparse.Namespace(image_id=i) for i in ("base_0001", "db_0001")]
    monkeypatch.setattr(run_all, "load_records", lambda c, split=None: recs)
    monkeypatch.setattr(run_all, "exp_predict", lambda c, a: (calls.append(1), write()))
    tcfg = {**cfg, "paths": {**cfg["paths"], "results": str(tmp_path)}}
    return tcfg, d, write, calls


ARGS = argparse.Namespace(split="tune", limit=None)


def test_segmentation_df_stops_on_file_from_old_code(pred_dir):
    """File cũ thiếu all_correct_gk: dừng, không ghi đè, không để NaN thành True trong bảng E6."""
    tcfg, d, _, calls = pred_dir
    _seg_df().to_csv(d / "segmentation.csv", index=False)
    before = (d / "segmentation.csv").read_bytes()
    with pytest.raises(SystemExit, match="all_correct_gk"):
        run_all._segmentation_df(tcfg, ARGS)
    assert not calls and (d / "segmentation.csv").read_bytes() == before


def test_segmentation_df_missing_final_reruns_once_and_both_files_agree(pred_dir):
    tcfg, d, _, calls = pred_dir
    _seg_df().assign(loc_ok=True, all_correct_gk=True).to_csv(d / "segmentation.csv", index=False)   # lần chạy khác
    seg = run_all._segmentation_df(tcfg, ARGS)
    run_all._segmentation_df(tcfg, ARGS, "segmentation_final.csv")
    assert len(calls) == 1 and not seg.all_correct_gk.any()      # lấy bản E0 vừa ghi, không phải bản đọc trước đó


def test_segmentation_df_reuses_matching_files(pred_dir):
    tcfg, _, write, calls = pred_dir
    write()
    assert len(run_all._segmentation_df(tcfg, ARGS)) == 32 and not calls


def test_segmentation_df_reruns_when_quad_method_changed(pred_dir):
    tcfg, _, write, calls = pred_dir
    write(final=_final_seg_df().replace({"crop_method": {"lines": "minarearect"}}))
    run_all._segmentation_df(tcfg, ARGS)
    assert len(calls) == 1


# ---------- E7: đo trong một lượt chạy (#65) ----------

def test_runtime_one_single_pass_and_steps_add_up(cfg, monkeypatch):
    """preprocess chỉ chạy một lần, được trả lại sau khi đo, và các bước cộng lại bằng tổng đo trực tiếp."""
    calls = []
    real = run_all.edge_module.preprocess
    counted = lambda im, c: calls.append(1) or real(im, c)  # noqa: E731
    monkeypatch.setattr(run_all.edge_module, "preprocess", counted)
    ms = run_all._runtime_one(_image(cfg), run_all.midterm_cfg(cfg), None)
    assert len(calls) == 1 and run_all.edge_module.preprocess is counted
    assert "segment" in ms and "hog_svm" not in ms and min(ms.values()) >= 0
    parts = sum(v for k, v in ms.items() if not k.startswith("total"))
    assert parts == pytest.approx(ms["total"]) and ms["total_edge"] == ms["total"]


def test_time_preprocess_restores_after_error():
    real = run_all.edge_module.preprocess
    with pytest.raises(RuntimeError):
        with run_all._time_preprocess({}):
            raise RuntimeError
    assert run_all.edge_module.preprocess is real


def test_runtime_final_splits_ocr_from_total(cfg, monkeypatch):
    monkeypatch.setattr(run_all, "run_pipeline", lambda im, c, m, **kw: {"ms": {"localize": 2.0, "ocr": 5.0}})
    ms = run_all._runtime_final(np.zeros((2, 2, 3), np.uint8), cfg, {}, {})
    assert ms["total"] > 0 and ms["localize"] == 2.0 and ms["ocr"] == 5.0
    assert ms["total"] - ms["total_no_ocr"] == pytest.approx(5.0)
    assert ms["total"] - ms["unaccounted"] == pytest.approx(7.0)    # thời gian bước là số giả nên unaccounted có thể âm


def test_exp_runtime_table_has_every_config(cfg, tmp_path, monkeypatch):
    order = []
    monkeypatch.setattr(run_all, "_records", lambda *a: [_record() for _ in range(3)])
    monkeypatch.setattr(run_all, "_chosen", lambda c, n, col, r, a: {"method": "edge", "denoise": "bilateral"}[col])
    monkeypatch.setattr(run_all, "read_image", lambda p: None)
    monkeypatch.setattr(run_all, "load_models", lambda c, loc: {})
    monkeypatch.setattr(run_all, "_runtime_one", lambda im, c, m: order.append(c["rectify"]["quad_method"]) or {"total": 1.0})
    monkeypatch.setattr(run_all, "_runtime_final", lambda im, c, m, kw: order.append(kw["quad_method"]) or {"total": 2.0})
    tcfg = {**cfg, "paths": {**cfg["paths"], "results": str(tmp_path)}}
    run_all.exp_runtime(tcfg, argparse.Namespace(split="tune", limit=None, config="config/default.yaml"))
    t = pd.read_csv(tmp_path / "tables" / "e7_runtime.csv")
    assert list(t[t.subset == "ALL"].config) == ["giua_ky", "cuoi_ky_1gt", "cuoi_ky"]
    assert set(t.n) == {3} and set(t[t.config == "giua_ky"].segmenter) == {"cca"} and t.machine.notna().all()
    a, b, z = "approxpoly", "lines", None
    assert order == [a, b, z] + [a, b, z, b, z, a, z, a, b]       # lượt khởi động, rồi xoay thứ tự theo ảnh


def test_vn_lookup_never_touches_test(cfg, monkeypatch):
    """E8 phải chạy lại E2 / E3 thì chỉ trên tune, dù --split mặc định là test."""
    seen = []

    def chosen(c, name, col, runner, a):
        seen.append((a.split, a.limit))
        raise RuntimeError("dừng")

    monkeypatch.setattr(run_all, "load_vn_records", lambda c: [_vn_rec("vn_1")])
    monkeypatch.setattr(run_all, "_chosen", chosen)
    with pytest.raises(RuntimeError):
        run_all.exp_vn_qualitative(cfg, argparse.Namespace(split="test", limit=5, config="config/default.yaml"))
    assert seen == [("tune", None)]
