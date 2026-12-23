"""Test hàm phân loại triage (experiments/triage_failures.py) bằng dòng tổng hợp, không cần dữ liệu thật."""
from __future__ import annotations

import importlib.util
import pathlib
from types import SimpleNamespace

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "triage_failures", pathlib.Path(__file__).resolve().parents[1] / "experiments" / "triage_failures.py")
tri = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tri)

THR = 5.0


def _stage(any_tp=True, top1_tp=True, ce=1.0, count_ok=True, all_correct=True) -> str:
    return tri.classify_stage(any_tp, top1_tp, ce, THR, count_ok, all_correct)


@pytest.mark.parametrize("kwargs,expected", [
    (dict(any_tp=False, top1_tp=False, ce=None, count_ok=False, all_correct=False), "loc_no_candidate"),
    (dict(top1_tp=False, ce=None, count_ok=False, all_correct=False), "loc_rank"),
    (dict(top1_tp=False, ce=None, count_ok=True, all_correct=True), "loc_rank"),   # không có ok do may mắn
    (dict(any_tp=False, top1_tp=False, ce=None, count_ok=True, all_correct=True), "loc_no_candidate"),
    (dict(ce=THR + 0.1, count_ok=False, all_correct=False), "rectify"),
    (dict(ce=THR + 0.1, count_ok=True, all_correct=True), "ok"),   # nắn lệch nhưng tách đúng: không phải lỗi
    (dict(ce=THR, count_ok=False, all_correct=False), "segment_count"),   # đúng ngưỡng thì chưa tính là lệch
    (dict(count_ok=True, all_correct=False), "segment_position"),
    (dict(), "ok"),
    (dict(ce=None, count_ok=False, all_correct=False), "segment_count"),
])
def test_classify_stage(kwargs, expected):
    assert _stage(**kwargs) == expected


def test_classify_segment():
    assert tri.classify_segment(True, True) == "ok"
    assert tri.classify_segment(False, False) == "segment_count"
    assert tri.classify_segment(True, False) == "segment_position"


@pytest.mark.parametrize("ratio,expected", [
    (0.0079, "gt_too_small"), (0.008, "other"), (0.05, "other"), (0.16, "other"), (0.1601, "gt_too_large")])
def test_loc_subtag(ratio, expected):
    assert tri.loc_subtag(ratio, 0.008, 0.16) == expected


def test_tables_are_exclusive_and_complete():
    df = pd.DataFrame({
        "image_id": list("abcd"), "subset": ["base", "base", "tilt", "tilt"],
        "stage": ["ok", "loc_rank", "loc_no_candidate", "segment_count"],
        "subtag": ["", "", "gt_too_small", ""], "gt_status": ["ok", "ok", "segment_count", "segment_count"]})
    c = tri.stage_counts(df)
    for sub, n in [("base", 2), ("tilt", 2), ("ALL", 4)]:
        g = c[c["subset"] == sub]
        assert g["n"].sum() == n and (g["n_subset"] == n).all()
    x = tri.cross_table(df)
    assert x[x["subset"] == "ALL"]["n"].sum() == 4
    assert x[(x["subset"] == "ALL") & (x["gt_status"] == "segment_count")
             & (x["pred_stage"] == "loc_no_candidate")]["n"].iloc[0] == 1
    s = tri.subtag_table(df)
    assert s[(s["subset"] == "ALL") & (s["subtag"] == "gt_too_small")]["n"].iloc[0] == 1


def test_image_summary_rank0_row():
    """Ảnh không có ứng viên chỉ có dòng rank = 0: any_tp False, n_cands 0, best_rank 0."""
    loc = pd.DataFrame({"image_id": ["a", "b", "b"], "rank": [0, 1, 2], "is_tp": [False, False, True]})
    s = tri._image_summary(loc).set_index("image_id")
    assert not s.loc["a", "any_tp"] and not s.loc["a", "top1_tp"]
    assert s.loc["a", "n_cands"] == 0 and s.loc["a", "best_rank"] == 0
    assert s.loc["b", "any_tp"] and not s.loc["b", "top1_tp"]
    assert s.loc["b", "n_cands"] == 2 and s.loc["b", "best_rank"] == 2


# ---------------------------------------------------------------- ba cấu hình, hai khuôn (#66)

IDS = ["a", "b", "c", "d"]


def _recs():
    tags = {"a": "blur|challenge", "b": "base", "c": "base", "d": "tilt"}
    return {i: SimpleNamespace(subset=tags[i].split("|")[0], meta={"tags": tags[i]}) for i in IDS}


def _preds():
    """a: hạng 1 sai, giả thuyết cuối dùng hạng 2 (đúng). b: hạng 1 đúng nhưng giả thuyết cuối dùng ứng viên sai.
    c: nắn lệch. d: đúng theo khuôn gk, sai theo khuôn ck."""
    loc = pd.DataFrame({"any_tp": [True] * 4, "top1_tp": [False, True, True, True],
                        "best_rank": [2, 1, 1, 1], "n_cands": [3] * 4}, index=IDS)
    pred = pd.DataFrame({"loc_ok": [True, False, True, True], "count_match": [True] * 4, "n_boxes": [7] * 4,
                         "all_correct": [True, True, False, False], "all_correct_gk": [True, True, False, True],
                         "plate_ok": [True, True, False, True]}, index=IDS)
    out = {"loc_giua_ky": loc, "loc_cuoi_ky": loc}
    for c in tri.CONFIGS:
        out[f"pred_{c}"] = out[f"gt_{c}"] = pred
    return out


def _frame(config, ruler):
    corner = {"a": 5.0, "b": 5.0, "c": 30.0, "d": 5.0}
    return tri.stage_frame(config, ruler, _recs(), _preds(), corner, dict.fromkeys(IDS, 0.05), 22.3, (0.008, 0.16))


def test_stage_frame_final_uses_chosen_hypothesis():
    """Cuối kỳ xét ứng viên của giả thuyết được chọn, giữa kỳ xét hạng 1."""
    fin = _frame("cuoi_ky", "gk").set_index("image_id")
    mid = _frame("giua_ky_cca", "gk").set_index("image_id")
    assert fin["stage"].to_dict() == {"a": "ok", "b": "loc_rank", "c": "rectify", "d": "ok"}
    assert mid["stage"].to_dict() == {"a": "loc_rank", "b": "ok", "c": "rectify", "d": "ok"}
    assert pd.isna(fin.loc["b", "corner_error"]) and fin.loc["a", "corner_error"] == 5.0


def test_stage_frame_ruler_changes_only_box_check():
    assert _frame("cuoi_ky", "ck").set_index("image_id")["stage"].to_dict() == {
        "a": "ok", "b": "loc_rank", "c": "rectify", "d": "segment_position"}


def test_stage_frame_rejects_mismatched_e0_e10():
    preds = _preds()
    preds["loc_cuoi_ky"] = preds["loc_cuoi_ky"].assign(any_tp=False)
    with pytest.raises(RuntimeError, match="lệch bản"):
        tri.stage_frame("cuoi_ky", "gk", _recs(), preds, dict.fromkeys(IDS, 5.0), dict.fromkeys(IDS, 0.05), 22.3,
                        (0.008, 0.16))


def test_multi_tag_images_count_once_in_all():
    c = tri.stage_counts(_frame("cuoi_ky", "gk"))
    n = c.groupby("subset")["n"].sum()
    assert n["blur"] == 1 and n["challenge"] == 1 and n["base"] == 2 and n["ALL"] == 4


def test_transition_and_reading_tables():
    before, after = _frame("giua_ky_cca", "gk"), _frame("cuoi_ky", "gk")
    t = tri.transition_table(before, after.iloc[::-1]).set_index(["before", "after"])["n"]
    assert t[("loc_rank", "ok")] == 1 and t[("ok", "loc_rank")] == 1 and t[("ok", "ok")] == 1 and t.sum() == 4
    with pytest.raises(ValueError):
        tri.transition_table(before, after.iloc[:3])
    r = tri.reading_table(after).set_index("stage")
    assert r.loc["ok", ["n", "read_ok"]].tolist() == [2, 2]
    assert r.loc["loc_rank", ["n", "read_ok"]].tolist() == [1, 1]
    assert r.loc["rectify", ["n", "read_ok"]].tolist() == [1, 0]


def _write_predictions(root):
    d = root / "predictions"
    d.mkdir()
    pd.DataFrame([{"image_id": i, "method": m, "denoise": "bilateral", "rank": 1, "is_tp": True}
                  for i in IDS for m in ("edge_svm", "ranked")]).to_csv(d / "localization.csv", index=False)
    seg = [{"image_id": i, "crop_method": "quad", "binarize": "otsu", "segmenter": s, "crop_source": c,
            "count_match": True, "all_correct": True, "all_correct_gk": True, "n_boxes": 7}
           for i in IDS for s in ("cca", "projection", "template") for c in ("gt", "pred")]
    pd.DataFrame(seg).to_csv(d / "segmentation.csv", index=False)
    pd.DataFrame(seg).to_csv(d / "segmentation_final.csv", index=False)
    pd.DataFrame([{"image_id": i, "config": tri.run_all.E10_MAIN, "text": "AB12345", "loc_ok": True,
                   "corner_error": 3.0, "seg_ok": True, "seg_ok_gk": False, "n_boxes": 6, "plate_ok": True}
                  for i in IDS]).to_csv(d / "end_to_end.csv", index=False)
    cfg = {"paths": {"results": str(root)}, "preprocess": {"denoise": "bilateral"}, "binarize": {"method": "otsu"}}
    return d, lambda ids=IDS: tri.load_predictions(
        cfg, SimpleNamespace(split="tune", config="c.yaml", limit=None), "edge_svm", "bilateral", set(ids))


def test_load_predictions_reads_final_from_e10(tmp_path):
    _, load = _write_predictions(tmp_path)
    fin = load()["pred_cuoi_ky"]
    assert not fin["count_match"].any()                 # 6 hộp, biển 7 ký tự
    assert fin["all_correct"].all() and not fin["all_correct_gk"].any()


@pytest.mark.parametrize("name,column,exp", [
    ("segmentation.csv", "all_correct_gk", "predict"), ("segmentation_final.csv", "all_correct_gk", "predict"),
    ("end_to_end.csv", "seg_ok_gk", "end_to_end")])
def test_load_predictions_refuses_old_files(tmp_path, name, column, exp):
    """File của bản code cũ hoặc thiếu file: dừng, chỉ lệnh chạy lại, không tự ghi đè."""
    d, load = _write_predictions(tmp_path)
    pd.read_csv(d / name).drop(columns=column).to_csv(d / name, index=False)
    before = (d / name).read_bytes()
    with pytest.raises(SystemExit, match=f"{column}.*--exp {exp} --split tune"):
        load()
    assert (d / name).read_bytes() == before
    (d / name).unlink()
    with pytest.raises(SystemExit, match=f"thiếu .*--exp {exp}"):
        load()


def test_load_predictions_refuses_other_image_set(tmp_path):
    _, load = _write_predictions(tmp_path)
    with pytest.raises(SystemExit, match="không khớp split"):
        load(IDS[:3])


def test_build_frames_uses_each_config_own_corner_error():
    preds = _preds()
    preds["pred_cuoi_ky"] = preds["pred_cuoi_ky"].assign(corner_error=[1.0, None, 40.0, 1.0])
    f = tri.build_frames(_recs(), preds, {"a": None, "b": 2.0, "c": 3.0, "d": 2.0}, dict.fromkeys(IDS, 0.05), 22.3,
                         (0.008, 0.16))
    assert set(f) == {(c, k) for c in tri.CONFIGS for k in ("gk", "ck")}
    assert f[("cuoi_ky", "gk")].set_index("image_id").loc["c", ["corner_error", "stage"]].tolist() == [40.0, "rectify"]
    assert f[("giua_ky_cca", "gk")].set_index("image_id").loc["c", "corner_error"] == 3.0


def test_corner_threshold_uses_midterm_ruler(monkeypatch):
    """Chỉ ảnh đạt theo khuôn giữa kỳ, tách bằng CCA trên crop pred quad, mới vào phân vị."""
    recs = [SimpleNamespace(path=str(i), bbox=(0, 0, 10, 10), quad=float(i)) for i in (1, 2, 3)]
    ok = {1.0: (True, False), 2.0: (True, False), 3.0: (False, True)}          # (gk, ck)
    base = {"crop_source": "pred", "crop_method": "quad", "binarize": "otsu"}
    monkeypatch.setattr(tri, "load_records", lambda cfg, split: recs if split == "tune" else [])
    monkeypatch.setattr(tri, "read_image", lambda p: None)
    monkeypatch.setattr(tri, "_top1", lambda *a: ([], SimpleNamespace(bbox=(0, 0, 10, 10))))
    monkeypatch.setattr(tri, "quad_from_candidate", lambda *a: None)
    monkeypatch.setattr(tri, "corner_error", lambda q, gt: gt)
    monkeypatch.setattr(tri.run_all, "segmentation_rows", lambda r, *a: [
        {**base, "segmenter": "projection", "all_correct_gk": True, "all_correct": True},
        {**base, "segmenter": "cca", "all_correct_gk": ok[r.quad][0], "all_correct": ok[r.quad][1]}])
    cfg = {"binarize": {"method": "otsu"}, "rectify": {"quad_method": "approxpoly"}}
    thr, st = tri.corner_threshold(cfg, SimpleNamespace(limit=None), "edge_svm", None)
    assert 1.9 < thr <= 2.0 and (st["tune_top1_tp_n"], st["tune_all_correct_n"]) == (3, 2)
