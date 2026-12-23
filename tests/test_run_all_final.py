"""Test E9, E10 (cuối kỳ): bảng số và nối pipeline, dùng kết quả giả nên không cần dữ liệu / model."""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd
import pytest

from lpr.config import load_config
from lpr.data import dataset
from lpr.evaluate import template_intervals
from lpr.types import CharBox
from test_run_all import BOX, _image, _record, run_all


@pytest.fixture
def cfg(tmp_path) -> dict:
    c = load_config("config/default.yaml")
    c["paths"]["results"] = str(tmp_path)
    return c


def _ocr_df(preds: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame([{"image_id": str(i), "subset": t.split("|")[0], "tags": t, "crop_source": "gt",
                          "method": "knn", "constrain": True, "text": g, "pred_text": p}
                         for i, (t, g, p) in enumerate(preds)])


def test_ocr_table_counts_positions_and_multi_tags():
    df = _ocr_df([("base", "皖A12345", "皖A12345"), ("blur|challenge", "皖A12345", "京A12345"),
                  ("blur", "皖A12345", "")])                       # "" = không có ứng viên: sai mọi ô
    t = {r["subset"]: r for r in run_all.ocr_table(df)}
    assert (t["ALL"]["n"], t["blur"]["n"], t["challenge"]["n"], t["base"]["n"]) == (3, 2, 1, 1)
    assert t["ALL"]["plate_acc"] == pytest.approx(1 / 3, abs=1e-4)
    assert t["ALL"]["acc_pos0"] == pytest.approx(1 / 3, abs=1e-4) and t["ALL"]["acc_pos1_6"] == pytest.approx(2 / 3, abs=1e-4)
    assert t["challenge"]["char_acc"] == pytest.approx(6 / 7, abs=1e-4)


def test_confusion_only_constrained_and_sorted():
    df = _ocr_df([("base", "皖A12345", "京A12345"), ("base", "皖A12345", "京A12346"), ("base", "皖A12345", "")])
    free = df.assign(constrain=False, pred_text="XXXXXXX")
    rows = run_all.confusion_table(pd.concat([df, free]))
    assert [(r["gt"], r["pred"], r["n"]) for r in rows] == [("皖", "京", 2), ("5", "6", 1)]


def _result(text="皖A12345", status="ok", conf=0.9, bbox=BOX) -> dict:
    x1, y1, x2, y2 = bbox or BOX
    quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    return {"status": status, "text": text, "confidence": conf, "bbox": bbox, "quad": quad if bbox else None,
            "boxes": [], "ms": {"localize": 10.0, "ocr": 5.0},
            "hypothesis": {"candidate_rank": 1, "quad_method": "lines", "n_hypotheses": 1}}


def test_end_to_end_table(cfg):
    rec = _record()
    rows = [run_all.end_to_end_row(rec, r, "cuoi_ky", cfg) for r in (
        _result(), _result(status="rejected", conf=0.2), _result(text="皖A12346"),
        {"status": "no_plate", "text": None, "confidence": 0.0, "bbox": None, "quad": None, "boxes": [], "ms": {}})]
    assert rows[0]["corner_error"] == 0 and rows[0]["ms"] == 15 and rows[0]["plate_w"] == 220
    assert rows[3]["corner_error"] is None and not rows[3]["loc_ok"] and rows[3]["char_acc"] == 0
    t = [r for r in run_all.end_to_end_table(pd.DataFrame(rows)) if r["subset"] == "ALL"][0]
    assert t["plate_acc"] == 0.5                # đọc đúng nhưng bị từ chối vẫn tính là đọc đúng
    assert t["accept_rate"] == 0.5 and t["acc_on_accepted"] == 0.5 and t["loc_ok"] == 0.75
    far = [{**rows[0], "loc_ok": False}, rows[0]]                # đọc đúng nhưng IoU dưới ngưỡng
    t = run_all.end_to_end_table(pd.DataFrame(far))[-1]
    assert t["plate_acc"] == 1.0 and t["plate_loc_acc"] == 0.5


def test_end_to_end_row_scores_both_rulers(cfg):
    """seg_ok chấm khuôn cuối kỳ, seg_ok_gk chấm khuôn giữa kỳ; n_boxes là số hộp thật."""
    def boxes(c):
        return [CharBox(int(a), 10, int(b), 60) for a, b in template_intervals(c)]
    far = {**cfg, "segment": {**cfg["segment"], "char_template_mm_gk": [[0, 1]] * 7}}
    row = run_all.end_to_end_row(_record(), {**_result(), "boxes": boxes(cfg)}, "cuoi_ky", far)
    assert row["seg_ok"] and not row["seg_ok_gk"] and row["n_boxes"] == 7
    row = run_all.end_to_end_row(_record(), {**_result(), "boxes": boxes(cfg)[:6]}, "cuoi_ky", cfg)
    assert not row["seg_ok"] and not row["seg_ok_gk"] and row["n_boxes"] == 6
    row = run_all.end_to_end_row(_record(), {**_result(), "boxes": boxes(run_all._midterm_ruler(cfg))}, "cuoi_ky", cfg)
    assert row["seg_ok_gk"]


def test_no_plate_false_accept():
    t = run_all.no_plate_table([{"status": s} for s in ("ok", "rejected", "no_plate", "no_plate")])
    assert t["false_accept"] == 0.25 and (t["ok"], t["rejected"], t["no_plate"]) == (1, 1, 2)


def test_load_no_plate_images(cfg, tmp_path):
    a, s = tmp_path / "a.csv", tmp_path / "s.csv"
    a.write_text("image_id,text,tags,file,n_lines\nx,,np,x.jpg,0\ny,皖A12345,base,y.jpg,1\nz,,np,z.jpg,0\n", encoding="utf-8")
    s.write_text("image_id,split\nx,test_ck\ny,test_ck\nz,train_ck\n", encoding="utf-8")
    cfg["paths"].update(annotations_extra=str(a), splits_extra=str(s))
    assert dataset.load_no_plate_images(cfg, "test_ck") == [("x", "x.jpg")]
    assert dataset.load_no_plate_images(cfg, "tune") == []


def test_exp_end_to_end_runs_every_config_through_run_pipeline(cfg, tmp_path, monkeypatch):
    path = str(tmp_path / "i.png")
    cv2.imwrite(path, _image(cfg))
    rec = _record()
    rec.path = path
    calls = []
    monkeypatch.setattr(run_all, "_records", lambda *a: [rec])
    monkeypatch.setattr(run_all, "load_models", lambda cfg, loc: loc)
    monkeypatch.setattr(run_all, "load_no_plate_images", lambda *a: [("np0", path)])
    monkeypatch.setattr(run_all, "run_pipeline", lambda img, c, m, **kw: calls.append((m, kw)) or _result())
    run_all.exp_end_to_end(cfg, argparse.Namespace(split="test_ck", limit=None))
    assert {(m, kw["quad_method"]) for m, kw in calls} == {("edge_svm", "approxpoly"), ("ranked", "lines"), ("ranked", None)}
    assert len(pd.read_csv(tmp_path / "predictions" / "end_to_end.csv")) == 3
    assert (pd.read_csv(tmp_path / "tables" / "e10_no_plate.csv")["false_accept"] == 1).all()
    assert (tmp_path / "figures" / "e10_examples.png").is_file()


def test_figure_without_examples_is_skipped(cfg, tmp_path):
    row = run_all.end_to_end_row(_record(), {"status": "no_plate", "text": None, "confidence": 0.0, "bbox": None,
                                             "quad": None, "boxes": [], "ms": {}}, "cuoi_ky", cfg)
    path = tmp_path / "x.png"
    run_all.save_end_to_end_figure(pd.DataFrame([row]), {}, {}, str(path), "t")
    assert not path.exists()
