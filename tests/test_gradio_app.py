"""Test phần nối pipeline của app/gradio_app.py (C5c), model giả, không cần dữ liệu hay file model."""
from __future__ import annotations

import importlib.util
import json
import os
import re

import numpy as np
import pytest

from lpr import pipeline
from lpr.config import load_config
from lpr.types import Candidate, CharBox

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("gradio_app", os.path.join(ROOT, "app", "gradio_app.py"))
app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(app)

BOX = (100, 100, 320, 170)
QUAD = np.array([[100, 100], [320, 100], [320, 170], [100, 170]], np.float32)


class FakeOcr:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def predict(self, chars, positions, constrain=True):
        return list("皖A12345"), np.array([1.0] * 6 + [self.prob])


@pytest.fixture
def cfg() -> dict:
    return load_config(os.path.join(ROOT, "config", "default.yaml"))


@pytest.fixture
def img() -> np.ndarray:
    return np.full((400, 500, 3), 90, np.uint8)


def _patch(monkeypatch, cands, prob=0.9):
    monkeypatch.setattr(app, "get_model", lambda name, cfg: FakeOcr(prob) if name.startswith("ocr") else object())
    monkeypatch.setattr(pipeline, "localize_ranked", lambda img, model, cfg: cands)


def _cand() -> Candidate:
    return Candidate(bbox=BOX, quad=QUAD.copy(), score=1.5, method="edge_rank")


def test_analyze_ok_does_not_modify_inputs(monkeypatch, cfg, img):
    _patch(monkeypatch, [_cand()])
    before_cfg, before_img = json.dumps(cfg), img.copy()
    res = app.analyze(img, cfg, quad_method="minarearect", binarizer="adaptive", threshold=0.5)
    assert res["status"] == "ok" and res["text"] == "皖A12345"
    assert len(res["boxes"]) == 7 and res["plate"].shape == (70, 220, 3)
    assert json.dumps(cfg) == before_cfg and np.array_equal(img, before_img)
    app.draw_result(img, res)
    assert np.array_equal(img, before_img)


def test_analyze_rejects_below_threshold(monkeypatch, cfg, img):
    _patch(monkeypatch, [_cand()], prob=0.2)
    assert app.analyze(img, cfg, quad_method="minarearect", threshold=0.3)["status"] == "rejected"
    assert app.analyze(img, cfg, quad_method="minarearect", threshold=0.1)["status"] == "ok"
    assert app.analyze(img, cfg, quad_method="minarearect")["status"] == "rejected"   # ngưỡng trong config


def test_analyze_wrong_box_count(monkeypatch, cfg, img):
    _patch(monkeypatch, [_cand()])
    monkeypatch.setattr(pipeline, "segment", lambda b, m, c: [CharBox(0, 10, 20, 50)] * 5)
    res = app.analyze(img, cfg, quad_method="minarearect", segmenter="cca")
    assert res["status"] == "bad_segmentation" and res["text"] is None
    assert "5 ký tự" in app.summary_html(res)


def test_analyze_no_plate(monkeypatch, cfg, img):
    _patch(monkeypatch, [])
    res = app.analyze(img, cfg)
    assert res["status"] == "no_plate" and res["plate"] is None
    assert np.array_equal(app.draw_result(img, res), img)
    assert "Không tìm thấy" in app.summary_html(res)


def test_log_is_json_serialisable(monkeypatch, cfg, img):
    _patch(monkeypatch, [_cand()])
    res = app.analyze(img, cfg, quad_method="minarearect")
    log = json.loads(json.dumps(app.to_log(res, {"ocr": "knn"})))
    assert log["text"] == "皖A12345" and len(log["char_boxes"]) == 7 and len(log["quad"]) == 4
    assert set(log["ms"]) == set(pipeline.STEP_NAMES)   # localize, rectify, segment, ocr


def test_missing_model_names_the_command(cfg):
    cfg["paths"]["models"] = "khong_co_thu_muc_nay"
    with pytest.raises(FileNotFoundError, match="train_ocr.py"):
        app.get_model("ocr_knn", cfg)


def test_auto_tries_hypotheses_and_explicit_does_not(monkeypatch, cfg, img):
    _patch(monkeypatch, [_cand(), _cand()], prob=0.2)
    auto = app.analyze(img, cfg)                     # mặc định = tự động
    assert auto["hypothesis"]["n_hypotheses"] > 1 and "lần thử" in app.summary_html(auto)
    one = app.analyze(img, cfg, quad_method="approxpoly")
    assert one["hypothesis"] == {"candidate_rank": 1, "quad_method": "approxpoly", "n_hypotheses": 1}
    assert "approxPolyDP" in app.summary_html(one) and "lần thử" not in app.summary_html(one)


def test_verdict_uses_the_true_plate(monkeypatch, cfg, img):
    _patch(monkeypatch, [_cand()])
    res = app.analyze(img, cfg, quad_method="minarearect")
    assert app.verdict(res)[1] == "Đọc được"
    assert app.verdict(res, "皖A12345") == (app.GOOD, "Đọc đúng cả 7 ký tự")
    assert app.verdict(res, "皖A12399") == (app.BAD, "Đọc sai 2 ký tự")
    assert "Biển thật" in app.summary_html(res, "皖A12399") and "Biển thật" not in app.summary_html(res, "皖A12345")


@pytest.mark.parametrize("shape", [(1160, 720, 3), (400, 900, 3), (300, 300, 3)])
def test_focus_window_holds_every_quad(shape):
    h, w = shape[:2]
    quads = [np.array([[5, 10], [90, 10], [90, 40], [5, 40]]), None,
             np.array([[w - 60, h - 50], [w + 20, h - 50], [w + 20, h - 5], [w - 60, h - 5]])]
    for qs in (quads, quads[:1], quads[2:]):
        x1, y1, x2, y2 = app.focus_window(shape, qs)
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        for q in (q for q in qs if q is not None):
            q = np.clip(q, 0, (w, h))
            assert x1 <= q[:, 0].min() and q[:, 0].max() <= x2 and y1 <= q[:, 1].min() and q[:, 1].max() <= y2
    assert app.focus_window(shape, [None]) == (0, 0, w, h)


def test_page_for_every_status(monkeypatch, cfg, img):
    _patch(monkeypatch, [])
    empty = app.analyze(img, cfg)
    assert "Không tìm thấy" in app.page_html(img, empty) and "lpr-step" not in app.page_html(img, empty)
    _patch(monkeypatch, [_cand()], prob=0.2)
    rejected = app.analyze(img, cfg, quad_method="minarearect")
    page = app.page_html(img, rejected, old=empty, names=("Trái", "Phải"))
    assert "Từ chối" in page and "Trái" in page and "Phải" in page and page.count("lpr-cell") >= 7


def test_cases_are_demo_samples_from_tune(cfg):
    import pandas as pd
    split = pd.read_csv(os.path.join(ROOT, "data", "splits.csv"), dtype=str).set_index("image_id")["split"]
    for image_id, *_ in app.CASES:
        assert image_id in cfg["demo"]["samples"] and split[image_id] == "tune"


def test_comparison_is_skipped_without_the_midterm_model(cfg, img):
    cfg["paths"]["models"] = "khong_co_thu_muc_nay"
    assert app.compare_result(img, cfg) is None


def test_only_the_default_options_are_called_final(cfg):
    default = {"localizer": "ranked", "quad": app.AUTO, "binarize": "otsu", "segment": "template", "ocr": "knn",
               "constrain": True, "reject_threshold": 0.5}
    assert app.column_names(default, cfg) == ("Giữa kỳ", "Cuối kỳ")
    for key, value in {"localizer": "edge_svm", "quad": "lines", "segment": "cca", "reject_threshold": 0.6}.items():
        assert app.column_names({**default, key: value}, cfg)[1] == "Theo lựa chọn"


def test_samples_are_tune_images_of_their_group(cfg):
    import pandas as pd
    split = pd.read_csv(os.path.join(ROOT, "data", "splits.csv"), dtype=str).set_index("image_id")["split"]
    tag = {"Ảnh thường": "base", "Nghiêng": "tilt", "Mờ": "blur", "Tối hoặc chói": "db", "Cảnh khó": "challenge",
           "Biển Việt Nam": "vn"}
    ids = [i for _, _, samples in app.SAMPLE_GROUPS for i, _ in samples]
    assert len(ids) == len(set(ids)) and set(cfg["demo"]["samples"]) <= set(ids)
    for name, _, samples in app.SAMPLE_GROUPS:
        for image_id, _ in samples:
            assert image_id.startswith(tag[name] + "_")
            assert split[image_id] == ("qual" if name == "Biển Việt Nam" else "tune")


def test_vietnamese_samples_only_use_the_apache_licensed_source():
    import pandas as pd
    src = pd.read_csv(os.path.join(ROOT, "data", "vn_custom", "sources.csv"), dtype=str).set_index("image_id")
    for image_id, _ in app.SAMPLE_GROUPS[-1][2]:
        assert "tanhphp" in src.loc[image_id, "source"]


def test_a_vietnamese_plate_is_never_called_correct(monkeypatch, cfg, img):
    _patch(monkeypatch, [_cand()])
    res = app.analyze(img, cfg, quad_method="minarearect")
    assert app.verdict(res, app.VN_TRUTH) == (app.BAD, "Đọc sai: chưa hỗ trợ biển Việt Nam")


@pytest.mark.parametrize("shape, box", [((1160, 720, 3), (650, 1100, 720, 1160)), ((300, 900, 3), (10, 5, 880, 200)),
                                        ((90, 60, 3), (20, 20, 30, 25))])
def test_thumbnail_is_square_and_inside_the_image(monkeypatch, cfg, shape, box):
    monkeypatch.setattr(app, "load_case", lambda i, c: (np.zeros(shape, np.uint8), ""))
    monkeypatch.setattr(app, "_row", lambda i, c: dict(zip(("x1", "y1", "x2", "y2"), map(str, box))))
    assert app.thumbnail("x", cfg).shape == (240, 240, 3)


def test_sample_labels_match_the_real_pipeline(cfg):
    """Nhãn dưới ảnh mẫu đúng với kết quả thật (cần ảnh và model, thiếu thì bỏ qua)."""
    groups = app.sample_groups(cfg)
    if not groups or any(not os.path.isfile(os.path.join(ROOT, cfg["paths"]["models"], f"{m}.joblib"))
                         for m in ("ranker", "ocr_knn")):
        pytest.skip("thiếu ảnh hoặc model")
    kinds = {app.GOOD: app.OK, app.UNSURE: app.REJECTED, app.BAD: app.WRONG}
    for _, _, samples in groups:
        for image_id, kind in samples:
            img, truth = app.load_case(image_id, cfg)
            assert kinds[app.verdict(app.analyze(img, cfg), truth)[0]] == kind, image_id


def _config_rows(html_text: str) -> list[list[tuple[bool, str]]]:
    """Mỗi dòng của bảng cấu hình: [(có tô màu, chữ trong ô)]."""
    return [[(bool(diff), body) for diff, body in re.findall(r'<td( class="diff")?>(.*?)</td>', row)]
            for row in re.findall(r"<tr>(<td.*?)</tr>", html_text)]


def test_settings_match_what_analyze_runs_by_default(cfg):
    import inspect
    defaults = {k: p.default for k, p in inspect.signature(app.analyze).parameters.items() if k not in ("img", "cfg")}
    defaults["threshold"] = cfg["ocr"]["reject_threshold"]        # None trong analyze nghĩa là lấy từ config
    assert app.settings(cfg) == defaults


def test_config_table_marks_only_what_differs_from_final(cfg):
    page = app.config_html([("Giữa kỳ", app.settings(cfg, **app.MIDTERM)), ("Cuối kỳ", app.settings(cfg))], cfg)
    midterm, final = _config_rows(page)
    assert [d for d, _ in midterm] == [False, True, True, False, True, False, False]
    assert not any(d for d, _ in final) and "tối đa 6 lần" in final[2][1] and "chưa có bước đọc" in page
    alone = app.config_html([("Cuối kỳ", app.settings(cfg))], cfg)
    assert "diff" not in alone and "chưa có bước đọc" not in alone and "Ô tô màu" not in alone


def test_config_table_says_what_was_changed(cfg):
    page = app.config_html([(app.CUSTOM, app.settings(cfg, binarizer="adaptive", threshold=0.65))], cfg)
    (row,) = _config_rows(page)
    assert [i for i, (d, _) in enumerate(row) if d] == [3, 6]
    assert row[3][1] == "Adaptive<small>Cuối kỳ: Otsu</small>" and "65%" in row[6][1] and "Cuối kỳ: Tin cậy ≥ 50%" in row[6][1]
