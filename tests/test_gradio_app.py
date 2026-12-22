"""Test phần nối pipeline của app/gradio_app.py (C5c), model giả, không cần dữ liệu hay file model."""
from __future__ import annotations

import importlib.util
import json
import os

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
