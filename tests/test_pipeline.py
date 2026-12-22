"""C5a: run_pipeline / to_log (lpr.pipeline) và tóm tắt lô của experiments/batch_read.py, model giả."""
from __future__ import annotations

import importlib.util
import json
import os

import numpy as np
import pytest

from lpr import pipeline
from lpr.config import load_config
from lpr.types import Candidate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOX = (100, 100, 320, 170)
QUAD = np.array([[100, 100], [320, 100], [320, 170], [100, 170]], np.float32)


class FakeOcr:
    def __init__(self, prob: float = 0.9):
        self.prob = prob

    def predict(self, chars, positions, constrain=True):
        return list("皖A12345"), np.array([0.99] * 6 + [self.prob])


@pytest.fixture
def cfg():
    return load_config(os.path.join(ROOT, "config", "default.yaml"))


@pytest.fixture
def img():
    return np.full((400, 500, 3), 90, np.uint8)


def _models(prob=0.9):
    return {"localizer": object(), "ocr": FakeOcr(prob)}


def test_run_pipeline_ok(monkeypatch, cfg, img):
    monkeypatch.setattr(pipeline, "localize_ranked",
                        lambda i, m, c: [Candidate(bbox=BOX, quad=QUAD.copy(), score=1.2, method="edge_rank")])
    res = pipeline.run_pipeline(img, cfg, _models(), quad_method="minarearect")
    assert res["status"] == "ok" and res["text"] == "皖A12345"
    assert res["confidence"] == pytest.approx(0.9) and res["loc_score"] == 1.2
    assert len(res["boxes"]) == 7 and res["plate"].shape == (70, 220, 3)
    assert set(res["ms"]) == set(pipeline.STEP_NAMES)


def test_run_pipeline_reject_and_no_plate(monkeypatch, cfg, img):
    monkeypatch.setattr(pipeline, "localize_ranked",
                        lambda i, m, c: [Candidate(bbox=BOX, quad=QUAD.copy(), score=0.1, method="edge_rank")])
    res = pipeline.run_pipeline(img, cfg, _models(prob=0.2), quad_method="minarearect", threshold=0.3)
    assert res["status"] == "rejected" and res["text"] == "皖A12345"   # vẫn trả chuỗi để log
    monkeypatch.setattr(pipeline, "localize_ranked", lambda i, m, c: [])
    res = pipeline.run_pipeline(img, cfg, _models())
    assert res["status"] == "no_plate" and set(res["ms"]) == {"localize"}


def test_run_pipeline_does_not_modify_inputs(monkeypatch, cfg, img):
    monkeypatch.setattr(pipeline, "localize_ranked",
                        lambda i, m, c: [Candidate(bbox=BOX, quad=QUAD.copy(), score=1.0, method="edge_rank")])
    before_cfg, before_img = json.dumps(cfg), img.copy()
    pipeline.run_pipeline(img, cfg, _models(), binarizer="adaptive", threshold=0.9)
    assert json.dumps(cfg) == before_cfg and np.array_equal(img, before_img)


def test_to_log_json_and_bad_localizer(monkeypatch, cfg, img):
    monkeypatch.setattr(pipeline, "localize_ranked",
                        lambda i, m, c: [Candidate(bbox=BOX, quad=QUAD.copy(), score=1.0, method="edge_rank")])
    log = json.loads(json.dumps(pipeline.to_log(pipeline.run_pipeline(img, cfg, _models()), {"a": 1})))
    assert log["status"] == "ok" and log["options"] == {"a": 1} and log["ms_total"] >= 0
    with pytest.raises(ValueError):
        pipeline.run_pipeline(img, cfg, _models(), localizer="yolo")


def test_load_model_missing_says_how_to_build(cfg, tmp_path):
    cfg = {**cfg, "paths": {**cfg["paths"], "models": str(tmp_path)}}
    with pytest.raises(FileNotFoundError, match="train_ranker"):
        pipeline.load_models(cfg, "ranked")


def test_batch_summarize():
    spec = importlib.util.spec_from_file_location("batch_read", os.path.join(ROOT, "experiments", "batch_read.py"))
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)
    rows = [{"status": "ok", "plate_ok": True, "char_acc": 1.0, "loc_ok": True, "ms_total": 100.0},
            {"status": "ok", "plate_ok": False, "char_acc": 6 / 7, "loc_ok": True, "ms_total": 200.0},
            {"status": "rejected", "plate_ok": True, "char_acc": 1.0, "loc_ok": True, "ms_total": 300.0},
            {"status": "no_plate", "plate_ok": False, "char_acc": 0.0, "loc_ok": False, "ms_total": 50.0}]
    s = br.summarize(rows)
    assert s["n"] == 4 and s["status"] == {"ok": 2, "rejected": 1, "no_plate": 1}
    assert s["plate_acc"] == 0.5 and s["accept_rate"] == 0.5 and s["acc_on_accepted"] == 0.5
    assert s["loc_acc"] == 0.75 and s["ms_mean"] == 162.5
    assert s["plate_acc_ci"][0] <= 0.5 <= s["plate_acc_ci"][1]


class SeqOcr:
    """OCR giả: độ tin cậy lần lượt theo danh sách (mỗi lần gọi = một giả thuyết)."""

    def __init__(self, probs):
        self.probs, self.i = list(probs), 0

    def predict(self, chars, positions, constrain=True):
        p = self.probs[min(self.i, len(self.probs) - 1)]
        self.i += 1
        return list("皖A12345"), np.array([1.0] * 6 + [p])


def _two_cands(i, m, c):
    return [Candidate(bbox=BOX, quad=QUAD.copy(), score=2.0, method="edge_rank"),
            Candidate(bbox=(10, 10, 230, 80), quad=QUAD.copy() - 90, score=1.0, method="color_rank")]


def test_hypotheses_pick_highest_confidence(monkeypatch, cfg, img):
    monkeypatch.setattr(pipeline, "localize_ranked", _two_cands)
    cfg = {**cfg, "rectify": {**cfg["rectify"], "quad_method": "minarearect"},
           "pipeline": {"hypotheses": {"top_candidates": 2, "quad_methods": ["minarearect", "approxpoly"]}}}
    # thứ tự giả thuyết: (ứng viên 1, minarearect), (1, approxpoly), (2, minarearect), (2, approxpoly)
    res = pipeline.run_pipeline(img, cfg, {"localizer": None, "ocr": SeqOcr([0.4, 0.5, 0.9, 0.6])})
    assert res["hypothesis"] == {"candidate_rank": 2, "quad_method": "minarearect", "n_hypotheses": 4}
    assert res["confidence"] == pytest.approx(0.9) and res["bbox"] == (10, 10, 230, 80)
    assert res["loc_score"] == 1.0


def test_hypotheses_margin_and_default(monkeypatch, cfg, img):
    monkeypatch.setattr(pipeline, "localize_ranked", _two_cands)
    cfg = {**cfg, "rectify": {**cfg["rectify"], "quad_method": "minarearect"}}
    hyp = {"top_candidates": 2, "quad_methods": ["minarearect"], "switch_margin": 0.2}
    res = pipeline.run_pipeline(img, {**cfg, "pipeline": {"hypotheses": hyp}},
                                {"localizer": None, "ocr": SeqOcr([0.6, 0.7])})
    assert res["hypothesis"]["candidate_rank"] == 1          # 0.7 không hơn tốt nhất hiện tại 0.6 + 0.2: giữ
    no_hyp = {k: v for k, v in cfg.items() if k != "pipeline"}
    res = pipeline.run_pipeline(img, no_hyp, {"localizer": None, "ocr": SeqOcr([0.1, 0.99])})
    assert res["hypothesis"]["n_hypotheses"] == 1 and res["confidence"] == pytest.approx(0.1)


@pytest.mark.parametrize("method", ["lines", "approxpoly", "minarearect"])
def test_explicit_quad_method_runs_only_that_method(monkeypatch, cfg, img, method):
    """Nêu cách nắn cụ thể → đúng một giả thuyết, dù config bật chọn giả thuyết và lần sau tin cậy hơn."""
    monkeypatch.setattr(pipeline, "localize_ranked", _two_cands)
    assert cfg["pipeline"]["hypotheses"]["top_candidates"] > 1
    res = pipeline.run_pipeline(img, cfg, {"localizer": None, "ocr": SeqOcr([0.1, 0.99])}, quad_method=method)
    assert res["hypothesis"] == {"candidate_rank": 1, "quad_method": method, "n_hypotheses": 1}
    assert res["confidence"] == pytest.approx(0.1)
