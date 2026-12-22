"""Cache quad dự đoán của experiments/eval_plate_ocr.py phải đổi khi config / model đổi."""
from __future__ import annotations

import copy
import importlib.util
import os

import numpy as np
import pytest

from lpr.config import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("eval_plate_ocr", os.path.join(ROOT, "experiments", "eval_plate_ocr.py"))
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


@pytest.fixture
def cfg() -> dict:
    return load_config(os.path.join(ROOT, "config", "default.yaml"))


def test_cache_key_follows_quad_inputs(cfg, tmp_path, monkeypatch):
    model = tmp_path / "ranker.joblib"
    model.write_bytes(b"a")
    base = ev.cache_key(cfg, str(model))
    other = copy.deepcopy(cfg)
    other["ocr"]["reject_threshold"] = 0.9           # không ảnh hưởng quad
    assert ev.cache_key(other, str(model)) == base
    other["rectify"]["quad_method"] = "approxpoly"
    assert ev.cache_key(other, str(model)) != base
    monkeypatch.setattr(ev, "LINES_OFFSET", np.asarray(ev.LINES_OFFSET) + 0.01)
    assert ev.cache_key(cfg, str(model)) != base
    monkeypatch.undo()
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "rectify.py").write_text("x = 1")
    monkeypatch.setattr(ev, "PKG", str(pkg))
    before = ev.cache_key(cfg, str(model))
    (pkg / "rectify.py").write_text("x = 2")         # sửa code nắn → khoá đổi
    assert ev.cache_key(cfg, str(model)) != before
    monkeypatch.undo()
    model.write_bytes(b"b")
    assert ev.cache_key(cfg, str(model)) != base
