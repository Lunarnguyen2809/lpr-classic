"""experiments/try_methods.py: luật tự chọn, kiểm định dấu và cách đếm trong bảng tổng hợp."""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("try_methods", os.path.join(ROOT, "experiments", "try_methods.py"))
tm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tm)

OTHER = "otsu|cca|knn"


def frame(images: dict) -> pd.DataFrame:
    """{(id, masked): {combo: (text, confidence)}}, biển thật luôn là "A"; cách không nêu thì không đọc được."""
    return pd.DataFrame([{"image_id": i, "truth": "A", "masked": masked, "combo": c,
                          "text": reads.get(c, (None, 0.0))[0], "confidence": reads.get(c, (None, 0.0))[1]}
                         for (i, masked), reads in images.items() for c in tm.COMBOS + [tm.REREAD]])


def test_sign_test():
    assert tm.sign_test(0, 0) == 1.0
    assert tm.sign_test(14, 2) == pytest.approx(0.00418, abs=1e-5)


def test_auto_switches_only_past_margin():
    s = tm.summarize(frame({
        ("doi", False): {tm.DEFAULT: ("B", 0.6), OTHER: ("A", 0.7)},
        ("giu", False): {tm.DEFAULT: ("A", 0.6), OTHER: ("B", 0.64)},      # hơn chưa tới 0.05: giữ
        ("khong_doc", False): {OTHER: ("A", 0.4)},                         # mặc định không đọc được, tự chọn vẫn dưới ngưỡng
    }), margin=0.05, threshold=0.5).set_index("method")
    assert s.loc[tm.DEFAULT, ["correct", "accepted", "accepted_wrong"]].tolist() == [1, 2, 1]
    assert s.loc["auto3", ["correct", "gained", "lost", "accepted", "accepted_wrong"]].tolist() == [3, 2, 0, 2, 0]


def test_reread_and_agree():
    s = tm.summarize(frame({
        ("a", False): {tm.DEFAULT: ("B", 0.9), tm.REREAD: ("A", 0.9)},
        ("b", False): {tm.DEFAULT: ("A", 0.9), tm.REREAD: ("A", 0.9)},
        ("a", True): {tm.DEFAULT: ("B", 0.9), tm.REREAD: ("C", 0.9)},
    }), margin=0.05, threshold=0.5).set_index("method")
    assert s.loc["knn_svm", ["correct", "accepted", "false_accept"]].tolist() == [2, 2, 1]
    assert s.loc["agree", ["correct", "accepted", "accepted_wrong", "false_accept"]].tolist() == [1, 1, 0, 0]


def test_erase_plate_only_touches_plate_area():
    img = np.random.default_rng(0).integers(0, 255, (100, 200, 3), np.uint8)
    out = tm.erase_plate(img, (80, 40, 120, 60))
    assert (out[:30] == img[:30]).all() and (out[:, :70] == img[:, :70]).all()
    assert (out[40:60, 80:120] != img[40:60, 80:120]).any()
