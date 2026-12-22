"""Test OCR cổ điển (cuối kỳ C4): crop_char, template / kNN, ràng buộc vị trí, read_plate."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from lpr.config import load_config
from lpr.ocr import (CHAR_H, CHAR_W, GROUPS, CharClassifier, crop_char, normalize_plate,
                     read_plate)
from lpr.types import CharBox

GLYPHS = list("ABDEH0123456789")


def _glyph(ch: str, dx: int = 0, dy: int = 0, thick: int = 2) -> np.ndarray:
    img = np.zeros((CHAR_H, CHAR_W), np.uint8)
    cv2.putText(img, ch, (1 + dx, 26 + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 255, thick)
    return img


def _dataset():
    chars, labels = [], []
    for ch in GLYPHS:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                chars.append(_glyph(ch, dx, dy))
                labels.append(ch)
    return np.stack(chars), labels


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config("config/default.yaml")


def test_crop_char_keeps_aspect_and_size():
    img = np.zeros((70, 220), np.uint8)
    img[20:50, 100:104] = 255                       # nét "1" hẹp cao 30
    out = crop_char(img, CharBox(100, 20, 104, 50), pad=0)
    assert out.shape == (CHAR_H, CHAR_W)
    cols = np.flatnonzero(out.max(0))
    assert cols.size < CHAR_W / 2                    # đệm hai bên, không kéo giãn nét hẹp
    assert abs(cols.mean() - (CHAR_W - 1) / 2) <= 1.5
    assert crop_char(img, CharBox(5, 5, 5, 5)).shape == (CHAR_H, CHAR_W)   # hộp rỗng không lỗi


@pytest.mark.parametrize("method", ["template", "knn", "svm"])
def test_classifier_recognises_clean_glyphs(method):
    X, y = _dataset()
    m = CharClassifier(method, k=3).fit(X, y)
    test = np.stack([_glyph(c) for c in GLYPHS])
    pred, prob = m.predict(test, constrain=False)
    assert sum(p == g for p, g in zip(pred, GLYPHS)) >= len(GLYPHS) - 1
    assert np.all((prob > 0) & (prob <= 1))


def test_constrain_masks_invalid_classes():
    X, y = _dataset()
    m = CharClassifier("knn", k=3).fit(X, y)
    zero = _glyph("0")
    free, _ = m.predict(zero[None], constrain=False)
    assert free == ["0"]
    pos1, p = m.predict(zero[None], positions=[1], constrain=True)   # ô 1 chỉ nhận chữ cái
    assert pos1[0] in GROUPS[1] and pos1[0] != "0"
    proba = m.predict_proba(zero[None], positions=[1], constrain=True)[0]
    allowed = [i for i, c in enumerate(m.classes_) if c in GROUPS[1]]
    assert proba.sum() == pytest.approx(1.0)
    assert proba[[i for i in range(len(m.classes_)) if i not in allowed]].sum() == 0
    with pytest.raises(ValueError):
        m.predict_proba(zero[None], constrain=True)


def _as_cropped(g: np.ndarray) -> np.ndarray:
    """Đi qua đúng đường cắt của read_plate (đặt vào biển rồi crop_char), như build_chars làm."""
    canvas = np.zeros((70, 220), np.uint8)
    canvas[19:19 + CHAR_H, 100:100 + CHAR_W] = g
    return crop_char(canvas, CharBox(100, 19, 100 + CHAR_W, 19 + CHAR_H))


def test_read_plate_end_to_end(cfg):
    X, y = _dataset()
    m = CharClassifier("knn", k=3).fit(np.stack([_as_cropped(g) for g in X]), y)
    text = "AB01234"
    plate = np.full((70, 220, 3), (160, 60, 20), np.uint8)             # nền xanh, chữ trắng
    boxes = []
    for i, c in enumerate(cfg["segment"]["template"]["centers_px"]):
        x0 = int(c - CHAR_W / 2)
        g = cv2.resize(_glyph(text[i]), (CHAR_W, CHAR_H))
        plate[19:19 + CHAR_H, x0:x0 + CHAR_W][g > 0] = 255
        boxes.append(CharBox(x0, 19, x0 + CHAR_W, 19 + CHAR_H))
    gray, binary = normalize_plate(plate, cfg)
    assert gray[30, 2] < 128 and binary[30, 2] == 0                    # nền tối sau chuẩn hoá
    out = read_plate(plate, boxes, m, cfg, constrain=False)
    assert out["text"] == text
    assert 0 < out["confidence"] <= 1 and len(out["char_probs"]) == 7
    assert read_plate(plate, boxes[:6], m, cfg)["text"] is None


def test_svm_calibrate_temperature_and_constrain():
    X, y = _dataset()
    m = CharClassifier("svm").fit(X, y)
    assert m.temperature == 1.0
    t = m.calibrate(X, y, [2] * len(y))                     # ô 2–6: chữ hoặc số, nhận mọi GLYPHS
    assert t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0) and m.temperature == t
    p = m.predict_proba(_glyph("0")[None], positions=[1], constrain=True)[0]
    assert p.sum() == pytest.approx(1.0)
    assert p[[i for i, c in enumerate(m.classes_) if c not in GROUPS[1]]].sum() == 0
    assert CharClassifier("knn").calibrate(X, y, [2] * len(y)) == 0.05   # không phải svm: giữ nguyên

