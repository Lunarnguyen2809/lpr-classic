"""Các đường tính nhanh phải cho cùng kết quả với cách tính gốc."""
from __future__ import annotations

import os

import cv2
import numpy as np
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from lpr.config import load_config
from lpr.localize import edge
from lpr.localize.color import gray_world
from lpr.localize.ranker import decision_scores
from lpr.ocr import CharClassifier, char_features
from lpr.preprocess import denoise
from lpr.segment import _template_grid, _without_noise, fit_template

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def cfg() -> dict:
    return load_config(os.path.join(ROOT, "config", "default.yaml"))


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.mark.parametrize("h,d", [(30, 11), (257, 11), (700, 11), (257, 1), (257, 4), (257, 0)])
def test_bilateral_strips_equal_single_call(rng, h, d):
    g = cv2.GaussianBlur(rng.integers(0, 256, (h, 320), np.uint8), (5, 5), 0)
    p = {"d": d, "sigma_color": 17, "sigma_space": 17}
    assert np.array_equal(denoise(g, "bilateral", p), cv2.bilateralFilter(g, d, 17, 17))


def test_gray_world_equals_float_formula(rng):
    # cỡ ảnh CCPD, sáng: tổng float32 vượt 2^24 nên trung bình khác cv2.mean, đúng ca từng làm đổi ứng viên
    img = rng.integers(120, 256, (1160, 720, 3), np.uint8)
    img[..., 0] //= 2                                # ám màu
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    ref = np.clip(f * (means.mean() / means), 0, 255).astype(np.uint8)
    assert np.array_equal(gray_world(img), ref)


def test_knn_equals_sklearn(rng):
    chars = rng.integers(0, 256, (400, 32, 16), np.uint8)
    labels = [str(i % 9) for i in range(400)]
    m = CharClassifier("knn").fit(chars, labels)
    q = np.concatenate([chars[:3], rng.integers(0, 256, (20, 32, 16), np.uint8)])   # 3 ảnh trùng mẫu huấn luyện
    X = char_features(q)
    assert np.allclose(m._knn_proba(X), m.knn_.predict_proba(X), atol=1e-6)


def test_knn_batches_equal_one_call(rng, monkeypatch):
    chars = rng.integers(0, 256, (60, 32, 16), np.uint8)
    m = CharClassifier("knn").fit(chars, [str(i % 4) for i in range(60)])
    X = char_features(rng.integers(0, 256, (11, 32, 16), np.uint8))
    whole = m._knn_proba(X)
    monkeypatch.setattr("lpr.ocr.KNN_BATCH", 4)
    assert np.allclose(m._knn_proba(X), whole, atol=1e-6)


def test_knn_refit_does_not_reuse_old_norms(rng):
    a, b = rng.integers(0, 256, (2, 60, 32, 16), np.uint8)
    labels = [str(i % 3) for i in range(60)]
    m = CharClassifier("knn").fit(a, labels)
    m.predict_proba(a[:2], constrain=False)
    m.fit(b[:50], labels[:50])
    X = char_features(a[:5])
    assert np.allclose(m._knn_proba(X), m.knn_.predict_proba(X), atol=1e-6)


def test_ranker_scores_equal_libsvm(rng):
    X = rng.normal(size=(150, 20)).astype(np.float32)
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    for kernel in ("rbf", "linear"):                 # linear đi đường decision_function gốc
        m = make_pipeline(StandardScaler(), SVC(kernel=kernel, class_weight="balanced")).fit(X, y)
        assert np.allclose(decision_scores(m, X[:12]), m.decision_function(X[:12]), atol=1e-9)


def test_ranker_refit_does_not_reuse_old_norms(rng):
    X = rng.normal(size=(150, 20)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    m = make_pipeline(StandardScaler(), SVC()).fit(X, y)
    decision_scores(m, X[:5])
    m.fit(X[:80] * 2, y[:80])
    assert np.allclose(decision_scores(m, X[:5]), m.decision_function(X[:5]), atol=1e-9)


def test_knn_with_too_few_samples_raises_like_sklearn(rng):
    chars = rng.integers(0, 256, (3, 32, 16), np.uint8)
    m = CharClassifier("knn", k=5).fit(chars, ["1", "2", "3"])
    with pytest.raises(ValueError):
        m.predict_proba(chars, constrain=False)


def _fit_template_loop(binary: np.ndarray, cfg: dict) -> tuple:
    """Bản quét từng vị trí (trước khi tối ưu), làm chuẩn so sánh."""
    tp = cfg["segment"]["template"]
    h, w = binary.shape
    sx, sy = w / 220, h / 70
    centers, width = np.asarray(tp["centers_px"], float) * sx, tp["char_width_px"] * sx
    y0, y1 = (int(round(v * sy)) for v in tp["y_range_px"])
    prof = np.count_nonzero(_without_noise(binary)[y0:y1], axis=0).astype(float)
    xs, mid, shift = np.arange(w) + 0.5, w / 2, tp["shift_px"] * sx
    best = (-np.inf, None, None)
    for s in _template_grid(1.0, *tp["scale_range"], tp["scale_step"]):
        for dx in _template_grid(0.0, -shift, shift, 1.0):
            c = mid + (centers - mid) * s + dx
            tent = np.clip(1 - np.abs(xs - c[:, None]) / (width / 2), 0, None).sum(0)
            gap = np.zeros(w, bool)
            for r, left in zip(c[:-1] + width / 2, c[1:] - width / 2):
                gap |= (xs >= r) & (xs < left)
            score = (prof @ tent / tent.sum() - prof[gap].mean()) / (y1 - y0)
            score -= 1e-4 * (abs(dx) / max(shift, 1) + abs(s - 1))
            if score > best[0]:
                best = (score, c, width * s)
    return best[1], best[2], best[0]


@pytest.mark.parametrize("w,h", [(220, 70), (330, 105)])
def test_fit_template_equals_loop(cfg, rng, w, h):
    for i in range(4):
        img = np.zeros((h, w), np.uint8)
        off = int(rng.integers(-8, 9))
        for c in cfg["segment"]["template"]["centers_px"]:
            x = int((c + off + rng.integers(-2, 3)) * w / 220)
            cv2.rectangle(img, (max(x - 7, 0), int(h * .25)), (x + 7, int(h * .75)), 255, 3)
        got, ref = fit_template(img, cfg), _fit_template_loop(img, cfg)
        assert np.allclose(got[0], ref[0]) and got[1:] == pytest.approx(ref[1:])


def test_geometry_prefilter_keeps_same_candidates(cfg, rng, monkeypatch):
    """Vùng bị loại sớm đúng là vùng mà ngưỡng tỉ lệ / diện tích trên candidate_features loại."""
    mask = np.zeros((600, 800), np.uint8)
    for _ in range(60):
        x, y = rng.integers(0, 700), rng.integers(0, 560)
        cv2.rectangle(mask, (int(x), int(y)), (int(x + rng.integers(3, 260)), int(y + rng.integers(3, 80))), 255, -1)
    rects = edge.extract_regions(mask) + [((50, 50), (0.0, 30.0), 0.0)]
    lc = cfg["localize"]
    ok = []
    for r in rects:
        f = edge.candidate_features(r, mask.shape, mask, mask)
        if lc["aspect_range"][0] <= f["aspect"] <= lc["aspect_range"][1] \
                and lc["area_ratio_range"][0] <= f["area_ratio"] <= lc["area_ratio_range"][1]:
            ok.append(r)
    seen = []
    orig = edge.candidate_features
    monkeypatch.setattr(edge, "candidate_features", lambda r, *a: seen.append(r) or orig(r, *a))
    edge.filter_candidates(rects, mask.shape, mask, mask, cfg)
    assert 0 < len(ok) < len(rects) and seen == ok
