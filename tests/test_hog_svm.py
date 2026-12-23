"""Test localize/hog_svm (SPEC mục 8.7), dùng ảnh tổng hợp, không cần dataset."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from lpr.config import load_config
from lpr.io_utils import write_image
from lpr.localize import hog_svm
from lpr.localize.hog_svm import (
    build_patch_dataset,
    build_patch_dataset_grouped,
    cross_validate_by_image,
    extract_hog,
    image_folds,
    load_model,
    localize_edge_svm,
    save_model,
    score_candidates,
    train_svm,
)
from lpr.types import Candidate, PlateRecord

BOX = (260, 200, 460, 262)


def _plate_img() -> np.ndarray:
    img = np.full((400, 720, 3), 200, np.uint8)
    plate = np.full((BOX[3] - BOX[1], BOX[2] - BOX[0], 3), 255, np.uint8)
    for x in range(10, plate.shape[1] - 10, 22):
        cv2.rectangle(plate, (x, 10), (x + 8, plate.shape[0] - 10), (0, 0, 0), -1)
    img[BOX[1]:BOX[3], BOX[0]:BOX[2]] = plate
    return img


def _cand(bbox, score=0.0) -> Candidate:
    x1, y1, x2, y2 = bbox
    quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    return Candidate(bbox=bbox, quad=quad, score=score, method="edge", features={"aspect": 3.0})


@pytest.fixture
def cfg() -> dict:
    return load_config()


@pytest.fixture
def toy(cfg):
    """Dữ liệu HOG: dương = sọc dọc (giống chữ), âm = nhiễu/phẳng."""
    rng = np.random.default_rng(0)
    pos, neg = [], []
    for _ in range(30):
        p = np.full((40, 120), 255, np.uint8)
        for x in range(6, 114, 14):
            cv2.rectangle(p, (x, 6), (x + 6, 34), 0, -1)
        pos.append(extract_hog(p, cfg))
        neg.append(extract_hog(rng.integers(0, 256, (40, 120)).astype(np.uint8), cfg))
    X = np.stack(pos + neg)
    y = np.array([1] * 30 + [0] * 30)
    return X, y


def test_extract_hog_shape_and_resize(cfg):
    a = extract_hog(np.zeros((50, 200), np.uint8), cfg)
    b = extract_hog(np.full((13, 31), 90, np.uint8), cfg)
    w, h = cfg["hog_svm"]["patch_size"]
    ppc, cpb = cfg["hog_svm"]["pixels_per_cell"], cfg["hog_svm"]["cells_per_block"]
    n = ((w // ppc[0] - cpb[0] + 1) * (h // ppc[1] - cpb[1] + 1)
         * cpb[0] * cpb[1] * cfg["hog_svm"]["orientations"])
    assert a.ndim == 1 and a.shape == b.shape == (n,)
    assert np.issubdtype(a.dtype, np.floating)
    assert np.array_equal(extract_hog(np.zeros((50, 200, 3), np.uint8), cfg), a)  # BGR -> xám


def test_train_svm_cv_and_fit(cfg, toy):
    X, y = toy
    model, cv = train_svm(X, y, cfg)
    assert cv["n_splits"] == 5 and len(cv["folds"]) == 5
    assert cv["n_pos"] == 30 and cv["n_neg"] == 30
    for m in ("accuracy", "precision", "recall", "f1"):
        assert 0.0 <= cv[m] <= 1.0
    assert cv["accuracy"] > 0.9
    assert (model.predict(X) == y).mean() > 0.95
    _, cv2_ = train_svm(X, y, cfg)  # seed cố định -> lặp lại được
    assert cv2_["folds"] == cv["folds"]


def test_save_load_roundtrip(cfg, toy, tmp_path):
    model, _ = train_svm(*toy, cfg)
    path = str(tmp_path / "sub" / "dir" / "svm.joblib")
    save_model(model, path)  # tự tạo thư mục cha
    m2 = load_model(path)
    np.testing.assert_allclose(m2.decision_function(toy[0]), model.decision_function(toy[0]))


def test_score_candidates_order_and_fields(cfg, toy):
    model, _ = train_svm(*toy, cfg)
    img = _plate_img()
    cands = [_cand((20, 20, 220, 82), 0.9), _cand(BOX, 0.1), _cand((500, 300, 700, 360), 0.5)]
    out = score_candidates(img, cands, model, cfg)
    assert len(out) == 3
    assert all(c.method == "edge_svm" for c in out)
    scores = [c.score for c in out]
    assert scores == sorted(scores, reverse=True)
    assert out[0].bbox == BOX  # vùng biển thật phải đứng đầu
    assert out[0].features == {"aspect": 3.0} and out[0].quad.shape == (4, 2)
    assert cands[1].method == "edge" and cands[1].score == 0.1  # input không bị sửa
    assert score_candidates(img, [], model, cfg) == []


def test_localize_edge_svm_sorted_with_spec_fields(cfg, toy):
    model, _ = train_svm(*toy, cfg)
    cands = localize_edge_svm(_plate_img(), model, cfg)
    assert cands
    assert all(isinstance(c, Candidate) and c.method == "edge_svm" for c in cands)
    assert all(c.quad.shape == (4, 2) and len(c.bbox) == 4 for c in cands)
    scores = [c.score for c in cands]
    assert scores == sorted(scores, reverse=True)


def _records(tmp_path, split="tune", n=2) -> list[PlateRecord]:
    recs = []
    for i in range(n):
        p = str(tmp_path / f"im{i}.png")
        write_image(p, _plate_img())
        recs.append(PlateRecord(image_id=f"im{i}", path=p, source="ccpd", subset="base",
                                split=split, bbox=BOX))
    return recs


def test_build_patch_dataset_labels(cfg, tmp_path):
    recs = _records(tmp_path)
    X, y = build_patch_dataset(recs, cfg)
    neg = cfg["hog_svm"]["neg_per_pos"]
    assert X.shape[0] == y.shape[0] == len(recs) * (1 + neg)
    assert set(np.unique(y)) == {0, 1}
    assert int((y == 1).sum()) == len(recs) and int((y == 0).sum()) == len(recs) * neg
    X2, y2 = build_patch_dataset(recs, cfg)  # tái lập được
    np.testing.assert_array_equal(X, X2)
    np.testing.assert_array_equal(y, y2)


def test_build_patch_dataset_rejects_non_tune(cfg, tmp_path):
    with pytest.raises(ValueError):
        build_patch_dataset(_records(tmp_path, split="test"), cfg)


def test_random_boxes_iou_below_threshold():
    rng = np.random.default_rng(1)
    boxes = hog_svm._random_boxes(BOX, (400, 720), 10, rng)
    assert boxes
    for b in boxes:
        assert hog_svm.iou(b, BOX) < hog_svm.NEG_IOU_MAX
        assert 0 <= b[0] < b[2] <= 720 and 0 <= b[1] < b[3] <= 400


def test_random_boxes_respects_aspect_and_is_deterministic():
    lo, hi = 3.0, 4.0
    boxes = hog_svm._random_boxes(BOX, (400, 720), 20, np.random.default_rng(7), aspect=(lo, hi))
    assert boxes
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        # bh = int(bw / ratio) cắt phần lẻ: w/h >= lo, và w/(h+1) < hi
        assert w / h >= lo
        assert w / (h + 1) < hi
    again = hog_svm._random_boxes(BOX, (400, 720), 20, np.random.default_rng(7), aspect=(lo, hi))
    assert boxes == again


# ---------- Kiểm chứng chéo theo ảnh (#67) ----------

def test_grouped_dataset_keeps_image_id_and_matches_old(cfg, tmp_path):
    recs = _records(tmp_path, n=3)
    X, y, groups = build_patch_dataset_grouped(recs, cfg)
    X0, y0 = build_patch_dataset(recs, cfg)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)
    per_image = 1 + cfg["hog_svm"]["neg_per_pos"]
    assert list(groups) == [r.image_id for r in recs for _ in range(per_image)]


def _patches(n_images: int, per_image: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """y và groups như build_patch_dataset: mỗi ảnh 1 dương rồi các âm."""
    return np.tile([1] + [0] * (per_image - 1), n_images), np.repeat([f"im{i:03d}" for i in range(n_images)], per_image)


def test_image_folds_never_split_an_image():
    """Không ảnh nào nằm ở cả hai phía; cách chia theo patch thì có."""
    from sklearn.model_selection import StratifiedKFold

    y, groups = _patches(23)
    folds = image_folds(y, groups, seed=42)
    assert len(folds) == 5
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])
        assert sorted([*tr, *te]) == list(range(len(y)))
        assert y[te].sum() == len(set(groups[te]))                   # mỗi ảnh validation có đủ mẫu dương của nó
    assert sorted(i for _, te in folds for i in te) == list(range(len(y)))   # mỗi patch được chấm đúng một lần
    old = StratifiedKFold(5, shuffle=True, random_state=42).split(groups, y)
    assert any(set(groups[tr]) & set(groups[te]) for tr, te in old)


def test_image_folds_deterministic_and_seed_changes_split():
    y, groups = _patches(23)
    sides = [[sorted(set(groups[te])) for _, te in image_folds(y, groups, seed)] for seed in (1, 1, 2)]
    assert sides[0] == sides[1] != sides[2]


def test_image_folds_rejects_bad_groups():
    y, groups = _patches(4)
    with pytest.raises(ValueError):
        image_folds(y, groups, seed=0)          # 4 ảnh, 5 fold
    with pytest.raises(ValueError):
        image_folds(y, groups[:-1], seed=0)


def test_cross_validate_by_image_has_no_leak(cfg):
    """Đặc trưng chỉ mã hóa "ảnh nào" và nhãn ngẫu nhiên theo ảnh: chia theo patch học thuộc được, theo ảnh thì không."""
    n, per = 40, 5
    label = np.random.default_rng(0).permutation([0, 1] * (n // 2))
    groups = np.repeat([f"im{i:03d}" for i in range(n)], per)
    X, y = np.repeat(np.eye(n, dtype=np.float32), per, axis=0), np.repeat(label, per)
    leaky = train_svm(X, y, cfg)[1]
    clean = cross_validate_by_image(X, y, groups, cfg)
    assert leaky["accuracy"] == 1.0 and clean["accuracy"] < 0.7
    assert clean["n_images"] == n and clean["n_splits"] == len(clean["folds"]) == 5
    assert set(clean) - {"n_images"} == set(leaky)
