import numpy as np

from lpr.config import load_config
from lpr.evaluate import iou
from lpr.localize.color import localize_edge_color
from lpr.localize.ranker import HAND_FEATURES, candidate_vectors, rank_candidates
from lpr.types import Candidate
from test_localize_color import _plate_image

CFG = load_config()


class _BlueModel:
    """Model giả: điểm = tỉ lệ pixel xanh chặt (cột HAND_FEATURES[0])."""

    def __init__(self, n_hand: int):
        self.col = -n_hand + HAND_FEATURES.index("blue_strict")

    def decision_function(self, X):
        return X[:, self.col]


def _box(x1, y1, x2, y2):
    q = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    return Candidate(bbox=(x1, y1, x2, y2), quad=q, score=0.3, method="edge")


def test_candidate_vectors_shape_and_drop_empty():
    img, gt = _plate_image()
    kept, X = candidate_vectors(img, [_box(*gt), _box(10, 10, 60, 30), _box(900, 900, 950, 920)], CFG)
    assert len(kept) == 2 and X.shape[0] == 2  # hộp ngoài ảnh bị bỏ
    assert X.dtype == np.float32 and np.isfinite(X).all()
    assert X[0, -1] == np.float32(0.3)  # cột cuối = điểm heuristic


def test_rank_candidates_orders_by_model():
    img, gt = _plate_image(body_blue=True)
    cands = [_box(10, 10, 200, 60), _box(*gt)]
    ranked = rank_candidates(img, cands, _BlueModel(len(HAND_FEATURES)), CFG)
    assert iou(ranked[0].bbox, gt) == 1.0
    assert ranked[0].method == "edge_rank" and ranked[0].features["heuristic"] == 0.3
    assert ranked[0].score >= ranked[1].score


def test_rank_on_pipeline_candidates():
    img, gt = _plate_image(body_blue=True)
    ranked = rank_candidates(img, localize_edge_color(img, CFG), _BlueModel(len(HAND_FEATURES)), CFG)
    assert ranked and max(iou(c.bbox, gt) for c in ranked) >= 0.5
