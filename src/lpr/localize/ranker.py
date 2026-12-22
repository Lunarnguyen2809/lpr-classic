# OWNER: A
"""Xếp hạng lại ứng viên edge ∪ color (cuối kỳ, plan/cuoi-ki.md C1b/C1c).

Mỗi ứng viên → vector đặc trưng = HOG (ảnh xám, như hog_svm) + màu (tỉ lệ xanh, trắng, chuyển tiếp
xanh–trắng, thống kê S/V) + hình học (tỉ lệ, diện tích, góc, vị trí) + nguồn (edge/color, điểm heuristic).
Bộ phân loại cổ điển (StandardScaler + SVM) học trên chính các ứng viên mà pipeline sinh ra, nên mẫu âm
là mẫu âm khó thật (logo, chữ hãng, lưới tản nhiệt, vùng xanh của thân xe).

Khác hog_svm giữa kỳ: (1) xếp hạng cả ứng viên màu; (2) thêm đặc trưng màu và hình học;
(3) huấn luyện trên train-ck, kiểm chứng chéo theo ẢNH (GroupKFold) chứ không theo patch.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from lpr.fastmath import matmul
from lpr.localize.color import _params as color_params, blue_mask, localize_edge_color, transition_mask
from lpr.localize.hog_svm import _crop, _to_gray, extract_hog
from lpr.types import Candidate

HAND_FEATURES = ["blue_strict", "blue_loose", "white", "transition", "s_mean", "v_mean", "v_std",
                 "aspect", "log_area_ratio", "abs_angle", "cx", "cy", "w_frac", "is_color", "heuristic"]


def _box_hsv_stats(hsv: np.ndarray, bbox: tuple[int, int, int, int], p: dict) -> list[float]:
    x1, y1, x2, y2 = bbox
    roi = hsv[y1:y2, x1:x2]
    if roi.size == 0:
        return [0.0] * 7
    (s1, v1), (s2, v2) = p["sv_levels"][0], p["sv_levels"][-1]
    strict = blue_mask(roi, p["h_range"], s1, v1)
    loose = blue_mask(roi, p["h_range"], s2, v2)
    white = cv2.inRange(roi, np.array([0, 0, p["white"]["v_min"]], np.uint8),
                        np.array([179, p["white"]["s_max"], 255], np.uint8))
    trans = transition_mask(roi, loose, p)
    return [float((strict > 0).mean()), float((loose > 0).mean()), float((white > 0).mean()),
            float((trans > 0).mean()), float(roi[:, :, 1].mean() / 255), float(roi[:, :, 2].mean() / 255),
            float(roi[:, :, 2].std() / 255)]


def hand_features(hsv: np.ndarray, cand: Candidate, p: dict) -> np.ndarray:
    """Đặc trưng màu + hình học + nguồn của một ứng viên (thứ tự theo HAND_FEATURES)."""
    ih, iw = hsv.shape[:2]
    x1, y1, x2, y2 = cand.bbox
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    f = cand.features
    aspect = f.get("aspect", w / h)
    area_ratio = f.get("area_ratio", w * h / (iw * ih))
    geo = [min(aspect, 10.0), math.log(max(area_ratio, 1e-5)), abs(f.get("angle", 0.0)) / 90,
           (x1 + x2) / 2 / iw, (y1 + y2) / 2 / ih, w / iw,
           1.0 if cand.method == "color" else 0.0, float(cand.score)]
    return np.asarray(_box_hsv_stats(hsv, cand.bbox, p) + geo, dtype=np.float32)


def candidate_vectors(img: np.ndarray, cands: list[Candidate], cfg: dict) -> tuple[list[Candidate], np.ndarray]:
    """Vector đặc trưng (HOG ⊕ hand) cho từng ứng viên. Bỏ ứng viên có bbox rỗng sau khi cắt biên.

    Output: (ứng viên giữ lại, ma trận (N, D) float32). Không còn ứng viên nào → ([], mảng (0, 0)).
    """
    gray = _to_gray(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    p = color_params(cfg)
    kept, rows = [], []
    for c in cands:
        patch = _crop(gray, c.bbox)
        if patch is None:
            continue
        kept.append(c)
        rows.append(np.concatenate([extract_hog(patch, cfg), hand_features(hsv, c, p)]))
    if not kept:
        return [], np.zeros((0, 0), np.float32)
    return kept, np.stack(rows)


def decision_scores(model, X: np.ndarray) -> np.ndarray:
    """model.decision_function(X); với StandardScaler + SVC RBF hai lớp thì tính bằng tích ma trận.

    Cùng công thức f(x) = Σ αᵢ·exp(−γ‖x − svᵢ‖²) + b, sai khác cỡ làm tròn số thực, nhanh hơn vòng lặp libsvm.
    """
    svc = model.steps[-1][1] if isinstance(model, Pipeline) else None
    if not (isinstance(svc, SVC) and svc.kernel == "rbf" and len(svc.classes_) == 2):
        return model.decision_function(X)
    Z = np.asarray(model[:-1].transform(X), dtype=np.float64)
    sv = svc.support_vectors_
    cached_sv, sv_sq = getattr(svc, "_lpr_sv_sq", (None, None))   # ‖sv‖² tính một lần cho mỗi lần fit
    if cached_sv is not sv:
        sv_sq = np.einsum("ij,ij->i", sv, sv)
        svc._lpr_sv_sq = (sv, sv_sq)
    d2 = np.einsum("ij,ij->i", Z, Z)[:, None] + sv_sq[None] - 2.0 * matmul(Z, sv.T)
    return np.exp(-svc._gamma * np.maximum(d2, 0.0)) @ svc.dual_coef_[0] + svc.intercept_[0]


def rank_candidates(img: np.ndarray, cands: list[Candidate], model, cfg: dict) -> list[Candidate]:
    """Chấm điểm lại bằng model (có decision_function), sắp giảm dần. method = "<gốc>_rank"."""
    kept, X = candidate_vectors(img, cands, cfg)
    if not kept:
        return []
    scores = decision_scores(model, X)
    out = [Candidate(bbox=c.bbox, quad=c.quad.copy(), score=float(s), method=f"{c.method}_rank",
                     features={**c.features, "heuristic": c.score}) for c, s in zip(kept, scores)]
    out.sort(key=lambda c: -c.score)
    return out


def localize_ranked(img: np.ndarray, model, cfg: dict) -> list[Candidate]:
    """Pipeline định vị cuối kỳ: localize_edge_color rồi rank_candidates. Tọa độ ảnh gốc."""
    return rank_candidates(img, localize_edge_color(img, cfg), model, cfg)
