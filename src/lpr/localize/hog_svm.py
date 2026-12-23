# OWNER: A
"""Phương pháp A+SVM: chấm điểm lại ứng viên bằng HOG + LinearSVC (SPEC mục 8.7)."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Iterable

import cv2
import joblib
import numpy as np
from skimage.feature import hog

from lpr.evaluate import iou
from lpr.io_utils import ensure_dir, read_image
from lpr.localize.edge import localize_edge
from lpr.types import BBox, Candidate, PlateRecord

if TYPE_CHECKING:
    from sklearn.svm import LinearSVC

NEG_IOU_MAX = 0.3          # ứng viên/vùng ngẫu nhiên có IoU với bbox thật < ngưỡng này mới là mẫu âm
RANDOM_ASPECT = (2.0, 6.0)  # mặc định khi không truyền aspect; build_patch_dataset lấy từ cfg["localize"]["aspect_range"]
RANDOM_WIDTH_FRAC = (0.08, 0.45)  # rộng vùng ngẫu nhiên so với rộng ảnh
RANDOM_TRIES = 30


def _to_gray(patch: np.ndarray) -> np.ndarray:
    if patch.ndim == 3:
        return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return patch


def extract_hog(patch: np.ndarray, cfg: dict) -> np.ndarray:
    """Trích đặc trưng HOG.

    Input: patch xám uint8 (bất kỳ kích thước, sẽ resize về cfg["hog_svm"]["patch_size"]).
    Output: vector đặc trưng 1 chiều float.
    Patch 3 kênh (BGR) được đổi sang xám cho an toàn.
    """
    hc = cfg["hog_svm"]
    w, h = hc["patch_size"]
    gray = _to_gray(patch)
    if gray.shape[0] < 1 or gray.shape[1] < 1:
        raise ValueError("patch rỗng")
    interp = cv2.INTER_AREA if gray.shape[1] > w or gray.shape[0] > h else cv2.INTER_LINEAR
    gray = cv2.resize(gray, (int(w), int(h)), interpolation=interp)
    feat = hog(
        gray,
        orientations=int(hc["orientations"]),
        pixels_per_cell=tuple(hc["pixels_per_cell"]),
        cells_per_block=tuple(hc["cells_per_block"]),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return feat.astype(np.float32)


def _crop(gray: np.ndarray, bbox: BBox) -> np.ndarray | None:
    """Cắt bbox (x1, y1, x2, y2) trong biên ảnh; None nếu rỗng."""
    ih, iw = gray.shape[:2]
    x1, y1 = max(0, bbox[0]), max(0, bbox[1])
    x2, y2 = min(iw, bbox[2]), min(ih, bbox[3])
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return gray[y1:y2, x1:x2]


def _random_boxes(gt: BBox, shape: tuple[int, int], n: int, rng: np.random.Generator,
                  aspect: tuple[float, float] = RANDOM_ASPECT) -> list[BBox]:
    """Sinh tối đa n vùng ngẫu nhiên dạng chữ nhật ngang (tỉ lệ rộng/cao trong aspect), IoU với gt < NEG_IOU_MAX."""
    ih, iw = shape
    out: list[BBox] = []
    for _ in range(RANDOM_TRIES * max(n, 1)):
        if len(out) >= n:
            break
        bw = int(rng.uniform(*RANDOM_WIDTH_FRAC) * iw)
        bh = int(bw / rng.uniform(*aspect))
        if bw < 8 or bh < 4 or bw >= iw or bh >= ih:
            continue
        x1 = int(rng.integers(0, iw - bw + 1))
        y1 = int(rng.integers(0, ih - bh + 1))
        box = (x1, y1, x1 + bw, y1 + bh)
        if iou(box, gt) < NEG_IOU_MAX:
            out.append(box)
    return out


def build_patch_dataset(records: list[PlateRecord], cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Dựng tập patch huấn luyện, chỉ từ split tune.

    Dương: crop bbox thật. Âm: ứng viên sai của localize_edge (IoU < 0.3) + vùng ngẫu nhiên
    (tổng neg_per_pos âm cho mỗi dương).
    Output: (X đặc trưng HOG shape (N, D), y nhãn 0/1 shape (N,)).
    Raise ValueError nếu có record không thuộc split tune. Ngẫu nhiên dùng cfg["seed"]
    (mỗi ảnh một generator riêng seed + chỉ số) nên kết quả lặp lại được.
    """
    X, y, _ = build_patch_dataset_grouped(records, cfg)
    return X, y


def build_patch_dataset_grouped(records: list[PlateRecord], cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Như build_patch_dataset, thêm groups = image_id của ảnh mà từng patch được cắt ra (shape (N,)).

    groups dùng cho cross_validate_by_image, để mọi patch của một ảnh nằm trong cùng một fold.
    """
    bad = [r.image_id for r in records if r.split != "tune"]
    if bad:
        raise ValueError(f"build_patch_dataset chỉ nhận split tune, gặp {len(bad)} record khác: {bad[:3]}")
    n_neg = int(cfg["hog_svm"]["neg_per_pos"])
    seed = int(cfg.get("seed", 42))
    aspect = tuple(cfg["localize"]["aspect_range"])  # cùng dải với localize_edge
    feats: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[str] = []
    for i, r in enumerate(records):
        img = read_image(r.path)
        gray = _to_gray(img)
        pos = _crop(gray, r.bbox)
        if pos is None:
            continue
        feats.append(extract_hog(pos, cfg))
        labels.append(1)
        groups.append(r.image_id)
        neg_boxes: list[BBox] = []
        for c in localize_edge(img, cfg):  # đã sắp theo điểm giảm dần
            if len(neg_boxes) >= n_neg:
                break
            if iou(c.bbox, r.bbox) < NEG_IOU_MAX:
                neg_boxes.append(c.bbox)
        rng = np.random.default_rng(seed + i)
        neg_boxes += _random_boxes(r.bbox, gray.shape[:2], n_neg - len(neg_boxes), rng, aspect)
        for b in neg_boxes:
            patch = _crop(gray, b)
            if patch is not None:
                feats.append(extract_hog(patch, cfg))
                labels.append(0)
                groups.append(r.image_id)
    if not feats:
        raise ValueError("không dựng được mẫu nào")
    return np.stack(feats), np.asarray(labels, dtype=np.int64), np.asarray(groups)


def _make_svm(cfg: dict) -> "LinearSVC":
    from sklearn.svm import LinearSVC

    return LinearSVC(C=float(cfg["hog_svm"]["C"]), random_state=int(cfg.get("seed", 42)), max_iter=10000)


def _cv_metrics(X: np.ndarray, y: np.ndarray, splits: Iterable[tuple[np.ndarray, np.ndarray]], cfg: dict) -> dict:
    """Với mỗi (train, validation) trong splits: huấn luyện lại SVM rồi chấm patch validation. Output: dict CV của train_svm."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    folds: list[dict] = []
    for tr, te in splits:
        pred = _make_svm(cfg).fit(X[tr], y[tr]).predict(X[te])
        folds.append({
            "accuracy": float(accuracy_score(y[te], pred)),
            "precision": float(precision_score(y[te], pred, zero_division=0)),
            "recall": float(recall_score(y[te], pred, zero_division=0)),
            "f1": float(f1_score(y[te], pred, zero_division=0)),
        })
    cv: dict = {"n_splits": len(folds), "n_samples": int(len(y)),
                "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum())}
    for m in ("accuracy", "precision", "recall", "f1"):
        vals = np.array([f[m] for f in folds])
        cv[m] = float(vals.mean())
        cv[m + "_std"] = float(vals.std())
    cv["folds"] = folds
    return cv


def train_svm(X: np.ndarray, y: np.ndarray, cfg: dict) -> tuple["LinearSVC", dict]:
    """Huấn luyện LinearSVC với C = cfg["hog_svm"]["C"].

    Output: (model đã fit trên toàn bộ dữ liệu, dict kết quả cross-validation 5 fold).
    Dict CV: {"n_splits", "n_samples", "n_pos", "n_neg", "accuracy", "precision", "recall", "f1"
    (trung bình các fold), "<metric>_std", "folds": [dict metric từng fold]}.
    CV dùng StratifiedKFold(5, shuffle=True, random_state=cfg["seed"]); model cuối fit trên toàn bộ X.
    CV này chia theo PATCH: patch của một ảnh có thể nằm ở cả hai phía. Số để báo cáo lấy từ cross_validate_by_image.
    """
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(cfg.get("seed", 42)))
    return _make_svm(cfg).fit(X, y), _cv_metrics(X, y, skf.split(X, y), cfg)


def image_folds(y: np.ndarray, groups: np.ndarray, seed: int,
                n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chia fold theo ẢNH: mọi patch cùng groups nằm trọn một phía. Output: list (chỉ số train, chỉ số validation).

    Xáo thứ tự ảnh bằng seed rồi giao cho GroupKFold, nên lặp lại được và không phụ thuộc thứ tự nhóm trong splits.csv.
    Raise ValueError nếu groups lệch độ dài với y, hoặc có ít ảnh hơn n_splits.
    """
    from sklearn.model_selection import GroupKFold

    if len(groups) != len(y):
        raise ValueError(f"groups có {len(groups)} phần tử, y có {len(y)}")
    names, idx = np.unique(groups, return_inverse=True)
    shuffled = np.random.default_rng(seed).permutation(len(names))[idx]
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups=shuffled))


def cross_validate_by_image(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: dict,
                            seed: int | None = None) -> dict:
    """Kiểm chứng chéo 5 fold chia theo ảnh (groups từ build_patch_dataset_grouped), mỗi fold huấn luyện lại từ đầu.

    Output: dict CV như train_svm, thêm "n_images". Đây là F1 phân loại PATCH, không phải F1 định vị trên ảnh.
    seed mặc định cfg["seed"], chỉ đổi cách chia fold.
    """
    folds = image_folds(y, groups, int(cfg.get("seed", 42)) if seed is None else seed)
    return {**_cv_metrics(X, y, folds, cfg), "n_images": int(len(np.unique(groups)))}


def save_model(model, path: str) -> None:
    """Lưu model bằng joblib, tự tạo thư mục cha."""
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    joblib.dump(model, path)


def load_model(path: str):
    """Nạp model đã lưu bằng joblib."""
    return joblib.load(path)


def score_candidates(img: np.ndarray, candidates: list[Candidate], model, cfg: dict) -> list[Candidate]:
    """Chấm điểm lại ứng viên bằng SVM.

    Input: ảnh BGR gốc, danh sách ứng viên, model, cfg.
    Output: list Candidate mới với score = decision_function, method = "edge_svm", sắp giảm dần.
    Ứng viên có bbox rỗng sau khi cắt trong biên ảnh bị bỏ. Không lọc theo score_threshold
    (để tính Recall@k); ai cần thì lọc `score >= cfg["hog_svm"]["score_threshold"]`.
    """
    gray = _to_gray(img)
    kept: list[Candidate] = []
    feats: list[np.ndarray] = []
    for c in candidates:
        patch = _crop(gray, c.bbox)
        if patch is None:
            continue
        kept.append(c)
        feats.append(extract_hog(patch, cfg))
    if not kept:
        return []
    scores = model.decision_function(np.stack(feats))
    out = [Candidate(bbox=c.bbox, quad=c.quad.copy(), score=float(s), method="edge_svm",
                     features=dict(c.features)) for c, s in zip(kept, scores)]
    out.sort(key=lambda c: -c.score)
    return out


def localize_edge_svm(img: np.ndarray, model, cfg: dict) -> list[Candidate]:
    """localize_edge rồi score_candidates. Output: list Candidate theo tọa độ ảnh gốc."""
    return score_candidates(img, localize_edge(img, cfg), model, cfg)
