# OWNER: B
"""Nhận dạng ký tự cổ điển (cuối kỳ C4, issue #49): template NCC, kNN trên HOG; ràng buộc nhóm vị trí.

Biển CCPD có 7 ô cố định: ô 0 = tỉnh (chữ Hán, bảng PROVINCES), ô 1 = chữ cái (ALPHABETS),
ô 2–6 = chữ hoặc số (ADS). "O" cuối mỗi bảng là "không có ký tự", không phải lớp.
Ảnh ký tự chuẩn hoá về xám chữ sáng nền tối, CHAR_H × CHAR_W, giữ tỉ lệ (đệm hai bên).
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier

from lpr.binarize import binarize_plate, ensure_text_white
from lpr.data.ccpd import ADS, ALPHABETS, PROVINCES
from lpr.types import CharBox

CHAR_W, CHAR_H = 16, 32
GROUPS: list[list[str]] = [PROVINCES[:-1], ALPHABETS[:-1]] + [ADS[:-1]] * 5   # lớp hợp lệ theo vị trí
ALL_CLASSES: list[str] = sorted(set(PROVINCES[:-1]) | set(ADS[:-1]))


def normalize_plate(plate_bgr: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Biển đã nắn → (xám chữ sáng, nhị phân chữ = 255).

    Nhị phân bằng Otsu trên gray (chọn ở C3c). Nếu ensure_text_white phải đảo (biển vàng chữ đen)
    thì xám cũng đảo, để ký tự luôn sáng như lúc huấn luyện.
    """
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY) if plate_bgr.ndim == 3 else plate_bgr.copy()
    raw = binarize_plate(gray, cfg["binarize"]["method"], cfg["binarize"].get("adaptive", {}))
    binary = ensure_text_white(raw)
    if not np.array_equal(binary, raw):
        gray = cv2.bitwise_not(gray)
    return gray, binary


def crop_char(img: np.ndarray, box: CharBox, pad: int = 1) -> np.ndarray:
    """Cắt hộp ký tự (nới pad px), đệm 0 cho đủ tỉ lệ CHAR_W:CHAR_H rồi resize về CHAR_H × CHAR_W."""
    h, w = img.shape[:2]
    x1, y1 = max(0, box.x1 - pad), max(0, box.y1 - pad)
    x2, y2 = min(w, box.x2 + pad), min(h, box.y2 + pad)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((CHAR_H, CHAR_W), np.uint8)
    ch, cw = crop.shape[:2]
    tw = max(cw, int(np.ceil(ch * CHAR_W / CHAR_H)))
    th = max(ch, int(np.ceil(cw * CHAR_H / CHAR_W)))
    canvas = np.zeros((th, tw), np.uint8)
    oy, ox = (th - ch) // 2, (tw - cw) // 2
    canvas[oy:oy + ch, ox:ox + cw] = crop
    return cv2.resize(canvas, (CHAR_W, CHAR_H), interpolation=cv2.INTER_AREA)


def char_features(chars: np.ndarray) -> np.ndarray:
    """HOG (9 hướng, ô 4×4, khối 2×2) cho mảng ảnh ký tự N × CHAR_H × CHAR_W. Output N × D float32."""
    chars = np.asarray(chars)
    if chars.ndim == 2:
        chars = chars[None]
    return np.stack([
        hog(c, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2-Hys")
        for c in chars
    ]).astype(np.float32)


def _zscore(chars: np.ndarray) -> np.ndarray:
    v = chars.reshape(len(chars), -1).astype(np.float32)
    v -= v.mean(1, keepdims=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
    return v


class CharClassifier:
    """Bộ phân lớp ký tự: method ∈ {template, knn}.

    - template: ảnh trung bình mỗi lớp, điểm = NCC (tương quan chuẩn hoá) với ảnh vào.
    - knn: k láng giềng (khoảng cách Euclid, trọng số 1/d) trên HOG.
    predict_proba trả xác suất trên mọi lớp; `constrain=True` chỉ giữ lớp hợp lệ của vị trí rồi chuẩn hoá lại.
    """

    def __init__(self, method: str = "knn", k: int = 5, temperature: float = 0.05) -> None:
        if method not in ("template", "knn"):
            raise ValueError(f"method không hợp lệ: {method!r} (template | knn)")
        self.method, self.k, self.temperature = method, k, temperature
        self.classes_: list[str] = []

    def fit(self, chars: np.ndarray, labels: list[str]) -> "CharClassifier":
        labels = np.asarray(labels)
        self.classes_ = sorted(set(labels.tolist()))
        if self.method == "template":
            self.templates_ = _zscore(np.stack([chars[labels == c].mean(0) for c in self.classes_]))
        else:
            self.knn_ = KNeighborsClassifier(n_neighbors=self.k, weights="distance")
            self.knn_.fit(char_features(chars), labels)
            self.classes_ = list(self.knn_.classes_)
        return self

    def predict_proba(self, chars: np.ndarray, positions: list[int] | None = None,
                      constrain: bool = True) -> np.ndarray:
        """Input: N ảnh ký tự, vị trí 0–6 của từng ảnh (cần khi constrain). Output: N × len(classes_)."""
        chars = np.asarray(chars)
        if chars.ndim == 2:
            chars = chars[None]
        if self.method == "template":
            ncc = _zscore(chars) @ self.templates_.T
            e = np.exp((ncc - ncc.max(1, keepdims=True)) / self.temperature)
            proba = e / e.sum(1, keepdims=True)
        else:
            proba = self.knn_.predict_proba(char_features(chars))
        if constrain:
            if positions is None:
                raise ValueError("constrain=True cần positions")
            idx = {c: i for i, c in enumerate(self.classes_)}
            for row, pos in zip(proba, positions):
                mask = np.zeros(len(self.classes_), bool)
                mask[[idx[c] for c in GROUPS[pos] if c in idx]] = True
                row[~mask] = 0.0
                s = row.sum()
                if s > 0:
                    row /= s
                elif mask.any():                 # mọi xác suất rơi vào lớp bị cấm: chia đều lớp hợp lệ
                    row[mask] = 1.0 / mask.sum()
        return proba

    def predict(self, chars: np.ndarray, positions: list[int] | None = None,
                constrain: bool = True) -> tuple[list[str], np.ndarray]:
        """Output: (nhãn dự đoán, xác suất của nhãn đó)."""
        p = self.predict_proba(chars, positions, constrain)
        best = p.argmax(1)
        return [self.classes_[i] for i in best], p[np.arange(len(best)), best]


def read_plate(plate_bgr: np.ndarray, boxes: list[CharBox], model: CharClassifier, cfg: dict,
               constrain: bool = True) -> dict:
    """Đọc chuỗi biển từ ảnh biển đã nắn và hộp ký tự (trái → phải).

    Output: {"text": chuỗi | None, "char_probs": list xác suất từng ký tự, "confidence": min xác suất,
    "rejected": bool}. Không đủ 7 hộp → text None, confidence 0. Từ chối khi confidence <
    cfg["ocr"]["reject_threshold"] (text vẫn trả để log, nhưng rejected = True).
    """
    if len(boxes) != len(GROUPS):
        return {"text": None, "char_probs": [], "confidence": 0.0, "rejected": True}
    gray, _ = normalize_plate(plate_bgr, cfg)
    chars = np.stack([crop_char(gray, b) for b in boxes])
    labels, probs = model.predict(chars, list(range(len(boxes))), constrain=constrain)
    conf = float(probs.min())
    thr = float(cfg.get("ocr", {}).get("reject_threshold", 0.0))
    return {"text": "".join(labels), "char_probs": probs.round(4).tolist(), "confidence": conf,
            "rejected": conf < thr}


def save_model(model: CharClassifier, path: str) -> None:
    """Lưu bằng joblib, tự tạo thư mục cha."""
    import os

    import joblib
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str) -> CharClassifier:
    import joblib
    return joblib.load(path)
