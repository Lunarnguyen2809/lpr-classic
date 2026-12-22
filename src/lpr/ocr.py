# OWNER: B
"""Nhận dạng ký tự cổ điển (cuối kỳ C4, issue #49): template NCC, kNN trên HOG, SVM RBF trên HOG (C4b);
ràng buộc nhóm vị trí.

Biển CCPD có 7 ô cố định: ô 0 = tỉnh (chữ Hán, bảng PROVINCES), ô 1 = chữ cái (ALPHABETS),
ô 2–6 = chữ hoặc số (ADS). "O" cuối mỗi bảng là "không có ký tự", không phải lớp.
Ảnh ký tự chuẩn hoá về xám chữ sáng nền tối, CHAR_H × CHAR_W, giữ tỉ lệ (đệm hai bên).
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from lpr.binarize import binarize_plate, ensure_text_white
from lpr.data.ccpd import ADS, ALPHABETS, PROVINCES
from lpr.fastmath import matmul
from lpr.types import CharBox

CHAR_W, CHAR_H = 16, 32
GROUPS: list[list[str]] = [PROVINCES[:-1], ALPHABETS[:-1]] + [ADS[:-1]] * 5   # lớp hợp lệ theo vị trí
KNN_BATCH = 1000     # số ký tự mỗi lô
KNN_SHORTLIST = 32   # số mẫu gần nhất (float32) được tính lại khoảng cách đúng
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
    """Bộ phân lớp ký tự: method ∈ {template, knn, svm}.

    - template: ảnh trung bình mỗi lớp, điểm = NCC (tương quan chuẩn hoá) với ảnh vào.
    - knn: k láng giềng (khoảng cách Euclid, trọng số 1/d) trên HOG.
    - svm (C4b): SVC nhân RBF trên HOG (C = `C`, gamma "scale"); xác suất = softmax(điểm ovr / temperature),
      temperature hiệu chỉnh bằng `calibrate` trên tập val (cực tiểu NLL), thay cho Platt 5-fold của
      sklearn (chậm gấp 5 lần khi fit).
    predict_proba trả xác suất trên mọi lớp; `constrain=True` chỉ giữ lớp hợp lệ của vị trí rồi chuẩn hoá lại.
    """

    def __init__(self, method: str = "knn", k: int = 5, temperature: float = 0.05, C: float = 5.0) -> None:
        if method not in ("template", "knn", "svm"):
            raise ValueError(f"method không hợp lệ: {method!r} (template | knn | svm)")
        self.method, self.k, self.temperature, self.C = method, k, temperature, C
        self.classes_: list[str] = []

    def fit(self, chars: np.ndarray, labels: list[str]) -> "CharClassifier":
        labels = np.asarray(labels)
        self.classes_ = sorted(set(labels.tolist()))
        if self.method == "template":
            self.templates_ = _zscore(np.stack([chars[labels == c].mean(0) for c in self.classes_]))
        elif self.method == "svm":
            self.svm_ = SVC(C=self.C, kernel="rbf", gamma="scale", decision_function_shape="ovr")
            self.svm_.fit(char_features(chars), labels)
            self.classes_ = list(self.svm_.classes_)
            self.temperature = 1.0
        else:
            self.knn_ = KNeighborsClassifier(n_neighbors=self.k, weights="distance")
            self.knn_.fit(char_features(chars), labels)
            self.classes_ = list(self.knn_.classes_)
            self._knn_sq = None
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
        elif self.method == "svm":
            s = self._svm_scores(chars)
            e = np.exp((s - s.max(1, keepdims=True)) / self.temperature)
            proba = e / e.sum(1, keepdims=True)
        else:
            proba = self._knn_proba(char_features(chars))
        if constrain:
            if positions is None:
                raise ValueError("constrain=True cần positions")
            proba = self.apply_constraint(proba, positions)
        return proba

    def apply_constraint(self, proba: np.ndarray, positions: list[int]) -> np.ndarray:
        """Bản sao `proba` chỉ giữ lớp hợp lệ của từng vị trí (0–6), chuẩn hoá lại mỗi hàng."""
        proba = proba.copy()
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

    def _knn_proba(self, X: np.ndarray) -> np.ndarray:
        """Như `self.knn_.predict_proba(X)` (Euclid, trọng số 1/d) nhưng tìm láng giềng bằng một tích ma trận.

        ‖x − t‖² = ‖x‖² + ‖t‖² − 2x·t ở float32 để lọc KNN_SHORTLIST mẫu gần nhất, rồi tính lại khoảng cách
        đúng ở float64 trên danh sách ngắn, nên láng giềng và xác suất khớp bản sklearn (trừ sai số làm tròn).
        """
        T = self.knn_._fit_X
        t_sq = getattr(self, "_knn_sq", None)      # ‖t‖² tính một lần cho mỗi model
        if t_sq is None:
            t_sq = self._knn_sq = np.einsum("ij,ij->i", T, T)
        k = self.knn_.n_neighbors
        if k > len(T):
            return self.knn_.predict_proba(X)      # sklearn báo lỗi thiếu mẫu
        if len(X) > KNN_BATCH:                     # ma trận khoảng cách là len(X) × 36 nghìn: chia lô để đỡ RAM
            return np.concatenate([self._knn_proba(X[i:i + KNN_BATCH]) for i in range(0, len(X), KNN_BATCH)])
        m = min(max(KNN_SHORTLIST, 4 * k), len(T))
        approx = t_sq[None] - 2.0 * matmul(X.astype(T.dtype, copy=False), T.T)
        proba = np.zeros((len(X), len(self.classes_)))
        for i, row in enumerate(approx):
            cand = np.argpartition(row, m - 1)[:m]
            d = np.linalg.norm(T[cand].astype(np.float64) - X[i], axis=1)
            near = np.lexsort((cand, d))[:k]
            d, y = d[near], self.knn_._y[cand[near]]
            # trùng mẫu huấn luyện (d = 0): chỉ các mẫu trùng được bỏ phiếu, như sklearn
            w = (d == 0).astype(float) if (d == 0).any() else 1.0 / d
            np.add.at(proba[i], y, w / w.sum())
        return proba

    def _svm_scores(self, chars: np.ndarray) -> np.ndarray:
        s = self.svm_.decision_function(char_features(chars))
        return s[None] if s.ndim == 1 else s

    def calibrate(self, chars: np.ndarray, labels: list[str], positions: list[int],
                  grid: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0,
                                           12.0, 20.0)) -> float:
        """Chọn temperature (chỉ svm) cực tiểu NLL có ràng buộc vị trí trên tập hiệu chỉnh. Trả temperature.

        Điểm SVM tính một lần; mỗi temperature chỉ tính lại softmax trên các lớp hợp lệ của vị trí.
        """
        if self.method != "svm":
            return self.temperature
        idx = {c: i for i, c in enumerate(self.classes_)}
        y = np.array([idx.get(c, -1) for c in labels])
        keep = y >= 0
        s = self._svm_scores(np.asarray(chars)[keep])
        allowed = np.zeros_like(s, dtype=bool)
        for r, pos in enumerate(np.asarray(positions)[keep]):
            allowed[r, [idx[c] for c in GROUPS[pos] if c in idx]] = True
        s = np.where(allowed, s, -np.inf)
        yk = y[keep]
        best = (np.inf, self.temperature)
        for t in grid:
            z = s / t
            z = z - z.max(1, keepdims=True)
            logp = z - np.log(np.exp(z).sum(1, keepdims=True))
            nll = float(-np.clip(logp[np.arange(len(yk)), yk], np.log(1e-9), 0).mean())
            best = min(best, (nll, t))
        self.temperature = best[1]
        return self.temperature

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
