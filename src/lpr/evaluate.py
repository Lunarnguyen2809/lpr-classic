# OWNER: B
"""Metric định vị và tách ký tự (SPEC mục 8.11 và 9)."""
from __future__ import annotations

import cv2
import numpy as np

from lpr.rectify import order_quad
from lpr.types import BBox, CharBox, Quad

PLATE_WIDTH_MM = 440  # chiều rộng biển xanh Trung Quốc (mm), khớp char_template_mm
CHAR_CENTER_MAX_WIDTH_RATIO = 0.6  # mặc định khi cfg thiếu evaluate.char_center_max_width_ratio


def iou(a: BBox, b: BBox) -> float:
    """IoU của hai bbox (x1, y1, x2, y2), x2/y2 không bao gồm. Output trong [0, 1]."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_detections(preds: list[BBox], gts: list[BBox], thr: float) -> tuple[int, int, int]:
    """Ghép tham lam dự đoán với nhãn theo IoU ≥ thr. Output: (TP, FP, FN)."""
    pairs = sorted(
        ((iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)),
        key=lambda t: -t[0],
    )
    used_p: set[int] = set()
    used_g: set[int] = set()
    for v, i, j in pairs:
        if v < thr or v <= 0:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
    tp = len(used_p)
    return tp, len(preds) - tp, len(gts) - tp


def prf(tp: int, fp: int, fn: int) -> dict:
    """Output: {"precision", "recall", "f1"}, trả 0 khi mẫu số bằng 0."""
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def iou_1d(a: tuple[float, float], b: tuple[float, float]) -> float:
    """IoU của hai khoảng trên một trục. Output trong [0, 1]."""
    inter = min(a[1], b[1]) - max(a[0], b[0])
    if inter <= 0:
        return 0.0
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def template_intervals(cfg: dict) -> list[tuple[float, float]]:
    """Đổi cfg["segment"]["char_template_mm"] (biển 440×140 mm) sang pixel theo cfg["rectify"]["plate_size"].

    Output: 7 khoảng (x0, x1) pixel.
    """
    scale = cfg["rectify"]["plate_size"][0] / PLATE_WIDTH_MM
    return [(lo * scale, hi * scale) for lo, hi in cfg["segment"]["char_template_mm"]]


def _hit(box: CharBox, iv: tuple[float, float], thr: float, max_width_ratio: float) -> bool:
    """Hộp trúng khoảng khuôn nếu IoU trục x ≥ thr, hoặc là hộp hẹp (0 < rộng ≤ max_width_ratio × rộng
    khuôn) có tâm nằm trong [x1, x2) của khuôn (số "1" rộng ~9 px không đạt IoU 0.5 dù nằm giữa)."""
    if iou_1d((box.x1, box.x2), iv) >= thr:
        return True
    cx = (box.x1 + box.x2) / 2
    w = box.x2 - box.x1
    return iv[0] <= cx < iv[1] and 0 < w <= max_width_ratio * (iv[1] - iv[0])


def position_hits(boxes: list[CharBox], cfg: dict) -> list[bool]:
    """Với mỗi vị trí i trong 7 vị trí khuôn, True nếu có hộp trúng khoảng i (SPEC 9.3).

    Hộp trúng khi IoU trục x ≥ `evaluate.char_iou_threshold`, hoặc là hộp hẹp (rộng > 0 và
    ≤ `evaluate.char_center_max_width_ratio` × rộng khuôn) có tâm nằm trong khoảng khuôn.
    Output: list 7 bool.
    """
    ev = cfg.get("evaluate", {})
    thr = ev.get("char_iou_threshold", 0.5)
    ratio = ev.get("char_center_max_width_ratio", CHAR_CENTER_MAX_WIDTH_RATIO)
    return [
        any(_hit(b, iv, thr, ratio) for b in boxes)
        for iv in template_intervals(cfg)
    ]


def count_match(boxes: list[CharBox], text: str) -> bool:
    """True nếu số hộp ký tự bằng độ dài chuỗi biển."""
    return len(boxes) == len(text)


def char_box_prf(pred: list[CharBox], gt: list[CharBox], thr: float) -> dict:
    """Precision/Recall/F1 theo hộp ký tự, khớp theo IoU ≥ thr (SPEC 9.4)."""
    to_bbox = lambda c: (c.x1, c.y1, c.x2, c.y2)  # noqa: E731
    tp, fp, fn = match_detections([to_bbox(c) for c in pred], [to_bbox(c) for c in gt], thr)
    return prf(tp, fp, fn)


# --- Cuối kỳ: IoU đa giác, OCR, khoảng tin cậy (plan/cuoi-ki.md mục 2) ---

def poly_iou(a: Quad, b: Quad) -> float:
    """IoU của hai tứ giác lồi (4×2, TL,TR,BR,BL). Công bằng hơn IoU bbox với biển nghiêng. Output [0, 1]."""
    pa = np.asarray(a, dtype=np.float32).reshape(-1, 2)
    pb = np.asarray(b, dtype=np.float32).reshape(-1, 2)
    area_a = abs(cv2.contourArea(pa))
    area_b = abs(cv2.contourArea(pb))
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(pa, pb)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def char_accuracy(pred: str | None, gt: str) -> float:
    """Tỉ lệ vị trí đúng: so từng vị trí của chuỗi dự đoán với chuỗi thật.

    Vị trí thiếu (pred ngắn hơn) hoặc pred None tính là sai; ký tự thừa không cộng điểm.
    """
    if not gt:
        raise ValueError("gt rỗng")
    pred = pred or ""
    return sum(1 for p, g in zip(pred, gt) if p == g) / len(gt)


def plate_correct(pred: str | None, gt: str) -> bool:
    """True khi đọc đúng trọn biển (cùng độ dài, đúng mọi ký tự)."""
    return pred is not None and pred == gt


def bootstrap_ci(values, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """Khoảng tin cậy bootstrap percentile cho trung bình (dùng cho tỉ lệ: mảng 0/1).

    Output: (trung bình, cận dưới, cận trên). Mảng rỗng → (nan, nan, nan).
    """
    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def boxes_to_image(boxes: list[CharBox], quad: Quad, size: tuple[int, int]) -> list[Quad]:
    """Đưa hộp ký tự trên biển đã nắn về tứ giác trên ảnh gốc (nghịch đảo của warp_plate cùng quad, size).

    Hai crop khác nhau có hai hệ tọa độ khác nhau, nên muốn so hộp trên crop dự đoán với hộp gán tay
    (gán trên crop thật) thì phải đưa cả hai về ảnh gốc trước khi tính IoU.
    """
    if not boxes:
        return []
    w, h = int(size[0]), int(size[1])
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    m = cv2.getPerspectiveTransform(dst, order_quad(quad))
    pts = np.array([[[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]] for b in boxes], np.float32)
    return list(cv2.perspectiveTransform(pts.reshape(-1, 1, 2), m).reshape(-1, 4, 2))


def match_quads(preds: list[Quad], gts: list[Quad], thr: float) -> tuple[int, int, int]:
    """Như match_detections (ghép một-một, tham lam) nhưng theo IoU đa giác. Output: (TP, FP, FN)."""
    pairs = sorted(((poly_iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)),
                   key=lambda t: -t[0])
    used_p: set[int] = set()
    used_g: set[int] = set()
    for v, i, j in pairs:
        if v < thr or v <= 0:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
    tp = len(used_p)
    return tp, len(preds) - tp, len(gts) - tp
