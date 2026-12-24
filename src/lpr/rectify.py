# OWNER: A
"""Nắn biển số về hình chữ nhật chuẩn 220×70 (SPEC mục 8.8)."""
from __future__ import annotations

import cv2
import numpy as np

from lpr.types import BBox, Candidate, CropMethod, Quad


def order_quad(pts: np.ndarray) -> Quad:
    """Sắp 4 điểm bất kỳ về thứ tự TL, TR, BR, BL.

    Input: mảng (4, 2). Output: Quad float32 (4, 2).
    """
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    # xếp theo góc quanh tâm (chiều kim đồng hồ trong hệ y xuống), rồi chọn đỉnh đầu sao cho
    # cạnh đầu hướng +x gần ngang nhất (đúng cho mọi tỉ lệ khung, góc xoay < 45°)
    c = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    e = np.roll(p, -1, axis=0) - p
    start = int(np.argmin(np.abs(np.arctan2(e[:, 1], e[:, 0]))))
    return np.roll(p, -start, axis=0).astype(np.float32)


_S_MIN = 70          # độ bão hòa tối thiểu của "xanh biển"


def _plate_mask(crop: np.ndarray) -> np.ndarray:
    """Mặt nạ biển trong vùng cắt: HSV xanh dương (biển CCPD) rồi đóng lỗ ký tự trắng."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (95, _S_MIN, 40), (135, 255, 255))
    k = max(3, int(round(min(crop.shape[:2]) * 0.12)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _approx_quad(img: np.ndarray, cand: Candidate) -> Quad | None:
    """Tinh chỉnh 4 góc bằng approxPolyDP trên mặt nạ biển; None nếu thất bại/không hợp lý."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = cand.bbox
    pad = 0.15
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
    if cx2 - cx1 < 8 or cy2 - cy1 < 8:
        return None
    mask = _plate_mask(img[cy1:cy2, cx1:cx2])
    # chỉ giữ phần mặt nạ nằm trong quad ứng viên (chống rò nền xanh)
    cq = cand.quad.astype(np.float32) - np.array([cx1, cy1], np.float32)
    roi = np.zeros_like(mask)
    cv2.fillConvexPoly(roi, np.round(cq).astype(np.int32), 255)
    mask = cv2.bitwise_and(mask, roi)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    # chọn contour lớn nhất chứa tâm bbox, nếu không có thì lớn nhất
    ctr = np.array([(x1 + x2) / 2 - cx1, (y1 + y2) / 2 - cy1], np.float32)
    inside = [c for c in cnts if cv2.pointPolygonTest(c, (float(ctr[0]), float(ctr[1])), False) >= 0]
    cnt = max(inside or cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    per = cv2.arcLength(hull, True)
    quad = None
    # tăng dần epsilon (1%..15% chu vi) tới khi còn đúng 4 đỉnh
    for eps in np.arange(0.01, 0.151, 0.005):
        ap = cv2.approxPolyDP(hull, eps * per, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(np.float32)
            break
        if len(ap) < 4:
            break
    if quad is None:
        return None
    quad += np.array([cx1, cy1], np.float32)
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
        return None
    ref = max(1, (x2 - x1) * (y2 - y1))
    ratio = cv2.contourArea(quad.reshape(-1, 1, 2)) / ref
    # cận trên 3.0 chỉ để phòng thủ: không thể xảy ra khi mặt nạ bị cắt theo quad ứng viên
    if ratio < 0.3 or ratio > 3.0:
        return None
    return order_quad(quad)


def _gray_world_gain(img: np.ndarray) -> np.ndarray:
    """Hệ số gray-world tính trên TOÀN ảnh (tính trên vùng cắt quanh biển thì nền xanh của biển bị kéo về xám)."""
    means = img.reshape(-1, 3).astype(np.float32).mean(axis=0)
    return means.mean() / np.maximum(means, 1e-3)


def _intersect(l1: np.ndarray, l2: np.ndarray) -> np.ndarray | None:
    """Giao điểm hai đường (vx, vy, x0, y0); None nếu gần song song."""
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    den = vx1 * vy2 - vy1 * vx2
    if abs(den) < 1e-6:
        return None
    t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / den
    return np.array([x1 + t * vx1, y1 + t * vy1], np.float32)


LINES_PAD = 0.2        # nới bbox ứng viên khi tìm mặt nạ biển
LINES_H = (88, 130)    # dải H xanh (cùng localize_color)
LINES_SV = (40, 30)    # S, V tối thiểu (mức lỏng của localize_color)
LINES_MASK = "otsu_b"  # otsu_b | hsv
LINES_CENTRAL = (0.15, 0.85)  # phần giữa mỗi cạnh dùng để fit
# Lệch có hệ thống của quad lines so với góc CCPD (góc thật tính cả viền trắng), trong hệ chuẩn hóa
# của quad (TL=(0,0) … BL=(0,1)). Đo bằng experiments/calibrate_quad.py trên train-ck (972/1200 ảnh).
LINES_OFFSET = np.array([[0.007, -0.082], [0.028, -0.075], [0.037, 0.073], [-0.008, 0.102]], np.float32)
LINES_MAX_SHIFT = 0.2  # góc fit lệch khỏi góc minAreaRect quá tỉ lệ này × cạnh dài → bỏ


def _lines_quad(img: np.ndarray, cand: Candidate) -> Quad | None:
    """4 góc = giao của 4 đường thẳng fit (Huber) lên 4 cạnh biên mặt nạ xanh.

    Mặt nạ xanh (sau gray-world) trong bbox nới 20%, đóng lỗ ký tự, lấy thành phần chứa tâm. Điểm biên
    contour được gán cho cạnh gần nhất của minAreaRect, mỗi cạnh fitLine riêng, nên chịu được phối cảnh
    (hai cạnh đối không song song) mà approxPolyDP hay làm tròn/cắt góc. None nếu thất bại/không hợp lý.
    """
    img = _to_bgr(img)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = cand.bbox
    px, py = int((x2 - x1) * LINES_PAD), int((y2 - y1) * LINES_PAD)
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
    if cx2 - cx1 < 12 or cy2 - cy1 < 8:
        return None
    gain = _gray_world_gain(img[::4, ::4])
    crop = np.clip(img[cy1:cy2, cx1:cx2].astype(np.float32) * gain, 0, 255).astype(np.uint8)
    if LINES_MASK == "otsu_b":
        # "độ xanh" = 255 − b (Lab); Otsu trong vùng cắt tự tách nền xanh của biển khỏi xung quanh,
        # rồi giao với dải H xanh lỏng để không lấy nhầm vùng tối không màu
        blue = 255 - cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[:, :, 2]
        _, m = cv2.threshold(blue, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        m = cv2.bitwise_and(m, cv2.inRange(hsv, (LINES_H[0] - 8, 20, 20), (LINES_H[1] + 5, 255, 255)))
    else:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (LINES_H[0], LINES_SV[0], LINES_SV[1]), (LINES_H[1], 255, 255))
    bh = max(3, y2 - y1)
    k = max(3, int(round(bh * 0.25)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    cx, cy = (x1 + x2) // 2 - cx1, (y1 + y2) // 2 - cy1
    lid = lab[min(max(cy, 0), lab.shape[0] - 1), min(max(cx, 0), lab.shape[1] - 1)]
    if lid == 0:
        lid = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (lab == lid).astype(np.uint8) * 255
    if stats[lid, cv2.CC_STAT_AREA] < 0.2 * (x2 - x1) * (y2 - y1):
        return None
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    box = order_quad(cv2.boxPoints(cv2.minAreaRect(hull)))
    pts = cnt.reshape(-1, 2).astype(np.float32)
    # khoảng cách mỗi điểm tới 4 cạnh của minAreaRect, gán cạnh gần nhất
    d = []
    for i in range(4):
        a, b = box[i], box[(i + 1) % 4]
        ab = b - a
        nrm = np.array([-ab[1], ab[0]], np.float32) / max(float(np.linalg.norm(ab)), 1e-6)
        d.append(np.abs((pts - a) @ nrm))
    side = np.argmin(np.stack(d, axis=1), axis=1)
    lines = []
    for i in range(4):
        a, b = box[i], box[(i + 1) % 4]
        ab = b - a
        L = max(float(np.linalg.norm(ab)), 1e-6)
        t = (pts - a) @ (ab / L) / L               # vị trí dọc cạnh, 0..1
        # chỉ lấy đoạn giữa cạnh: góc biển bo tròn / bị ốc vít, viền che làm lệch đường fit
        sp = pts[(side == i) & (t > LINES_CENTRAL[0]) & (t < LINES_CENTRAL[1])]
        if len(sp) < 5:
            return None
        lines.append(cv2.fitLine(sp, cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(4))
    corners = []
    for i in range(4):  # góc i = giao cạnh (i-1) và cạnh i
        c = _intersect(lines[(i - 1) % 4], lines[i])
        if c is None:
            return None
        corners.append(c)
    quad = np.stack(corners)
    long_side = max(float(np.linalg.norm(box[1] - box[0])), float(np.linalg.norm(box[2] - box[1])))
    if np.linalg.norm(order_quad(quad) - box, axis=1).max() > LINES_MAX_SHIFT * long_side:
        return None
    quad = quad + np.array([cx1, cy1], np.float32)
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
        return None
    area = cv2.contourArea(quad.reshape(-1, 1, 2))
    if not 0.5 <= area / max(cv2.contourArea(hull), 1) <= 1.6:
        return None
    return order_quad(quad)


def apply_offset(quad: Quad, offset: np.ndarray) -> Quad:
    """Dời 4 góc theo độ lệch (4×2) tính trong hệ chuẩn hóa của chính quad (homography quad → hình vuông đơn vị)."""
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    h = cv2.getPerspectiveTransform(unit, order_quad(quad))
    moved = cv2.perspectiveTransform((unit + offset).reshape(-1, 1, 2).astype(np.float32), h)
    return order_quad(moved.reshape(4, 2))


def approx_falls_back(img: np.ndarray, cand: Candidate) -> bool:
    """True nếu cách nắn approxpoly không tìm được tứ giác trên mặt nạ xanh và phải lùi về minAreaRect.

    False chỉ nghĩa là có tứ giác hợp lệ, không bảo đảm tứ giác đó ôm đúng biển.
    """
    return _approx_quad(img, cand) is None


def quad_from_candidate(img: np.ndarray, cand: Candidate, method: str) -> Quad:
    """Ước lượng tứ giác biển từ ứng viên.

    Input: ảnh BGR gốc, ứng viên, method ∈ {minarearect, approxpoly, lines}.
    Output: Quad TL, TR, BR, BL theo tọa độ ảnh gốc.
    """
    if method == "minarearect":
        return order_quad(cand.quad).astype(np.float32)
    if method == "approxpoly":
        # mặt nạ xanh dương trong bbox nới 15% -> contour lớn nhất -> convex hull -> approxPolyDP
        # (epsilon tăng dần tới 4 đỉnh). Thất bại/không hợp lý (diện tích <30% hay >300% bbox,
        # không lồi) thì lùi về quad minAreaRect của ứng viên.
        q = _approx_quad(img, cand)
        return q if q is not None else order_quad(cand.quad).astype(np.float32)
    if method == "lines":
        # cuối kỳ C2a: fit 4 cạnh mặt nạ xanh + bù lệch viền (LINES_OFFSET); thất bại thì lùi về
        # approxpoly, rồi minAreaRect
        q = _lines_quad(img, cand)
        if q is not None:
            return apply_offset(q, LINES_OFFSET)
        q = _approx_quad(img, cand)
        return q if q is not None else order_quad(cand.quad).astype(np.float32)
    raise ValueError(f"method không hợp lệ: {method!r} (minarearect | approxpoly | lines)")


def _to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def crop_bbox(img: np.ndarray, bbox: BBox, size: tuple[int, int]) -> np.ndarray:
    """Cắt bbox (cắt về trong biên ảnh) và resize về size = (rộng, cao)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, x2 = max(0, min(w, int(x1))), max(0, min(w, int(x2)))
    y1, y2 = max(0, min(h, int(y1))), max(0, min(h, int(y2)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox {bbox} rỗng sau khi cắt về ảnh {w}x{h}")
    crop = img[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if crop.shape[1] > size[0] else cv2.INTER_LINEAR
    return cv2.resize(crop, (int(size[0]), int(size[1])), interpolation=interp)


def warp_plate(img: np.ndarray, quad: Quad, size: tuple[int, int]) -> np.ndarray:
    """Biến đổi phối cảnh (homography) tứ giác `quad` về ảnh chữ nhật size = (rộng, cao)."""
    w, h = int(size[0]), int(size[1])
    src = order_quad(quad)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def rectify(img: np.ndarray, bbox: BBox, quad: Quad | None, method: CropMethod,
            cfg: dict) -> np.ndarray:
    """Nắn biển theo method (bbox: crop_bbox, quad: warp_plate), kích thước cfg["rectify"]["plate_size"].

    Output: ảnh BGR 220×70.
    """
    pw, ph = cfg["rectify"]["plate_size"]
    size = (int(pw), int(ph))
    img = _to_bgr(img)
    if method == "quad":
        # quad None (vd. ảnh VN không có góc) -> lùi về cắt bbox
        if quad is None:
            return crop_bbox(img, bbox, size)
        return warp_plate(img, quad, size)
    if method == "bbox":
        return crop_bbox(img, bbox, size)
    raise ValueError(f"method không hợp lệ: {method!r} (bbox | quad)")


def corner_error(pred: Quad, gt: Quad) -> float:
    """Trung bình khoảng cách Euclid giữa 4 góc tương ứng của hai quad (pixel)."""
    p, g = order_quad(pred), order_quad(gt)
    return float(np.linalg.norm(p - g, axis=1).mean())


def plate_diag(quad: Quad) -> float:
    """Đường chéo biển (pixel): trung bình TL–BR và TR–BL. Dùng để chuẩn hóa corner_error theo cỡ biển."""
    q = order_quad(quad)
    return float((np.linalg.norm(q[2] - q[0]) + np.linalg.norm(q[3] - q[1])) / 2)
