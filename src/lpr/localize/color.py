# OWNER: A
"""Định vị biển theo màu nền (cuối kỳ, plan/cuoi-ki.md C1). Biển CCPD2019 nền xanh dương.

Luồng: resize → HSV → mặt nạ H trong dải xanh, S, V đủ cao (một hoặc nhiều mức ngưỡng) → close/open
→ contour → minAreaRect → lọc hình học + tỉ lệ pixel xanh trong hộp → điểm. `localize_edge_color` gộp
ứng viên màu với ứng viên cạnh (`localize_edge`) bằng NMS.

Lý do (E1 giữa kỳ): kênh H và b tách biển/nền ~0.65 so với 0.47 của ảnh xám mà localize_edge dùng.
Hạn chế: chỉ đúng cho biển nền xanh; ảnh tối (db) có S thấp nên mặt nạ màu yếu, cần ứng viên cạnh bù.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from lpr.localize.edge import PLATE_ASPECT, _nms, _rect_angle, localize_edge
from lpr.preprocess import resize_keep_width
from lpr.rectify import order_quad
from lpr.types import Candidate, DebugSteps

# Hai nhóm luồng riêng: lượt cạnh và biến thể màu chạy cùng lúc (OpenCV nhả GIL), không chờ lẫn nhau.
_EDGE_POOL = ThreadPoolExecutor(2, thread_name_prefix="edge")
_COLOR_POOL = ThreadPoolExecutor(4, thread_name_prefix="color")

DEFAULTS = {
    "h_range": [88, 130],
    # mỗi mức [s_min, v_min] sinh một mặt nạ riêng; mức lỏng giúp ảnh tối / nhạt màu
    "sv_levels": [[70, 50], [40, 30]],
    "close_kernel": [15, 5],
    "open_kernel": [3, 3],
    "aspect_range": [1.5, 7.0],
    "area_ratio_range": [0.004, 0.2],
    "min_blue_ratio": 0.35,
    "max_angle": 35,
    "top_k": 8,
    "nms_iou": 0.5,
    "pool_k": 12,
    "widths": [800, 400],                  # đa tỉ lệ: 400 bắt biển rất gần / to (fn)
    "gray_world": True,                    # thêm bản cân bằng trắng gray-world (ám màu, db)
    "edge_gamma": 2.0,                     # thêm pass cạnh trên ảnh gamma 2 khi ảnh chói
    "edge_gamma_min_mean": 120,            # ... tức độ xám trung bình ≥ ngưỡng này
    # mặt nạ chuyển tiếp xanh–trắng: nền xanh kề ký tự trắng. Tách biển khỏi thân xe / nền cùng màu xanh
    # (lỗi chính của mặt nạ màu thuần: vùng xanh của biển dính vào vùng xanh lớn hơn nhiều lần).
    "white": {"s_max": 70, "v_min": 130},
    "transition_kernel": [9, 1],          # rộng × cao: lân cận ngang để xét "xanh cạnh trắng"
    "transition_close": [21, 7],
}


def _params(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("localize_color") or {})}


def blue_mask(hsv: np.ndarray, h_range: list[int], s_min: int, v_min: int) -> np.ndarray:
    """Mặt nạ 0/255 các pixel có H trong h_range (thang OpenCV 0–179), S ≥ s_min, V ≥ v_min."""
    lo = np.array([h_range[0], s_min, v_min], np.uint8)
    hi = np.array([h_range[1], 255, 255], np.uint8)
    return cv2.inRange(hsv, lo, hi)


def transition_mask(hsv: np.ndarray, blue: np.ndarray, p: dict) -> np.ndarray:
    """Mặt nạ 0/255 pixel nằm trong lân cận ngang của cả pixel xanh lẫn pixel trắng (ký tự trên nền xanh)."""
    white = cv2.inRange(hsv, np.array([0, 0, p["white"]["v_min"]], np.uint8),
                        np.array([179, p["white"]["s_max"], 255], np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, tuple(p["transition_kernel"]))
    return cv2.bitwise_and(cv2.dilate(blue, k), cv2.dilate(white, k))


def _candidates_from_mask(mask_raw: np.ndarray, p: dict, blue_raw: np.ndarray | None = None,
                          close_kernel: list[int] | None = None) -> list[Candidate]:
    """Ứng viên (tọa độ ảnh đã resize) từ một mặt nạ thô. blue_raw dùng để tính tỉ lệ xanh (mặc định = mask_raw)."""
    if blue_raw is None:
        blue_raw = mask_raw
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, tuple(close_kernel or p["close_kernel"]))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, tuple(p["open_kernel"]))
    mask = cv2.morphologyEx(mask_raw, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    a_lo, a_hi = p["aspect_range"]
    r_lo, r_hi = p["area_ratio_range"]
    out: list[Candidate] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 50:
            continue
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        long_s, short_s = max(rw, rh), min(rw, rh)
        if short_s < 4:
            continue
        aspect = long_s / short_s
        area_ratio = rw * rh / (h * w)
        if not (a_lo <= aspect <= a_hi and r_lo <= area_ratio <= r_hi):
            continue
        box = cv2.boxPoints(rect).astype(np.float32)
        angle = _rect_angle(box)
        if abs(angle) > p["max_angle"]:
            continue
        x0, y0 = np.maximum(np.floor(box.min(axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(box.max(axis=0)).astype(int) + 1, [w, h])
        inside = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(inside, [np.round(box - [x0, y0]).astype(np.int32)], 1)
        n_in = int(inside.sum())
        if n_in == 0:
            continue
        blue = float(((blue_raw[y0:y1, x0:x1] > 0) & (inside > 0)).sum()) / n_in
        if blue < p["min_blue_ratio"]:
            continue
        closeness = math.exp(-math.log(aspect / PLATE_ASPECT) ** 2 / (2 * 0.3 ** 2))
        # biển thật: nền xanh nhưng có ký tự trắng, nên blue_ratio quanh 0.5–0.8 chứ không phải 1
        score = 0.5 * min(blue / 0.7, 1.0) + 0.5 * closeness
        out.append(Candidate(
            bbox=(int(x0), int(y0), int(x1), int(y1)), quad=order_quad(box), score=float(score),
            method="color",
            features={"aspect": float(aspect), "area_ratio": float(area_ratio), "blue_ratio": blue,
                      "angle": float(angle)},
        ))
    return out


def _to_original(cands: list[Candidate], scale: float, shape: tuple[int, int]) -> None:
    ih, iw = shape
    for c in cands:
        c.quad = (c.quad / scale).astype(np.float32)
        x1, y1, x2, y2 = (v / scale for v in c.bbox)
        bx1 = min(max(0, int(math.floor(x1))), iw - 1)
        by1 = min(max(0, int(math.floor(y1))), ih - 1)
        bx2 = max(min(iw, int(math.ceil(x2))), bx1 + 1)
        by2 = max(min(ih, int(math.ceil(y2))), by1 + 1)
        c.bbox = (bx1, by1, bx2, by2)


def gray_world(img: np.ndarray) -> np.ndarray:
    """Cân bằng trắng gray-world: nhân mỗi kênh BGR để trung bình 3 kênh bằng nhau.

    Sửa ám màu (đèn đường vàng ban đêm, nắng chói làm biển xanh ngả lục lam) trước khi tách màu.
    """
    # Giữ đúng cách cộng dồn float32 lúc huấn luyện ranker: ở ảnh sáng tổng này mất chính xác, lệch so với
    # cv2.mean đủ để đổi mặt nạ và ứng viên. Đổi sang trung bình chính xác thì phải huấn luyện lại ranker.
    means = img.astype(np.float32).reshape(-1, 3).mean(axis=0)
    gain = means.mean() / np.maximum(means, 1e-3)
    # mỗi kênh chỉ có 256 giá trị vào nên tra bảng thay vì nhân cả ảnh float
    lut = np.clip(np.arange(256, dtype=np.float32)[:, None] * gain, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut.reshape(1, 256, 3))


def _color_variant(img: np.ndarray, width: int, p: dict) -> tuple[list[Candidate], list[np.ndarray], np.ndarray]:
    """Ứng viên màu ở một độ rộng resize (tọa độ ảnh gốc) + mặt nạ debug + ảnh đã resize."""
    small, scale = resize_keep_width(img, width)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # kernel và cận diện tích đặt theo ảnh rộng 800; ảnh nhỏ hơn thì kernel co theo
    k = width / 800
    pk = {**p, "close_kernel": [max(3, round(v * k)) for v in p["close_kernel"]]}
    tk = [max(3, round(v * k)) for v in p["transition_close"]]
    pool: list[Candidate] = []
    masks = []
    for s_min, v_min in p["sv_levels"]:
        m = blue_mask(hsv, p["h_range"], s_min, v_min)
        t = transition_mask(hsv, m, p)
        masks += [m, t]
        pool += _candidates_from_mask(m, pk)
        pool += _candidates_from_mask(t, pk, blue_raw=m, close_kernel=tk)
    _to_original(pool, scale, img.shape[:2])
    return pool, masks, small


def localize_color(img: np.ndarray, cfg: dict,
                   return_debug: bool = False) -> list[Candidate] | tuple[list[Candidate], DebugSteps]:
    """Ứng viên biển theo màu xanh trên ảnh BGR gốc. Output: list Candidate (tọa độ ảnh gốc), method="color".

    Biến thể (gộp bằng NMS): mỗi độ rộng trong `widths` (mặc định [resize_width]); thêm bản cân bằng trắng
    gray-world nếu `gray_world`.
    """
    p = _params(cfg)
    widths = p.get("widths") or [cfg.get("preprocess", {}).get("resize_width", 800)]
    sources = [img] + ([gray_world(img)] if p.get("gray_world") else [])
    pool: list[Candidate] = []
    masks: list[np.ndarray] = []
    small = None
    jobs = [_COLOR_POOL.submit(_color_variant, src, int(w), p) for src in sources for w in widths]
    for job in jobs:                       # gom theo thứ tự cố định để NMS cho kết quả lặp lại được
        c, m, sm = job.result()
        pool += c
        if small is None:
            small, masks = sm, m
    cands = _nms(pool, p["nms_iou"])[: p["top_k"]]
    if not return_debug:
        return cands
    steps = DebugSteps()
    steps.images["resized"] = small
    for i, m in enumerate(masks):
        steps.images[f"{'blue' if i % 2 == 0 else 'transition'}_mask_{i // 2}"] = m
    return cands, steps


def localize_edge_color(img: np.ndarray, cfg: dict) -> list[Candidate]:
    """Gộp ứng viên cạnh và màu bằng NMS theo điểm heuristic. Output tọa độ ảnh gốc, giữ `method` gốc.

    Trả tối đa `localize_color.pool_k` ứng viên (mặc định 10, nhiều hơn top_k của localize) để bước chấm
    điểm sau (SVM) xếp hạng lại; số báo cáo R@k lấy sau khi xếp hạng. Trên tune: giữ hết ứng viên thì
    R ≈ 0.92, cắt top 5 theo điểm heuristic chỉ còn 0.89, nên xếp hạng là đòn bẩy chính.
    """
    p = _params(cfg)
    edge = _EDGE_POOL.submit(localize_edge, img, cfg)
    edge_gamma = None
    g = p.get("edge_gamma")
    if g and float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()) >= p.get("edge_gamma_min_mean", 140):
        # ảnh chói / cháy sáng: nén vùng sáng bằng gamma > 1 để ký tự và viền biển có lại tương phản
        lut = (np.linspace(0, 1, 256) ** float(g) * 255).astype(np.uint8)
        edge_gamma = _EDGE_POOL.submit(localize_edge, cv2.LUT(img, lut), cfg)
    color = localize_color(img, cfg)
    pool = edge.result() + color + (edge_gamma.result() if edge_gamma else [])
    return _nms(pool, p["nms_iou"])[: p["pool_k"]]
