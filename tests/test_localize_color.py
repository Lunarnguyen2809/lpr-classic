import cv2
import numpy as np

from lpr.config import load_config
from lpr.evaluate import iou
from lpr.localize.color import blue_mask, localize_color, localize_edge_color, transition_mask, _params

CFG = load_config()
BLUE = (180, 80, 20)  # BGR, H ≈ 108 trên thang OpenCV


def _plate_image(body_blue: bool = False) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    img = np.full((600, 800, 3), 120, np.uint8)
    if body_blue:  # thân xe cùng màu xanh, lớn hơn biển nhiều lần
        cv2.rectangle(img, (100, 150), (700, 560), BLUE, -1)
    x1, y1, x2, y2 = 300, 380, 520, 450
    cv2.rectangle(img, (x1, y1), (x2, y2), (200, 90, 25), -1)
    for i in range(7):  # 7 "ký tự" trắng
        cx = x1 + 15 + i * 30
        cv2.rectangle(img, (cx, y1 + 12), (cx + 14, y2 - 12), (255, 255, 255), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 2)  # viền trắng như biển thật
    return img, (x1, y1, x2 + 1, y2 + 1)


def test_blue_mask_selects_blue_only():
    hsv = cv2.cvtColor(np.array([[BLUE, (128, 128, 128), (30, 30, 200)]], np.uint8), cv2.COLOR_BGR2HSV)
    m = blue_mask(hsv, [95, 130], 70, 50)
    assert m[0].tolist() == [255, 0, 0]


def test_localize_color_finds_plate():
    img, gt = _plate_image()
    cands = localize_color(img, CFG)
    assert cands and all(c.method == "color" for c in cands)
    assert max(iou(c.bbox, gt) for c in cands) >= 0.5


def test_transition_mask_separates_plate_from_blue_body():
    img, gt = _plate_image(body_blue=True)
    p = _params(CFG)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    t = transition_mask(hsv, blue_mask(hsv, p["h_range"], 70, 50), p)
    x1, y1, x2, y2 = gt
    inside = (t[y1:y2, x1:x2] > 0).mean()
    outside = (t[160:360, 110:690] > 0).mean()  # thân xe xanh, không ký tự
    assert inside > 0.2 and outside < 0.01
    cands = localize_color(img, CFG)
    assert max(iou(c.bbox, gt) for c in cands) >= 0.5


def test_localize_edge_color_pool():
    img, gt = _plate_image(body_blue=True)
    cands = localize_edge_color(img, CFG)
    assert 0 < len(cands) <= _params(CFG)["pool_k"]
    assert max(iou(c.bbox, gt) for c in cands) >= 0.5
    for a in range(len(cands)):
        for b in range(a + 1, len(cands)):
            assert iou(cands[a].bbox, cands[b].bbox) <= 0.5
