# OWNER: SHARED
"""Pipeline đọc biển số trọn vẹn cho một ảnh (cuối kỳ C5a, issue #50).

Một hàm `run_pipeline` nối mọi khâu: định vị → nắn → nhị phân → tách ký tự → OCR, trả kết quả kèm
điểm từng khâu và thời gian từng khâu. Giao diện (app/gradio_app.py), chế độ batch
(experiments/batch_read.py) và thí nghiệm đầu-cuối đều gọi hàm này, để mọi nơi chạy đúng một pipeline.

Model cần (dựng bằng script, lưu ở `paths.models`): ranker.joblib (experiments/train_ranker.py),
ocr_knn.joblib / ocr_template.joblib (experiments/train_ocr.py), svm.joblib nếu chọn định vị giữa kỳ.
"""
from __future__ import annotations

import copy
import os

import joblib
import numpy as np

from lpr.io_utils import timer
from lpr.localize.edge import localize_edge
from lpr.localize.hog_svm import localize_edge_svm
from lpr.localize.ranker import localize_ranked
from lpr.ocr import normalize_plate, read_plate
from lpr.rectify import quad_from_candidate, warp_plate
from lpr.segment import segment

LOCALIZERS = ("ranked", "edge_svm", "edge")
LOC_MODEL = {"ranked": "ranker", "edge_svm": "svm", "edge": None}
MODEL_SCRIPT = {"ranker": "experiments/train_ranker.py --models rbf:1", "svm": "experiments/train_hog_svm.py",
                "ocr_knn": "experiments/train_ocr.py", "ocr_template": "experiments/train_ocr.py",
                "ocr_svm": "experiments/train_ocr.py"}
STATUSES = ("ok", "rejected", "bad_segmentation", "no_plate")
STEP_NAMES = ("localize", "rectify", "segment", "ocr")
_CACHE: dict[str, object] = {}


def load_model(name: str, cfg: dict, root: str = "."):
    """Nạp `<paths.models>/<name>.joblib` (nhớ sau lần đầu). Thiếu file → FileNotFoundError kèm lệnh dựng."""
    path = os.path.normpath(os.path.join(root, cfg["paths"]["models"], f"{name}.joblib"))
    if path not in _CACHE:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Thiếu {path}. Dựng bằng: python {MODEL_SCRIPT.get(name, '?')}")
        _CACHE[path] = joblib.load(path)
    return _CACHE[path]


def load_models(cfg: dict, localizer: str = "ranked", ocr: str | None = None, root: str = ".") -> dict:
    """Model cho run_pipeline: {"localizer": model | None, "ocr": model}."""
    if localizer not in LOCALIZERS:
        raise ValueError(f"localizer không hợp lệ: {localizer!r} {LOCALIZERS}")
    name = LOC_MODEL[localizer]
    ocr = ocr or cfg["ocr"]["method"]
    return {"localizer": load_model(name, cfg, root) if name else None,
            "ocr": load_model(f"ocr_{ocr}", cfg, root)}


def run_pipeline(img: np.ndarray, cfg: dict, models: dict, localizer: str = "ranked",
                 quad_method: str | None = None, binarizer: str | None = None, segmenter: str = "template",
                 constrain: bool | None = None, threshold: float | None = None) -> dict:
    """Đọc biển số trên một ảnh BGR. Không sửa `img` và `cfg`.

    Tham số None → lấy từ cfg (rectify.quad_method, binarize.method, ocr.constrain, ocr.reject_threshold).
    Output dict:
      status: ok | rejected (đọc được nhưng confidence < ngưỡng) | bad_segmentation (không đủ 7 hộp)
              | no_plate (không có ứng viên);
      text, confidence (min xác suất ký tự), char_probs, loc_score (điểm xếp hạng top-1),
      n_candidates, bbox, quad, boxes (CharBox trên ảnh biển 220×70), plate (BGR), binary,
      ms: {localize, rectify, segment, ocr} (bước chưa chạy thì vắng).
    """
    cfg = copy.deepcopy(cfg)
    if binarizer is not None:
        cfg["binarize"]["method"] = binarizer
    if threshold is not None:
        cfg.setdefault("ocr", {})["reject_threshold"] = float(threshold)
    quad_method = quad_method or cfg["rectify"]["quad_method"]
    constrain = cfg["ocr"].get("constrain", True) if constrain is None else constrain
    out = {"status": "no_plate", "text": None, "confidence": 0.0, "char_probs": [], "loc_score": None,
           "n_candidates": 0, "bbox": None, "quad": None, "boxes": [], "plate": None, "binary": None, "ms": {}}

    with timer() as t:
        if localizer == "ranked":
            cands = localize_ranked(img, models["localizer"], cfg)
        elif localizer == "edge_svm":
            cands = localize_edge_svm(img, models["localizer"], cfg)
        elif localizer == "edge":
            cands = localize_edge(img, cfg)
        else:
            raise ValueError(f"localizer không hợp lệ: {localizer!r} {LOCALIZERS}")
    out["ms"]["localize"] = t.ms
    out["n_candidates"] = len(cands)
    if not cands:
        return out
    top = cands[0]
    with timer() as t:
        quad = quad_from_candidate(img, top, quad_method)
        plate = warp_plate(img, quad, tuple(cfg["rectify"]["plate_size"]))
    out["ms"]["rectify"] = t.ms
    with timer() as t:
        _, binary = normalize_plate(plate, cfg)
        boxes = segment(binary, segmenter, cfg)
    out["ms"]["segment"] = t.ms
    with timer() as t:
        res = read_plate(plate, boxes, models["ocr"], cfg, constrain=constrain)
    out["ms"]["ocr"] = t.ms
    status = "bad_segmentation" if res["text"] is None else "rejected" if res["rejected"] else "ok"
    out.update(status=status, text=res["text"], confidence=float(res["confidence"]),
               char_probs=list(res["char_probs"]), loc_score=float(top.score), bbox=top.bbox, quad=quad,
               boxes=boxes, plate=plate, binary=binary)
    return out


def to_log(res: dict, options: dict | None = None) -> dict:
    """Phần ghi log được (JSON) của kết quả run_pipeline: bỏ ảnh, đổi numpy sang kiểu Python."""
    return {
        "status": res["status"], "text": res["text"], "confidence": round(float(res["confidence"]), 4),
        "char_probs": [round(float(p), 4) for p in res["char_probs"]],
        "loc_score": None if res["loc_score"] is None else round(float(res["loc_score"]), 4),
        "n_candidates": int(res["n_candidates"]),
        "bbox": None if res["bbox"] is None else [int(v) for v in res["bbox"]],
        "quad": None if res["quad"] is None else np.round(np.asarray(res["quad"], float), 1).tolist(),
        "char_boxes": [[int(b.x1), int(b.y1), int(b.x2), int(b.y2)] for b in res["boxes"]],
        "ms": {k: round(float(v), 1) for k, v in res["ms"].items()},
        "ms_total": round(float(sum(res["ms"].values())), 1),
        "options": options or {},
    }
