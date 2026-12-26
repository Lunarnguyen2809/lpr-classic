# OWNER: B
"""C5c: giao diện Gradio chạy offline, xem từng bước đọc biển số của một ảnh (issue #50).

Mọi bước là xử lý ảnh / học máy cổ điển đã có trong src/lpr; file này chỉ nối và hiển thị.
`analyze` nạp model rồi gọi `lpr.pipeline.run_pipeline` (C5a), cùng pipeline với chế độ batch.

Cần: models/ranker.joblib (train_ranker.py), models/ocr_knn.joblib và ocr_template.joblib (train_ocr.py);
models/svm.joblib (train_hog_svm.py) cho cột giữa kỳ; thiếu thì trang chỉ hiện cuối kỳ.

Ví dụ:
    python app/gradio_app.py            # mở http://127.0.0.1:7860
"""
from __future__ import annotations

import argparse
import base64
import functools
import html
import os
import sys

import cv2
import joblib
import numpy as np
import pandas as pd

from lpr.config import load_config
from lpr.pipeline import LOC_MODEL, MODEL_SCRIPT, run_pipeline, to_log
from lpr.visualize import draw_char_boxes

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# (nhãn hiển thị, giá trị); giá trị đầu là mặc định của pipeline cuối kỳ
LOCALIZERS = [("Cuối kỳ: cạnh + màu + xếp hạng SVM", "ranked"), ("Giữa kỳ: cạnh + SVM", "edge_svm"),
              ("Chỉ cạnh Sobel", "edge")]
AUTO = "auto"   # thử nhiều giả thuyết (ứng viên × cách nắn), giữ kết quả tin cậy nhất
QUADS = [("Tự động (chọn kết quả tin cậy nhất)", AUTO), ("Fit 4 cạnh", "lines"), ("approxPolyDP", "approxpoly"), ("minAreaRect", "minarearect")]
BINARIZERS = [("Otsu", "otsu"), ("Adaptive", "adaptive")]
SEGMENTERS = [("Khớp khuôn 7 ô", "template"), ("Projection", "projection"), ("CCA", "cca")]
OCRS = [("kNN trên HOG", "knn"), ("SVM RBF trên HOG", "svm"), ("So mẫu NCC", "template")]
# cấu hình giữa kỳ + OCR của E10, để so trên cùng một ảnh
MIDTERM = {"localizer": "edge_svm", "quad_method": "approxpoly", "binarizer": "otsu", "segmenter": "cca", "ocr": "knn"}
ONE_READ = {"quad_method": "lines"}      # cuối kỳ, một giả thuyết
# ba tình huống để trình bày, đều là ảnh tune: (mã ảnh, nhãn nút, tên hai cột, cấu hình của cột trái)
CASES = [("tilt_0016", "1. Giữa kỳ chọn nhầm chỗ", ("Giữa kỳ", "Cuối kỳ"), MIDTERM),
         ("base_0055", "2. Chưa chắc thì thử lại", ("Đọc một lần", "Có thử lại"), ONE_READ),
         ("tilt_0026", "3. Không đọc nổi thì từ chối", ("Giữa kỳ", "Cuối kỳ"), MIDTERM)]
CUSTOM = "Theo lựa chọn"                 # tên cột phải khi có lựa chọn khác bộ cuối kỳ
LOCALIZER_NOTES = {"ranked": "Cạnh + màu, SVM RBF", "edge_svm": "Cạnh, SVM tuyến tính",
                   "edge": "Cạnh, không SVM"}
OK, REJECTED, WRONG = "Đọc đúng", "Từ chối", "Đọc sai"
VN_TRUTH = "Việt Nam, chưa hỗ trợ"      # ảnh Việt Nam không có nhãn chuỗi biển
# ảnh mẫu: (tên nhóm, ghi chú, [(mã ảnh, kết quả của pipeline mặc định)]). Ảnh CCPD lấy từ tune, có đủ cả đúng,
# từ chối và sai; tỉ lệ trong ghi chú là của cả nhóm trên test-ck (E10). Ảnh vn_* thuộc bộ tanhphp (Apache 2.0).
SAMPLE_GROUPS = [
    ("Ảnh thường", "Trên test mới, nhóm này đọc đúng 80.0%.",
     [("base_0011", OK), ("base_0002", OK), ("base_0019", OK), ("base_0039", OK), ("base_0055", OK),
      ("base_0329", REJECTED), ("base_0104", REJECTED), ("base_0347", WRONG), ("base_0204", WRONG)]),
    ("Nghiêng", "Trên test mới, nhóm này đọc đúng 22.2%.",
     [("tilt_0016", OK), ("tilt_0037", OK), ("tilt_0039", OK), ("tilt_0026", REJECTED), ("tilt_0027", REJECTED),
      ("tilt_0009", REJECTED), ("tilt_0025", WRONG), ("tilt_0019", WRONG)]),
    ("Mờ", "Trên test mới, nhóm này đọc đúng 5.4%.",
     [("blur_0026", OK), ("blur_0016", REJECTED), ("blur_0039", REJECTED), ("blur_0006", REJECTED),
      ("blur_0009", WRONG), ("blur_0012", WRONG), ("blur_0004", WRONG)]),
    ("Tối hoặc chói", "Trên test mới, nhóm này đọc đúng 11.4%. Trên tune không ảnh nào đọc đúng.",
     [("db_0006", REJECTED), ("db_0009", REJECTED), ("db_0025", REJECTED), ("db_0037", REJECTED),
      ("db_0012", REJECTED), ("db_0039", WRONG)]),
    ("Cảnh khó", "Trên test mới, nhóm này đọc đúng 16.8%.",
     [("challenge_0025", OK), ("challenge_0026", OK), ("challenge_0004", REJECTED), ("challenge_0027", REJECTED),
      ("challenge_0016", REJECTED), ("challenge_0037", WRONG), ("challenge_0039", WRONG)]),
    ("Biển Việt Nam", "Chưa hỗ trợ: phần lớn nền trắng, bố cục khác khuôn 7 ô. Không tính vào kết quả.",
     [("vn_0074", REJECTED), ("vn_0075", REJECTED), ("vn_0076", REJECTED), ("vn_0051", REJECTED),
      ("vn_0056", REJECTED), ("vn_0049", WRONG)]),
]
# màu theo slide: đúng, sai, chưa chắc, chưa biết đúng sai
GOOD, BAD, UNSURE, NEUTRAL = "#1a8a55", "#c4505a", "#7a5cc0", "#4472c4"
CSS = """
.gradio-container {max-width: 1500px !important; padding-top: 8px !important}
.lpr-head h1 {font-size: 1.45rem; margin: 0} .lpr-head p {margin: 2px 0 0; color: #5d6472}
.lpr-empty {padding: 50px 0; text-align: center; font-size: 1.2rem; color: #5d6472}
.lpr-page {display: flex; gap: 18px; align-items: stretch; color: #262a34}
.lpr-card {flex: 1 1 0; min-width: 0; display: flex; flex-direction: column; border-top: 5px solid var(--c); background: #f4f6fb; border-radius: 6px; padding: 8px 10px}
.lpr-card h3 {margin: 0 0 6px; font-size: 1.15rem; color: #262a34}
.lpr-card img {width: 100%; height: min(43vh, 520px); object-fit: contain; margin: 0}
.lpr-card p {margin: 8px 0 0; font-weight: 600; font-size: 1.05rem; color: var(--c)}
.lpr-side {flex: 1.25 1 0; min-width: 0; display: flex; flex-direction: column; gap: 10px}
.lpr-result {border-left: 6px solid var(--c); padding: 2px 14px}
.lpr-title {color: var(--c); font-weight: 600; font-size: 1.15rem}
.lpr-text {font-size: 2.7rem; font-weight: 700; letter-spacing: .1em; line-height: 1.25; white-space: nowrap; color: #262a34}
.lpr-note {color: #454b58; line-height: 1.45}
.lpr-step {display: grid; grid-template-columns: 92px 1fr; align-items: center; gap: 12px}
.lpr-step h4 {margin: 0; font-size: 1rem; font-weight: 600; color: #38568f}
.lpr-step img {height: 88px; width: auto; max-width: 100%; margin: 0; border-radius: 3px}
.lpr-cells {display: flex; gap: 6px}
.lpr-cell {flex: 1; max-width: 62px; text-align: center; background: #eaf0fa; border-radius: 5px; padding: 3px 0; color: #262a34}
.lpr-cell b {display: block; font-size: 1.5rem; line-height: 1.25} .lpr-cell span {font-size: .88rem}
.lpr-cell.weak {background: #e6def6; outline: 2px solid #7a5cc0}
.lpr-samples .caption-label {font-size: .85rem}
.lpr-config {margin-top: 10px; color: #262a34; overflow-x: auto}
.lpr-config table {width: 100%; border-collapse: collapse; font-size: .95rem; margin: 0}
.lpr-config th, .lpr-config td {border: 1px solid #d9dfec; white-space: nowrap}
.lpr-config th {background: #4472c4; color: #fff; text-align: left; font-weight: 600; padding: 4px 10px}
.lpr-config td {background: #f4f6fb; padding: 4px 10px; vertical-align: top}
.lpr-config td:first-child {font-weight: 600}
.lpr-config td.diff {background: #e6def6} .lpr-config td small {display: block; color: #5d6472; font-size: .85rem}
.lpr-config p {margin: 5px 0 0; font-size: .9rem; color: #454b58}
@media (max-width: 900px) {.lpr-page {flex-direction: column}}
"""


@functools.lru_cache(maxsize=None)
def _load(path: str):
    return joblib.load(path)


def get_model(name: str, cfg: dict):
    """Nạp models/<name>.joblib (nhớ lại sau lần đầu). Thiếu file → FileNotFoundError kèm lệnh dựng."""
    path = os.path.join(ROOT, cfg["paths"]["models"], f"{name}.joblib")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Thiếu models/{name}.joblib. Dựng bằng: python {MODEL_SCRIPT[name]}")
    return _load(path)


def analyze(img: np.ndarray, cfg: dict, localizer: str = "ranked", quad_method: str = AUTO,
            binarizer: str = "otsu", segmenter: str = "template", ocr: str = "knn",
            constrain: bool = True, threshold: float | None = None) -> dict:
    """Nạp model rồi gọi `lpr.pipeline.run_pipeline` (C5a); output như run_pipeline. Không sửa `cfg`, `img`.

    quad_method "auto" → chọn giả thuyết; cách cụ thể → chỉ chạy cách đó.
    """
    # nạp model trước khi chạy, để ms chỉ tính thời gian xử lý
    name = LOC_MODEL[localizer]
    models = {"localizer": get_model(name, cfg) if name else None, "ocr": get_model(f"ocr_{ocr}", cfg)}
    return run_pipeline(img, cfg, models, localizer=localizer,
                        quad_method=None if quad_method == AUTO else quad_method, binarizer=binarizer,
                        segmenter=segmenter, constrain=constrain, threshold=threshold)


def verdict(res: dict, truth: str | None = None) -> tuple[str, str]:
    """(màu, câu nhận xét) cho một kết quả. Có `truth` (biển thật) thì nói đọc đúng hay sai mấy ký tự."""
    if res["status"] == "no_plate":
        return BAD, "Không tìm thấy vùng nào giống biển số"
    if res["status"] == "bad_segmentation":
        return BAD, f"Tách ra {len(res['boxes'])} ký tự, cần đúng 7 để đọc"
    if res["status"] == "rejected":
        return UNSURE, "Từ chối, chuyển người trực"
    if not truth:
        return NEUTRAL, "Đọc được"
    if truth == VN_TRUTH:
        return BAD, "Đọc sai: chưa hỗ trợ biển Việt Nam"
    wrong = sum(a != b for a, b in zip(res["text"], truth))
    return (GOOD, "Đọc đúng cả 7 ký tự") if wrong == 0 else (BAD, f"Đọc sai {wrong} ký tự")


def _bgr(colour: str) -> tuple[int, int, int]:
    return int(colour[5:7], 16), int(colour[3:5], 16), int(colour[1:3], 16)


def draw_result(img: np.ndarray, res: dict, colour: str = NEUTRAL) -> np.ndarray:
    """Bản sao ảnh BGR có khung bốn góc của biển mà pipeline đã chọn."""
    out = img.copy()
    if res["quad"] is None:
        return out
    th = max(3, round(max(img.shape[:2]) / 160))
    pts = [np.round(res["quad"]).astype(np.int32)]
    cv2.polylines(out, pts, True, (255, 255, 255), th + 4, cv2.LINE_AA)   # viền trắng để nổi trên mọi nền
    cv2.polylines(out, pts, True, _bgr(colour), th, cv2.LINE_AA)
    return out


def focus_window(shape: tuple, quads: list, ratio: float = 0.82, margin: float = 2.0) -> tuple[int, int, int, int]:
    """Cửa sổ (x1, y1, x2, y2) quanh mọi `quads`, rộng gấp khoảng `margin` lần vùng đó, tỉ lệ rộng/cao gần `ratio`.

    Hai ảnh so sánh dùng chung một cửa sổ nên cắt như nhau. Không có quad nào thì lấy cả ảnh.
    """
    h, w = shape[:2]
    pts = [np.asarray(q, float) for q in quads if q is not None]
    if not pts:
        return 0, 0, w, h
    box = np.clip(np.concatenate(pts), 0, (w, h))
    lo, hi = box.min(0), box.max(0)
    size_w = max((hi[0] - lo[0]) * margin, (hi[1] - lo[1]) * margin * ratio, 0.45 * min(w, h))
    win = np.ceil(np.minimum((size_w, size_w / ratio), (w, h))).astype(int)
    x1, y1 = np.clip((lo + hi - win) / 2, 0, (w - win[0], h - win[1])).astype(int)
    return int(x1), int(y1), int(x1 + win[0]), int(y1 + win[1])


def _img_tag(img: np.ndarray, alt: str, max_side: int = 900) -> str:
    """Ảnh BGR thành thẻ <img> nhúng thẳng trong trang."""
    k = max_side / max(img.shape[:2])
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    data = base64.b64encode(cv2.imencode(".png" if max(img.shape[:2]) < 700 else ".jpg", img)[1]).decode()
    kind = "png" if max(img.shape[:2]) < 700 else "jpeg"
    return f'<img alt="{html.escape(alt)}" src="data:image/{kind};base64,{data}">'


def summary_html(res: dict, truth: str | None = None) -> str:
    """Thẻ kết quả: nhận xét, chuỗi biển, độ tin cậy, cách nắn đã chọn."""
    colour, title = verdict(res, truth)
    text = html.escape(res["text"]) if res["text"] else "—"
    notes = []
    if res["text"]:
        notes.append(f"Độ tin cậy <b>{res['confidence']:.0%}</b>, lấy theo ký tự yếu nhất")
    hyp = res.get("hypothesis")
    if hyp:
        how = f"Nắn bằng {dict((v, k) for k, v in QUADS)[hyp['quad_method']]}"
        notes.append(how + (f", chọn từ {hyp['n_hypotheses']} lần thử" if hyp["n_hypotheses"] > 1 else ""))
    if truth and res["text"] != truth:
        notes.append(f"Biển thật: <b>{html.escape(truth)}</b>")
    return (f'<div class="lpr-result" style="--c:{colour}"><div class="lpr-title">{title}</div>'
            f'<div class="lpr-text">{text}</div><div class="lpr-note">{"<br>".join(notes)}</div></div>')


def chars_html(res: dict) -> str:
    """Bảy ô: ký tự và xác suất, ô yếu nhất được tô nổi."""
    if not res["text"]:
        return '<div class="lpr-note">Không đủ 7 ô nên không đọc.</div>'
    weak = int(np.argmin(res["char_probs"]))
    cells = "".join(f'<div class="lpr-cell{" weak" if i == weak else ""}"><b>{html.escape(c)}</b><span>{p:.0%}</span></div>'
                    for i, (c, p) in enumerate(zip(res["text"], res["char_probs"])))
    return f'<div class="lpr-cells">{cells}</div>'


def page_html(img: np.ndarray, res: dict, old: dict | None = None, truth: str | None = None,
              names: tuple[str, str] = ("Giữa kỳ", "Cuối kỳ")) -> str:
    """Cả phần kết quả: `old` và `res` cạnh nhau (thiếu `old` thì chỉ một cột), rồi ba bước nắn, tách, đọc của `res`."""
    x1, y1, x2, y2 = focus_window(img.shape, [res["quad"], old["quad"] if old else None])
    cards = []
    for name, r in zip(names, (old, res)):
        if r is None:
            continue
        colour, title = verdict(r, truth)
        if r is old and r["text"]:
            title += f": {html.escape(r['text'])} ({r['confidence']:.0%})"
        pic = _img_tag(draw_result(img, r, colour)[y1:y2, x1:x2], f"{name}: vùng biển đã chọn")
        cards.append(f'<div class="lpr-card" style="--c:{colour}"><h3>{name}</h3>{pic}<p>{title}</p></div>')
    steps = ""
    if res["plate"] is not None:
        parts = [("Nắn thẳng", _img_tag(_zoom(res["plate"]), "Biển đã nắn")),
                 ("Tách 7 ô", _img_tag(_zoom(draw_char_boxes(res["binary"], res["boxes"])), "Ảnh nhị phân và hộp ký tự")),
                 ("Đọc từng ô", chars_html(res))]
        steps = "".join(f'<div class="lpr-step"><h4>{t}</h4>{body}</div>' for t, body in parts)
    return f'<div class="lpr-page">{"".join(cards)}<div class="lpr-side">{summary_html(res, truth)}{steps}</div></div>'


def settings(cfg: dict, **changes) -> dict:
    """Bộ cấu hình đầy đủ (tên như tham số của `analyze`): mặc định cuối kỳ, thay bằng `changes`."""
    return {"localizer": "ranked", "quad_method": AUTO, "binarizer": cfg["binarize"]["method"], "segmenter": "template",
            "ocr": cfg["ocr"]["method"], "constrain": cfg["ocr"]["constrain"],
            "threshold": cfg["ocr"]["reject_threshold"], **changes}


def config_html(rows: list[tuple[str, dict]], cfg: dict) -> str:
    """Bảng cấu hình của các cột đang hiện, mỗi dòng một bộ; ô khác bộ cuối kỳ được tô màu.

    Dòng "Theo lựa chọn" ghi thêm giá trị của bộ cuối kỳ dưới ô đã đổi.
    """
    hyp = cfg["pipeline"]["hypotheses"]
    n_cand, n_quad = hyp["top_candidates"], len(hyp["quad_methods"])

    def cells(o):
        quad = (f"Tự động, tối đa {n_cand * n_quad} lần" if o["quad_method"] == AUTO
                else f"{_label(QUADS, o['quad_method'])}, 1 lần")
        return [LOCALIZER_NOTES[o["localizer"]], quad, _label(BINARIZERS, o["binarizer"]),
                _label(SEGMENTERS, o["segmenter"]),
                _label(OCRS, o["ocr"]) + ("" if o["constrain"] else ", bỏ ràng buộc vị trí"),
                f"Tin cậy ≥ {o['threshold']:.0%}"]

    final, body = cells(settings(cfg)), ""
    for name, options in rows:
        tds = "".join(f"<td>{v}</td>" if v == f else
                      f'<td class="diff">{v}{f"<small>Cuối kỳ: {f}</small>" if name == CUSTOM else ""}</td>'
                      for v, f in zip(cells(options), final))
        body += f"<tr><td>{name}</td>{tds}</tr>"
    head = "".join(f"<th>{h}</th>" for h in ("Cấu hình", "Định vị", "Nắn", "Nhị phân", "Tách ký tự", "Đọc ký tự", "Nhận khi"))
    notes = ["Ô tô màu là chỗ khác bộ cuối kỳ."] if 'class="diff"' in body else []
    if any(o["quad_method"] == AUTO for _, o in rows):
        notes.append(f"Tự động: thử {n_cand} vùng × {n_quad} cách nắn, giữ lần đọc tin cậy nhất.")
    if any(name == "Giữa kỳ" for name, _ in rows):
        notes.append("Giữa kỳ chưa có bước đọc, nên dùng kNN và ngưỡng của bộ bên dưới.")
    return (f'<div class="lpr-config"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
            f'<p>{" ".join(notes)}</p></div>')


def _label(choices: list[tuple[str, str]], value: str) -> str:
    return next(label for label, v in choices if v == value)


def _zoom(img: np.ndarray, k: int = 3) -> np.ndarray:
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)


def read_image(path: str) -> np.ndarray:
    """Đọc ảnh BGR; đường dẫn có dấu tiếng Việt vẫn đọc được trên Windows."""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không đọc được ảnh {path}")
    return img


def _row(image_id: str, cfg: dict) -> pd.Series:
    """Dòng nhãn của một ảnh CCPD hoặc ảnh biển Việt Nam (mã vn_*)."""
    ann = pd.read_csv(os.path.join(ROOT, cfg["paths"]["vn" if image_id.startswith("vn_") else "annotations"]), dtype=str)
    return ann.set_index("image_id").loc[image_id]


def load_case(image_id: str, cfg: dict) -> tuple[np.ndarray, str]:
    """(ảnh BGR, biển thật) của một ảnh có nhãn; ảnh Việt Nam không có nhãn chuỗi nên trả VN_TRUTH."""
    row = _row(image_id, cfg)
    return read_image(os.path.join(ROOT, row["file"])), row.get("text", VN_TRUTH)


def sample_groups(cfg: dict) -> list[tuple[str, str, list[tuple[str, str]]]]:
    """`SAMPLE_GROUPS` nhưng chỉ giữ ảnh có trên máy; nhóm không còn ảnh nào thì bỏ."""
    def here(image_id):
        try:
            return os.path.isfile(os.path.join(ROOT, _row(image_id, cfg)["file"]))
        except (OSError, KeyError):
            return False
    groups = [(name, note, [s for s in samples if here(s[0])]) for name, note, samples in SAMPLE_GROUPS]
    return [g for g in groups if g[2]]


def thumbnail(image_id: str, cfg: dict, size: int = 240) -> np.ndarray:
    """Ảnh RGB vuông nhỏ, cắt quanh hộp biển thật để nhìn rõ biển."""
    img, row = load_case(image_id, cfg)[0], _row(image_id, cfg)
    x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
    h, w = img.shape[:2]
    side = int(min(h, w, max(2.2 * (x2 - x1), 2.2 * (y2 - y1), 0.3 * min(h, w))))
    x = int(np.clip((x1 + x2 - side) / 2, 0, w - side))
    y = int(np.clip((y1 + y2 - side) / 2, 0, h - side))
    crop = cv2.resize(img[y:y + side, x:x + side], (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def column_names(options: dict, cfg: dict) -> tuple[str, str]:
    """Tên hai cột khi đọc ảnh tải lên: cột phải chỉ gọi là "Cuối kỳ" khi mọi lựa chọn đúng mặc định."""
    default = {"localizer": "ranked", "quad": AUTO, "binarize": cfg["binarize"]["method"], "segment": "template",
               "ocr": cfg["ocr"]["method"], "constrain": cfg["ocr"]["constrain"],
               "reject_threshold": cfg["ocr"]["reject_threshold"]}
    return "Giữa kỳ", "Cuối kỳ" if options == default else CUSTOM


def compare_result(img: np.ndarray, cfg: dict, options: dict = MIDTERM) -> dict | None:
    """Kết quả của cấu hình đem so; thiếu model (models/svm.joblib) thì None, trang chỉ hiện một cột."""
    try:
        return analyze(img, cfg, **options)
    except FileNotFoundError:
        return None


def build_ui(cfg: dict):
    import gradio as gr

    def run_case(k):
        image_id, _, names, options = CASES[k]
        try:
            img, truth = load_case(image_id, cfg)
            res = analyze(img, cfg)
        except (OSError, ValueError, KeyError) as e:      # thiếu ảnh, model hoặc nhãn
            raise gr.Error(f"Không chạy được ảnh {image_id}: {e}") from e
        marks = [gr.update(variant="primary" if i == k else "secondary") for i in range(len(CASES))]
        old = compare_result(img, cfg, options)
        rows = [(names[0], settings(cfg, **options))] * (old is not None) + [(names[1], settings(cfg))]
        return [page_html(img, res, old, truth, names) + config_html(rows, cfg), to_log(res), *marks]

    def run_image(img, truth, compare, localizer, quad_method, binarizer, segmenter, ocr, constrain, threshold):
        options = {"localizer": localizer, "quad": quad_method, "binarize": binarizer, "segment": segmenter,
                   "ocr": ocr, "constrain": constrain, "reject_threshold": threshold}
        try:
            res = analyze(img, cfg, localizer, quad_method, binarizer, segmenter, ocr, constrain, threshold)
        except FileNotFoundError as e:
            raise gr.Error(str(e)) from e
        # cùng ràng buộc và ngưỡng với cột bên phải thì hai cột mới so được với nhau
        midterm = {**MIDTERM, "constrain": constrain, "threshold": threshold}
        old = compare_result(img, cfg, midterm) if compare else None
        names = column_names(options, cfg)
        rows = [(names[0], settings(cfg, **midterm))] * (old is not None) + [
            (names[1], settings(cfg, localizer=localizer, quad_method=quad_method, binarizer=binarizer,
                                segmenter=segmenter, ocr=ocr, constrain=constrain, threshold=threshold))]
        marks = [gr.update(variant="secondary") for _ in CASES]
        return [page_html(img, res, old, truth, names) + config_html(rows, cfg), to_log(res, options), *marks]

    def run_upload(rgb, truth, *options):
        if rgb is None:
            raise gr.Error("Chưa có ảnh. Tải ảnh lên hoặc bấm một ảnh mẫu.")
        return run_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), truth, *options)

    def sample_handler(samples):
        def run_sample(evt: gr.SelectData, *options):
            try:
                img, truth = load_case(samples[evt.index][0], cfg)
            except (OSError, ValueError, KeyError) as e:
                raise gr.Error(f"Không mở được ảnh mẫu: {e}") from e
            return [*run_image(img, truth, *options), cv2.cvtColor(img, cv2.COLOR_BGR2RGB), truth]
        run_sample.__annotations__["evt"] = gr.SelectData   # chú thích kiểu đang là chuỗi, Gradio cần kiểu thật
        return run_sample

    # font hệ thống: theme mặc định tải Google Fonts, không chạy được khi offline
    theme = gr.themes.Soft(primary_hue="indigo", font=["Segoe UI", "Microsoft YaHei", "sans-serif"],
                           font_mono=["Consolas", "monospace"])
    with gr.Blocks(title="Đọc biển số xe", analytics_enabled=False) as ui:
        gr.HTML('<div class="lpr-head"><h1>Đọc biển số xe bằng xử lý ảnh cổ điển</h1>'
                "<p>Biển xanh một dòng, 7 ký tự (bộ CCPD). Chưa đọc được biển Việt Nam.</p></div>")
        with gr.Row():
            buttons = [gr.Button(label, size="lg") for _, label, *_ in CASES]
        page = gr.HTML('<div class="lpr-empty">Bấm một tình huống ở trên, hoặc một ảnh mẫu bên dưới.</div>'
                       + config_html([("Giữa kỳ", settings(cfg, **MIDTERM)), ("Cuối kỳ", settings(cfg))], cfg))
        galleries = []
        with gr.Accordion("Ảnh mẫu theo nhóm (bấm vào ảnh để đọc)", open=True):
            for name, note, samples in sample_groups(cfg):
                with gr.Tab(name):
                    gr.HTML(f'<div class="lpr-note">{note} Ảnh dưới đây chọn để minh họa.</div>')
                    pics = gr.Gallery([(thumbnail(i, cfg), kind) for i, kind in samples], columns=9, fit_columns=False, height=170,
                                      show_label=False, allow_preview=False, interactive=False, buttons=[],
                                      elem_classes="lpr-samples")
                    galleries.append((pics, samples))
        truth = gr.State(None)      # biển thật của ảnh mẫu đang chọn; ảnh tự tải lên thì None
        with gr.Accordion("Thử ảnh khác hoặc đổi phương pháp", open=False):
            with gr.Row():
                with gr.Column(scale=1):
                    # png: mặc định webp nén mất dữ liệu, đọc lại ảnh mẫu sẽ ra kết quả khác
                    image = gr.Image(label="Ảnh vào", type="numpy", sources=["upload", "clipboard"], height=300,
                                     format="png")
                with gr.Column(scale=1):
                    localizer = gr.Radio(LOCALIZERS, value="ranked", label="Định vị")
                    quad_method = gr.Radio(QUADS, value=AUTO, label="Nắn")
                    binarizer = gr.Radio(BINARIZERS, value=cfg["binarize"]["method"], label="Nhị phân")
                    segmenter = gr.Radio(SEGMENTERS, value="template", label="Tách ký tự")
                    ocr = gr.Radio(OCRS, value=cfg["ocr"]["method"], label="Đọc ký tự")
                    constrain = gr.Checkbox(cfg["ocr"]["constrain"],
                                            label="Ràng buộc vị trí (ô 1 chữ Hán, ô 2 chữ cái, còn lại chữ hoặc số)")
                    threshold = gr.Slider(0, 1, value=cfg["ocr"]["reject_threshold"], step=0.05,
                                          label="Ngưỡng từ chối (độ tin cậy thấp hơn thì báo không chắc)")
                    compare = gr.Checkbox(True, label="So với pipeline giữa kỳ")
                    button = gr.Button("Đọc biển số", variant="primary")
        with gr.Accordion("Log JSON", open=False):
            log = gr.JSON()
        outputs = [page, log, *buttons]
        for k, b in enumerate(buttons):
            b.click(functools.partial(run_case, k), None, outputs, show_progress="minimal")
        to_top = {"fn": None, "js": "() => window.scrollTo({top: 0, behavior: 'smooth'})"}   # kết quả ở đầu trang
        options = [compare, localizer, quad_method, binarizer, segmenter, ocr, constrain, threshold]
        button.click(run_upload, [image, truth, *options], outputs, show_progress="minimal").success(**to_top)
        for pics, samples in galleries:
            pics.select(sample_handler(samples), options, [*outputs, image, truth],
                        show_progress="minimal").success(**to_top)
        gr.on([image.upload, image.clear, image.input], lambda: None, None, truth)
    return ui, theme


def warm_up(cfg: dict) -> None:
    """Nạp model và chạy thử một ảnh, để lần bấm đầu tiên lúc trình bày không phải chờ."""
    try:
        img, _ = load_case(CASES[0][0], cfg)
        analyze(img, cfg)
        compare_result(img, cfg)
    except (OSError, ValueError, KeyError) as e:
        print(f"Bỏ qua bước nạp sẵn: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "default.yaml"))
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ui, theme = build_ui(cfg)
    warm_up(cfg)
    # chỉ nghe trên máy này, không tạo link công khai: ảnh có biển số xe thật
    ui.launch(server_name="127.0.0.1", server_port=args.port, share=False, theme=theme, css=CSS, footer_links=[],
              js="() => document.body.classList.remove('dark')")   # nền sáng để dễ nhìn trên máy chiếu


if __name__ == "__main__":
    main()
