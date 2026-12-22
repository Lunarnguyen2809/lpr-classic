# OWNER: B
"""C5c: giao diện Gradio chạy offline, xem từng bước đọc biển số của một ảnh (issue #50).

Mọi bước là xử lý ảnh / học máy cổ điển đã có trong src/lpr; file này chỉ nối và hiển thị.
`analyze` nạp model rồi gọi `lpr.pipeline.run_pipeline` (C5a), cùng pipeline với chế độ batch.

Cần: models/ranker.joblib (train_ranker.py), models/ocr_knn.joblib và ocr_template.joblib (train_ocr.py);
models/svm.joblib (train_hog_svm.py) nếu chọn định vị giữa kỳ.

Ví dụ:
    python app/gradio_app.py            # mở http://127.0.0.1:7860
"""
from __future__ import annotations

import argparse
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


def draw_result(img: np.ndarray, res: dict) -> np.ndarray:
    """Bản sao ảnh BGR có bbox top-1 (đỏ) và quad sau khi nắn (xanh lá)."""
    out = img.copy()
    if res["bbox"] is None:
        return out
    th = max(2, round(max(img.shape[:2]) / 400))
    x1, y1, x2, y2 = (int(v) for v in res["bbox"])
    cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), (0, 0, 255), th)
    cv2.polylines(out, [np.round(res["quad"]).astype(np.int32)], True, (0, 255, 0), th)
    return out


def summary_html(res: dict) -> str:
    """Thẻ kết quả: trạng thái, chuỗi biển, độ tin cậy."""
    colour, title = {
        "ok": ("#15803d", "Đọc được"),
        "rejected": ("#b45309", "Không chắc, cần người xem lại"),
        "bad_segmentation": ("#b91c1c", f"Tách ra {len(res['boxes'])} ký tự, cần đúng 7 để đọc"),
        "no_plate": ("#b91c1c", "Không tìm thấy vùng nào giống biển số"),
    }[res["status"]]
    text = html.escape(res["text"]) if res["text"] else "—"
    conf = f"Độ tin cậy {res['confidence']:.0%} (ký tự yếu nhất)" if res["text"] else ""
    hyp = res.get("hypothesis")
    how = f"Nắn bằng {dict((v, k) for k, v in QUADS)[hyp['quad_method']]}" if hyp else ""
    if hyp and hyp["n_hypotheses"] > 1:
        how += f", chọn từ {hyp['n_hypotheses']} lần thử"
    return (f'<div style="border-left:6px solid {colour};padding:8px 16px">'
            f'<div style="color:{colour};font-weight:600">{title}</div>'
            f'<div style="font-size:2.2rem;font-weight:700;letter-spacing:.12em;line-height:1.4">{text}</div>'
            f'<div>{conf}</div><div>{how}</div></div>')


def _rgb(img: np.ndarray | None) -> np.ndarray | None:
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _zoom(img: np.ndarray, k: int = 3) -> np.ndarray:
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)


def sample_images(cfg: dict) -> list[str]:
    """Đường dẫn các ảnh mẫu `demo.samples` (tune) có trên máy; thiếu dữ liệu thì trả danh sách rỗng."""
    ann = pd.read_csv(os.path.join(ROOT, cfg["paths"]["annotations"]), dtype=str).set_index("image_id")
    paths = [os.path.join(ROOT, ann.loc[i, "file"]) for i in cfg["demo"]["samples"] if i in ann.index]
    return [p for p in paths if os.path.isfile(p)]


def build_ui(cfg: dict):
    import gradio as gr

    empty_table = pd.DataFrame(columns=["Ô", "Ký tự", "Xác suất"])

    def run(rgb, localizer, quad_method, binarizer, segmenter, ocr, constrain, threshold):
        if rgb is None:
            return "", None, None, None, empty_table, None
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        options = {"localizer": localizer, "quad": quad_method, "binarize": binarizer, "segment": segmenter,
                   "ocr": ocr, "constrain": constrain, "reject_threshold": threshold}
        try:
            res = analyze(img, cfg, localizer, quad_method, binarizer, segmenter, ocr, constrain, threshold)
        except FileNotFoundError as e:
            raise gr.Error(str(e)) from e
        chars = None if res["binary"] is None else _rgb(_zoom(draw_char_boxes(res["binary"], res["boxes"])))
        table = pd.DataFrame({"Ô": range(1, 8), "Ký tự": list(res["text"]),
                              "Xác suất": np.round(res["char_probs"], 3)}) if res["text"] else empty_table
        plate = None if res["plate"] is None else _rgb(_zoom(res["plate"]))
        return summary_html(res), _rgb(draw_result(img, res)), plate, chars, table, to_log(res, options)

    # font hệ thống: theme mặc định tải Google Fonts, không chạy được khi offline
    theme = gr.themes.Soft(font=["Segoe UI", "Microsoft YaHei", "sans-serif"], font_mono=["Consolas", "monospace"])
    with gr.Blocks(title="Đọc biển số xe", analytics_enabled=False) as ui:
        gr.Markdown("# Đọc biển số xe bằng xử lý ảnh cổ điển\n"
                    "Tải ảnh lên hoặc bấm một ảnh mẫu. Hệ thống được làm cho biển xanh một dòng, 7 ký tự của "
                    "Trung Quốc (bộ CCPD); biển Việt Nam chưa đọc được.")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(label="Ảnh vào", type="numpy", sources=["upload", "clipboard"], height=420)
                button = gr.Button("Đọc biển số", variant="primary")
                samples = sample_images(cfg)
                if samples:
                    gr.Examples(samples, inputs=image, label="Ảnh mẫu")
                with gr.Accordion("Chọn phương pháp từng khâu", open=False):
                    localizer = gr.Radio(LOCALIZERS, value="ranked", label="Định vị")
                    quad_method = gr.Radio(QUADS, value=AUTO, label="Nắn")
                    binarizer = gr.Radio(BINARIZERS, value=cfg["binarize"]["method"], label="Nhị phân")
                    segmenter = gr.Radio(SEGMENTERS, value="template", label="Tách ký tự")
                    ocr = gr.Radio(OCRS, value=cfg["ocr"]["method"], label="Đọc ký tự")
                    constrain = gr.Checkbox(cfg["ocr"]["constrain"],
                                            label="Ràng buộc vị trí (ô 1 chữ Hán, ô 2 chữ cái, còn lại chữ hoặc số)")
                    threshold = gr.Slider(0, 1, value=cfg["ocr"]["reject_threshold"], step=0.05,
                                          label="Ngưỡng từ chối (độ tin cậy thấp hơn thì báo không chắc)")
            with gr.Column(scale=1):
                summary = gr.HTML()
                keep = ["download", "fullscreen"]   # bỏ nút share: nút này đẩy ảnh ra ngoài máy
                located = gr.Image(label="Định vị (đỏ) và 4 góc biển (xanh lá)", height=420, buttons=keep)
                plate = gr.Image(label="Biển đã nắn", buttons=keep)
                chars = gr.Image(label="Nhị phân và hộp ký tự", buttons=keep)
                table = gr.Dataframe(value=empty_table, label="Xác suất từng ký tự", interactive=False)
                with gr.Accordion("Log JSON", open=False):
                    log = gr.JSON()
        inputs = [image, localizer, quad_method, binarizer, segmenter, ocr, constrain, threshold]
        outputs = [summary, located, plate, chars, table, log]
        button.click(run, inputs, outputs)
        image.change(run, inputs, outputs)
    return ui, theme


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "default.yaml"))
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    ui, theme = build_ui(load_config(args.config))
    # chỉ nghe trên máy này, không tạo link công khai: ảnh có biển số xe thật
    ui.launch(server_name="127.0.0.1", server_port=args.port, share=False, theme=theme,
              allowed_paths=[os.path.join(ROOT, "data", "ccpd_subset")])


if __name__ == "__main__":
    main()
