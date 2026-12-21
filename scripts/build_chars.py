# OWNER: B
"""N2-B: cắt ký tự có nhãn từ quad gt → data/chars/chars_{train,val,tune}.npz (plan/b-cuoi-ki.md).

Mỗi biển: warp quad gt về 220×70 → normalize_plate (Otsu gray) → segment_template (đúng 7 ô)
→ crop_char trên ảnh xám chữ sáng; nhãn ô i = ký tự thứ i của chuỗi biển.
train / val: train-ck (annotations_extra.csv), val = 15% ảnh theo băm md5 image_id (tách theo ảnh).
tune: 198 ảnh giữa kỳ, chỉ để đo (không huấn luyện OCR, giữ Mốc 2 sạch).
Riêng train: thêm --jitter-copies bản cắt từ quad gt bị rung (σ = --jitter × rộng biển), mô phỏng
crop từ quad dự đoán (C3d: quad pred lệch làm ô ký tự lệch/nghiêng). val, tune chỉ dùng quad gt.

Ví dụ:
    python scripts/build_chars.py
    python scripts/build_chars.py --sheet results/figures/chars_sheet.png
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from collections import Counter

import cv2
import numpy as np
import pandas as pd

from lpr.config import load_config
from lpr.data.dataset import _row_to_record, load_records
from lpr.io_utils import ensure_dir, read_image, write_image
from lpr.ocr import crop_char, normalize_plate
from lpr.rectify import warp_plate
from lpr.segment import segment_template

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

VAL_PERCENT = 15


def is_val(image_id: str) -> bool:
    """15% ảnh train-ck làm validation, chọn theo băm md5 (ổn định giữa các máy)."""
    return int(hashlib.md5(image_id.encode("utf-8")).hexdigest(), 16) % 100 < VAL_PERCENT


def extra_records(cfg: dict) -> list:
    ann = pd.read_csv("data/annotations_extra.csv", dtype={"image_id": str, "text": str})
    sp = pd.read_csv("data/splits_extra.csv", dtype=str)
    df = ann.merge(sp, on="image_id")
    df = df[df["split"] == "train_ck"]
    return [_row_to_record(r) for _, r in df.iterrows()]


def jitter_quad(quad: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Rung 4 góc quad gt theo N(0, sigma × rộng biển) để mô phỏng sai số của quad dự đoán."""
    width = float(np.linalg.norm(quad[1] - quad[0]))
    return (quad + rng.normal(0, sigma * width, quad.shape)).astype(np.float32)


def cut(records: list, cfg: dict, jitter: float = 0.0, copies: int = 0, seed: int = 0) -> dict[str, np.ndarray]:
    """Cắt 7 ký tự mỗi biển từ quad gt; thêm `copies` bản cắt từ quad gt bị rung (jitter > 0)."""
    size = tuple(cfg["rectify"]["plate_size"])
    rng = np.random.default_rng(seed)
    chars, labels, pos, ids, subsets = [], [], [], [], []
    skipped = 0
    for r in records:
        if not os.path.isfile(r.path) or not r.text or len(r.text) != 7:
            skipped += 1
            continue
        img = read_image(r.path)
        quads = [r.quad] + [jitter_quad(r.quad, jitter, rng) for _ in range(copies if jitter > 0 else 0)]
        for q in quads:
            plate = warp_plate(img, q, size)
            gray, binary = normalize_plate(plate, cfg)
            for i, b in enumerate(segment_template(binary, cfg)):
                chars.append(crop_char(gray, b))
                labels.append(r.text[i])
                pos.append(i)
                ids.append(r.image_id)
                subsets.append(r.subset)
    if skipped:
        print(f"  bỏ {skipped} ảnh (thiếu file hoặc chuỗi biển)")
    return {"chars": np.stack(chars), "labels": np.array(labels), "pos": np.array(pos, np.int8),
            "image_id": np.array(ids), "subset": np.array(subsets)}


def contact_sheet(data: dict, n: int, path: str, seed: int = 0) -> None:
    """Lưới n ký tự ngẫu nhiên, mỗi ô phóng ×3 kèm nhãn ASCII bên dưới (Hán ghi theo mã vị trí 'P0')."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data["chars"]), size=min(n, len(data["chars"])), replace=False)
    cols, cell_w, cell_h = 10, 16 * 3 + 8, 32 * 3 + 22
    rows = int(np.ceil(len(idx) / cols))
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 255, np.uint8)
    for k, i in enumerate(idx):
        r, c = divmod(k, cols)
        img = cv2.resize(data["chars"][i], (48, 96), interpolation=cv2.INTER_NEAREST)
        y, x = r * cell_h, c * cell_w + 4
        sheet[y:y + 96, x:x + 48] = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        lab = data["labels"][i] if data["labels"][i].isascii() else f"P{data['pos'][i]}"
        cv2.putText(sheet, f"{lab}", (x + 2, y + 114), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
    write_image(path, sheet)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--out", default="data/chars")
    ap.add_argument("--sheet", default="results/figures/chars_sheet.png", help="lưới soát 50 ký tự val")
    ap.add_argument("--jitter", type=float, default=0.03, help="σ rung góc quad gt, theo rộng biển (chỉ train)")
    ap.add_argument("--jitter-copies", type=int, default=1, help="số bản rung thêm mỗi biển train")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dir(args.out)
    train_ck = extra_records(cfg)
    parts = {
        "train": [r for r in train_ck if not is_val(r.image_id)],
        "val": [r for r in train_ck if is_val(r.image_id)],
        "tune": load_records(cfg, split="tune"),
    }
    for name, recs in parts.items():
        data = cut(recs, cfg, args.jitter, args.jitter_copies, seed=cfg["seed"]) if name == "train" else cut(recs, cfg)
        np.savez_compressed(os.path.join(args.out, f"chars_{name}.npz"), **data)
        cnt = Counter(data["labels"].tolist())
        print(f"{name}: {len(recs)} biển, {len(data['labels'])} ký tự, {len(cnt)} lớp; "
              f"Hán: {dict(Counter(data['labels'][data['pos'] == 0].tolist()).most_common(5))}")
        if name == "val" and args.sheet:
            contact_sheet(data, 50, args.sheet)
            print(f"  lưới soát: {args.sheet}")


if __name__ == "__main__":
    main()
