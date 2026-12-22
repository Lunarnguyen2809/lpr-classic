# OWNER: B
"""C4a + C4b + C4c: huấn luyện OCR cổ điển (template NCC, kNN HOG, SVM RBF HOG) trên data/chars, đo trên val
và tune (crop gt). SVM: temperature của softmax hiệu chỉnh trên val.

Số đo: char acc (mọi ô, ô 0 Hán, ô 1–6 Latin), plate acc trên crop gt (đúng cả 7) kèm CI 95% bootstrap,
có / không ràng buộc nhóm vị trí; bảng nhầm lẫn top cặp. Lưu mỗi phương pháp một model
models/ocr_<method>.joblib (app/gradio_app.py cho chọn); pipeline dùng cfg["ocr"]["model_path"].
Không dùng test.

Ví dụ:
    python scripts/build_chars.py
    python experiments/train_ocr.py
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter

import numpy as np
import pandas as pd

from lpr.config import load_config
from lpr.evaluate import bootstrap_ci
from lpr.io_utils import ensure_dir, timer
from lpr.ocr import CharClassifier, save_model

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def load(name: str, root: str = "data/chars") -> dict:
    d = np.load(f"{root}/chars_{name}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def evaluate_split(model: CharClassifier, data: dict, constrain: bool) -> tuple[dict, np.ndarray]:
    """Trả về (bảng số, nhãn dự đoán)."""
    pred, _ = model.predict(data["chars"], data["pos"].tolist(), constrain=constrain)
    pred = np.array(pred)
    ok = pred == data["labels"]
    plate_ok = pd.Series(ok).groupby(data["image_id"]).all()
    mean, lo, hi = bootstrap_ci(plate_ok.to_numpy().astype(float))
    return {
        "char_acc": ok.mean(),
        "acc_pos0_han": ok[data["pos"] == 0].mean(),
        "acc_pos1_6": ok[data["pos"] > 0].mean(),
        "plate_acc": mean, "plate_ci_lo": lo, "plate_ci_hi": hi,
        "n_plates": len(plate_ok),
    }, pred


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--chars", default="data/chars")
    ap.add_argument("--out", default="results/tables/c4_ocr.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    train, val, tune = (load(n, args.chars) for n in ("train", "val", "tune"))
    print(f"train {len(train['labels'])} ký tự, val {len(val['labels'])}, tune {len(tune['labels'])}")
    unseen = set(tune["labels"]) - set(train["labels"])
    if unseen:
        print(f"⚠ lớp có trong tune nhưng không có trong train: {sorted(unseen)}")

    rows, preds, models = [], {}, {}
    for method in ("template", "knn", "svm"):
        with timer() as t:
            m = CharClassifier(method, k=int(cfg["ocr"]["k"]), C=float(cfg["ocr"].get("svm_C", 5.0)))
            m.fit(train["chars"], train["labels"].tolist())
            if method == "svm":   # C4b: temperature của softmax hiệu chỉnh trên val (không dùng tune)
                print(f"svm temperature = {m.calibrate(val['chars'], val['labels'].tolist(), val['pos'].tolist())}")
        models[method] = m
        for split, data in (("val", val), ("tune", tune)):
            for constrain in (False, True):
                with timer() as tp:
                    res, pred = evaluate_split(m, data, constrain)
                preds[(method, split, constrain)] = pred
                rows.append({"method": method, "split": split, "constrain": constrain, **res,
                             "fit_s": round(t.ms / 1000, 2),
                             "ms_per_char": round(tp.ms / len(data["labels"]), 3)})
    df = pd.DataFrame(rows)
    ensure_dir("results/tables")
    df.round(4).to_csv(args.out, index=False)
    print(df.drop(columns=["fit_s"]).round(3).to_string(index=False))

    best = (df[(df.split == "val") & df.constrain].sort_values("char_acc", ascending=False).iloc[0]["method"])
    for method, m in models.items():
        save_model(m, f"{cfg['paths']['models']}/ocr_{method}.joblib")
    print(f"\nmodel tốt nhất (char acc val, có ràng buộc): {best} → {cfg['paths']['models']}/ocr_{best}.joblib")
    if not cfg["ocr"]["model_path"].endswith(f"ocr_{best}.joblib"):
        print(f"⚠ ocr.model_path trong config đang là {cfg['ocr']['model_path']}")

    for split, data in (("val", val), ("tune", tune)):
        pred = preds[(best, split, True)]
        wrong = Counter((g, p) for g, p in zip(data["labels"], pred) if g != p)
        print(f"\nTop nhầm lẫn {split} ({best}, có ràng buộc) — (thật → đoán): số lần")
        for (g, p), n in wrong.most_common(8):
            print(f"  {g} → {p}: {n}")
        pd.DataFrame([{"gt": g, "pred": p, "n": n} for (g, p), n in wrong.most_common()]).to_csv(
            f"results/tables/c4_confusion_{split}.csv", index=False)
        per = pd.DataFrame({"label": data["labels"], "ok": pred == data["labels"]})
        bad = per.groupby("label")["ok"].agg(["mean", "size"]).sort_values("mean").head(6)
        print(f"  lớp yếu nhất {split}:", {k: (round(v["mean"], 2), int(v["size"])) for k, v in bad.iterrows()})


if __name__ == "__main__":
    main()
