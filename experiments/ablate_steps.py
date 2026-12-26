"""Sửa lần lượt từng khâu từ giữa kỳ đến cuối kỳ, đếm số biển đọc đúng trọn vẹn. Chỉ dùng tune.

Mỗi dòng đổi thêm đúng một khâu so với dòng trên; OCR (kNN) giữ nguyên. Dòng đầu, dòng áp chót và dòng cuối là ba
cấu hình của E10. Mức tăng của mỗi khâu phụ thuộc thứ tự sửa, nên không đọc như đóng góp độc lập của khâu đó.

Ví dụ:
    python experiments/ablate_steps.py        # ~2 phút, ghi results/tables/steps_tune.csv
"""
from __future__ import annotations

import os
import sys

import pandas as pd

from lpr.config import load_config
from lpr.data.dataset import load_records
from lpr.evaluate import bootstrap_ci
from lpr.io_utils import read_image, write_csv
from lpr.pipeline import load_models, run_pipeline

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

# tên → tham số run_pipeline; quad_method None = chọn giả thuyết theo config
STEPS = {"giua_ky": dict(localizer="edge_svm", quad_method="approxpoly", segmenter="cca"),
         "+dinh_vi": dict(localizer="ranked", quad_method="approxpoly", segmenter="cca"),
         "+nan": dict(localizer="ranked", quad_method="lines", segmenter="cca"),
         "+khuon": dict(localizer="ranked", quad_method="lines", segmenter="template"),
         "+gia_thuyet": dict(localizer="ranked", quad_method=None, segmenter="template")}


def main() -> None:
    cfg = load_config("config/default.yaml")
    recs = load_records(cfg, split="tune")
    ok = {name: [] for name in STEPS}
    for r in recs:
        img = read_image(r.path)
        for name, kw in STEPS.items():
            ok[name].append(run_pipeline(img, cfg, load_models(cfg, kw["localizer"]), **kw)["text"] == r.text)
    table = []
    for name, v in ok.items():
        acc, lo, hi = bootstrap_ci(pd.Series(v).astype(float))
        table.append({"step": name, "n": len(v), "n_plate_ok": sum(v), "plate_acc": round(acc, 4),
                      "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
    write_csv(table, os.path.join(cfg["paths"]["results"], "tables", "steps_tune.csv"))
    print(pd.DataFrame(table).to_string(index=False))


if __name__ == "__main__":
    main()
