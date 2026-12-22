"""Đọc biển số cho cả thư mục ảnh hoặc một split, ghi log CSV + JSONL (cuối kỳ C5d, issue #50).

Mỗi ảnh chạy `lpr.pipeline.run_pipeline` (cùng pipeline với giao diện Gradio). Log mỗi ảnh: trạng thái,
chuỗi đọc được, độ tin cậy, điểm định vị, bbox, quad, thời gian từng khâu. Nếu ảnh có nhãn (chạy theo
--split) thì thêm cột đúng/sai.

Ví dụ (từ gốc repo):
    PYTHONPATH=src python experiments/batch_read.py --dir path/to/images --out results/batch/demo
    PYTHONPATH=src python experiments/batch_read.py --split tune --out results/batch/tune
Không dùng --split test / test_ck để chỉnh tham số: số test chỉ chạy một lần ở Mốc 3 (plan/cuoi-ki.md).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from lpr.config import load_config
from lpr.evaluate import bootstrap_ci, char_accuracy, iou, plate_correct
from lpr.io_utils import ensure_dir, read_image, write_csv
from lpr.pipeline import load_models, run_pipeline, to_log

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
_STATE: dict = {}


def _init(config: str, localizer: str, ocr: str | None) -> None:
    cfg = load_config(config)
    _STATE.update(cfg=cfg, models=load_models(cfg, localizer, ocr), localizer=localizer)


def _one(job: dict) -> dict:
    """Chạy một ảnh. job = {image_id, path, (tùy chọn) subset, text, bbox}. Output: dòng log phẳng."""
    cfg, models = _STATE["cfg"], _STATE["models"]
    try:
        img = read_image(job["path"])
    except Exception as e:  # ảnh hỏng không làm dừng cả lô; có nhãn thì tính là sai (không bỏ khỏi mẫu số)
        row = {"image_id": job["image_id"], "file": job["path"], "status": "error", "error": str(e)}
        if job.get("text"):
            row.update(gt_text=job["text"], loc_ok=False, plate_ok=False, char_acc=0.0, accepted_ok=False)
        return row
    res = run_pipeline(img, cfg, models, localizer=_STATE["localizer"])
    log = to_log(res, {"localizer": _STATE["localizer"]})
    row = {"image_id": job["image_id"], "file": job["path"], "subset": job.get("subset", ""),
           "status": log["status"], "text": log["text"] or "", "confidence": log["confidence"],
           "loc_score": log["loc_score"], "n_candidates": log["n_candidates"],
           "bbox": json.dumps(log["bbox"]), "quad": json.dumps(log["quad"]),
           **{f"ms_{k}": v for k, v in log["ms"].items()}, "ms_total": log["ms_total"],
           "char_probs": json.dumps(log["char_probs"]),
           "hyp_candidate": (log["hypothesis"] or {}).get("candidate_rank"),
           "hyp_quad": (log["hypothesis"] or {}).get("quad_method"),
           "n_hypotheses": (log["hypothesis"] or {}).get("n_hypotheses", 0)}
    if job.get("text"):
        gt = job["text"]
        row["gt_text"] = gt
        row["loc_ok"] = bool(res["bbox"] is not None and iou(res["bbox"], job["bbox"]) >= cfg["evaluate"]["iou_threshold"])
        row["plate_ok"] = plate_correct(res["text"], gt)
        row["char_acc"] = round(char_accuracy(res["text"], gt), 4)
        row["accepted_ok"] = row["plate_ok"] and log["status"] == "ok"
    return row


def _jobs(cfg: dict, args: argparse.Namespace) -> list[dict]:
    if args.dir:
        names = sorted(n for n in os.listdir(args.dir) if n.lower().endswith(IMAGE_EXTS))
        return [{"image_id": os.path.splitext(n)[0], "path": os.path.join(args.dir, n)} for n in names][: args.limit]
    from lpr.data.dataset import load_records
    recs = load_records(cfg, args.split)[: args.limit]
    return [{"image_id": r.image_id, "path": r.path, "subset": r.subset, "text": r.text, "bbox": r.bbox}
            for r in recs]


def summarize(rows: list[dict]) -> dict:
    """Tóm tắt lô: số ảnh theo trạng thái; nếu có nhãn thì plate acc (+CI), char acc, tỉ lệ đúng trên ảnh nhận."""
    out = {"n": len(rows), "status": {}}
    for r in rows:
        out["status"][r["status"]] = out["status"].get(r["status"], 0) + 1
    lab = [r for r in rows if "plate_ok" in r]
    if lab:
        m, lo, hi = bootstrap_ci([float(r["plate_ok"]) for r in lab])
        acc = [r for r in lab if r["status"] == "ok"]
        out.update(plate_acc=round(m, 4), plate_acc_ci=[round(lo, 4), round(hi, 4)],
                   char_acc=round(sum(r["char_acc"] for r in lab) / len(lab), 4),
                   loc_acc=round(sum(r["loc_ok"] for r in lab) / len(lab), 4),
                   accept_rate=round(len(acc) / len(lab), 4),
                   acc_on_accepted=round(sum(r["plate_ok"] for r in acc) / len(acc), 4) if acc else None)
    ms = [r["ms_total"] for r in rows if "ms_total" in r]
    if ms:
        out["ms_mean"] = round(sum(ms) / len(ms), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dir", help="thư mục ảnh (không cần nhãn)")
    src.add_argument("--split", choices=["tune", "test", "train_ck", "test_ck"], help="split có nhãn")
    ap.add_argument("--out", required=True, help="tiền tố file ra: <out>.csv, <out>.jsonl, <out>_summary.json")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--localizer", default="ranked", choices=["ranked", "edge_svm", "edge"])
    ap.add_argument("--ocr", default=None, help="knn | template (mặc định ocr.method trong config)")
    ap.add_argument("--limit", type=int, default=None)
    # mỗi tiến trình nạp ranker RBF (~42 MB) + kNN OCR (~109 MB): 20 tiến trình hết RAM trên máy 22 nhân
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()

    cfg = load_config(args.config)
    load_models(cfg, args.localizer, args.ocr)   # báo thiếu model ngay, trước khi mở tiến trình con
    jobs = _jobs(cfg, args)
    if not jobs:
        raise SystemExit("không có ảnh nào")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(args.config, args.localizer, args.ocr)) as ex:
        rows = list(ex.map(_one, jobs, chunksize=4))
    ensure_dir(os.path.dirname(os.path.abspath(args.out)))
    write_csv(rows, f"{args.out}.csv")
    with open(f"{args.out}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = summarize(rows)
    with open(f"{args.out}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=2)
    print(json.dumps(summ, ensure_ascii=False))
    print(f"đã ghi {args.out}.csv / .jsonl / _summary.json")


if __name__ == "__main__":
    main()
