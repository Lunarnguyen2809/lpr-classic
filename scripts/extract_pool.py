# OWNER: SHARED
"""Trích một "pool" ảnh CCPD2019 cho cuối kỳ (train-ck + test-ck), KHÔNG lấy lại 660 ảnh cũ.

Đọc streaming file .tar.xz một lượt, chọn ảnh theo băm md5 tên file (xác định, không phụ thuộc
thứ tự trong tar) với tỉ lệ riêng từng subset, sao cho mỗi subset dư ~1.5 lần số cần. Bước chia
chính xác train-ck / test-ck làm sau bằng `build_extra.py` trên pool này.

Ví dụ:
    python scripts/extract_pool.py --archive C:/Users/chous/Downloads/CCPD2019.tar.xz \
        --out C:/Users/chous/datasets/ccpd2019_pool --exclude data/annotations.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tarfile
import time

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

# subset -> tỉ lệ chọn. Cần (train + test): base 1500+800, các nhóm khó 200+150, np 0+100.
RATES = {
    "ccpd_base": 1 / 60,      # ~200k -> ~3.3k
    "ccpd_challenge": 1 / 90,  # ~50k  -> ~550
    "ccpd_tilt": 1 / 55,      # ~30k  -> ~550
    "ccpd_fn": 1 / 38,        # ~21k  -> ~550
    "ccpd_blur": 1 / 38,      # ~20k  -> ~530
    "ccpd_db": 1 / 19,        # ~10k  -> ~530
    "ccpd_rotate": 1 / 19,    # ~10k  -> ~530
    "ccpd_weather": 1 / 19,   # ~10k  -> ~530
    "ccpd_np": 1 / 20,        # ~3k   -> ~150
}


def hash_unit(name: str) -> float:
    """Số trong [0, 1) xác định từ tên file."""
    return int(hashlib.md5(name.encode("utf-8")).hexdigest()[:12], 16) / 16 ** 12


def load_exclude(path: str | None) -> set[str]:
    if not path:
        return set()
    with open(path, encoding="utf-8") as f:
        return {r["orig_name"] for r in csv.DictReader(f) if r.get("orig_name")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", default="data/annotations.csv", help="CSV có cột orig_name cần loại")
    args = ap.parse_args()

    exclude = load_exclude(args.exclude)
    out_abs = os.path.abspath(args.out)
    os.makedirs(out_abs, exist_ok=True)
    counts = {k: 0 for k in RATES}
    seen = {k: 0 for k in RATES}
    skipped_excluded = 0
    t0 = time.time()
    with tarfile.open(args.archive, mode="r|xz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            parts = m.name.replace("\\", "/").split("/")
            sub = next((p for p in parts[:-1] if p in RATES), None)
            if sub is None:
                continue
            base = parts[-1]
            seen[sub] += 1
            if base in exclude:
                skipped_excluded += 1
                continue
            if hash_unit(base) >= RATES[sub]:
                continue
            dst_dir = os.path.join(out_abs, sub)
            os.makedirs(dst_dir, exist_ok=True)
            f = tar.extractfile(m)
            if f is None:
                continue
            with open(os.path.join(dst_dir, base), "wb") as g:
                g.write(f.read())
            counts[sub] += 1
            total = sum(counts.values())
            if total % 500 == 0:
                print(f"[{time.time() - t0:7.0f}s] đã lấy {total} ảnh: {counts}", flush=True)

    info = {"archive": os.path.abspath(args.archive), "rates": RATES, "seen": seen,
            "picked": counts, "excluded_old": skipped_excluded, "seconds": round(time.time() - t0)}
    with open(os.path.join(out_abs, "POOL_INFO.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print("Xong.", json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
