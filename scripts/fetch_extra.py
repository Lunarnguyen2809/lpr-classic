# OWNER: SHARED
"""Dựng lại ảnh data/ccpd_extra/ trên máy khác từ CCPD2019.tar.xz, theo data/annotations_extra.csv.

`build_extra.py` cần pool từ `extract_pool.py`; script này bỏ qua bước pool: đọc streaming file .tar.xz
một lượt, lấy đúng các ảnh có `orig_name` trong annotations_extra.csv và ghi vào cột `file`.
Ảnh trùng tên giữa các nhóm CCPD có cùng byte (plan/cuoi-ki.md mục 0), nên lấy bản gặp đầu tiên.

Ví dụ:
    python scripts/fetch_extra.py --archive data/raw/CCPD2019.tar.xz
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import tarfile

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--annotations", default="data/annotations_extra.csv")
    args = ap.parse_args()

    targets: dict[str, list[str]] = {}
    with open(args.annotations, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not os.path.isfile(r["file"]):
                targets.setdefault(r["orig_name"], []).append(r["file"])
    total = len(targets)
    print(f"Cần lấy {total} ảnh")
    if not total:
        return

    with tarfile.open(args.archive, mode="r|xz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            name = m.name.rsplit("/", 1)[-1]
            dests = targets.pop(name, None)
            if dests is None:
                continue
            data = tar.extractfile(m).read()
            for d in dests:
                os.makedirs(os.path.dirname(d), exist_ok=True)
                with open(d, "wb") as out:
                    out.write(data)
            done = total - len(targets)
            if done % 500 == 0:
                print(f"  {done}/{total}", flush=True)
            if not targets:
                break
    if targets:
        print(f"Thiếu {len(targets)} ảnh, ví dụ: {next(iter(targets))}", file=sys.stderr)
        sys.exit(1)
    print("Xong.")


if __name__ == "__main__":
    main()
