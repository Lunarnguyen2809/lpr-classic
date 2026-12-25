# OWNER: SHARED
"""Chia pool CCPD (từ extract_pool.py) thành train-ck và test-ck cho cuối kỳ (plan/cuoi-ki.md mục 0).

CCPD2019 có ảnh trùng giữa các nhóm khó (cùng tên file, cùng byte ở 2–5 thư mục). Vì vậy:
  1. gộp theo tên file, mỗi ảnh mang một tập nhãn nhóm (multi-label);
  2. chia theo ảnh duy nhất, không ảnh nào ở cả hai tập;
  3. chọn test-ck trước, nhóm hiếm nhất trước, đủ `--test-per-group` ảnh mỗi nhóm khó
     (một ảnh có nhãn blur|challenge được đếm ở cả hai nhóm), rồi base, rồi np;
  4. phần còn lại cho train-ck theo cùng quy tắc, rồi bù cho đủ `--train-total`.
Thứ tự trong mỗi nhóm theo băm md5 (tên file + muối của tập), nên chạy lại ra cùng kết quả.
CCPD2019 có vài file .jpg không phải ảnh (metadata macOS, vd. ccpd_np/5830.jpg): file np như vậy được thay bằng
ảnh np kế tiếp theo cùng thứ tự và giữ nguyên image_id, nên các ảnh khác không đổi mã.

Ví dụ:
    python scripts/build_extra.py --pool C:/Users/chous/datasets/ccpd2019_pool
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys

from lpr.data.ccpd import parse_ccpd_filename
from lpr.io_utils import ensure_dir, write_csv

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HARD = ["challenge", "tilt", "fn", "blur", "db", "rotate", "weather"]
COLUMNS = ["image_id", "source", "subset", "tags", "file", "orig_name", "x1", "y1", "x2", "y2",
           "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y",
           "text", "n_lines", "area", "tilt_h", "tilt_v", "brightness", "blur"]


def _key(name: str, salt: str) -> str:
    return hashlib.md5(f"{salt}:{name}".encode("utf-8")).hexdigest()


def group_pool(listing: dict[str, list[str]]) -> dict[str, frozenset[str]]:
    """listing: nhóm (không tiền tố ccpd_) -> danh sách tên file. Output: tên file -> tập nhóm."""
    tags: dict[str, set[str]] = {}
    for group, names in listing.items():
        for n in names:
            tags.setdefault(n, set()).add(group)
    return {n: frozenset(t) for n, t in tags.items()}


def _fill(tags: dict[str, frozenset[str]], free: set[str], group: str, quota: int,
          chosen: set[str], salt: str) -> None:
    """Thêm ảnh có nhãn `group` (lấy từ `free`) vào `chosen` cho đến khi `chosen` có `quota` ảnh nhãn đó."""
    have = sum(1 for n in chosen if group in tags[n])
    if have >= quota:
        return
    cands = sorted((n for n in free if group in tags[n]), key=lambda n: _key(n, salt))
    for n in cands[: quota - have]:
        chosen.add(n)
        free.discard(n)


def select_splits(tags: dict[str, frozenset[str]], test_per_group: int, test_base: int, test_np: int,
                  train_per_group: int, train_base: int, train_total: int) -> dict[str, str]:
    """Output: tên file -> "test_ck" | "train_ck". Ảnh không được chọn thì không có trong dict.

    Ảnh base chỉ lấy khi nhãn đúng là {base}; ảnh np không vào train.
    """
    free = set(tags)
    order = sorted(HARD, key=lambda g: sum(1 for t in tags.values() if g in t))
    test: set[str] = set()
    for g in order:
        _fill(tags, free, g, test_per_group, test, "test")
    pure_base = {n for n in free if tags[n] == {"base"}}
    _fill(tags, pure_base, "base", test_base, test, "test")
    free -= test
    _fill(tags, free, "np", test_np, test, "test")

    train: set[str] = set()
    free -= {n for n in free if "np" in tags[n]}
    for g in order:
        _fill(tags, free, g, train_per_group, train, "train")
    pure_base = {n for n in free if tags[n] == {"base"}}
    _fill(tags, pure_base, "base", train_base, train, "train")
    free -= train
    rest = sorted((n for n in free if tags[n] & set(HARD)), key=lambda n: _key(n, "train"))
    train.update(rest[: max(0, train_total - len(train))])

    assert not (test & train)
    return {**{n: "test_ck" for n in test}, **{n: "train_ck" for n in train}}


def is_jpeg(path: str) -> bool:
    """File có chữ ký JPEG (FF D8 FF) hay không."""
    with open(path, "rb") as f:
        return f.read(3) == b"\xff\xd8\xff"


def replace_junk_np(split: dict[str, str], tags: dict[str, frozenset[str]], junk: set[str]) -> dict[str, str]:
    """Output: tên file np hỏng đã được chọn -> ảnh np chưa dùng, kế tiếp theo thứ tự chọn của test-ck."""
    bad = sorted((n for n in split if n in junk), key=lambda n: _key(n, "test"))
    spare = sorted((n for n, t in tags.items() if "np" in t and n not in split and n not in junk),
                   key=lambda n: _key(n, "test"))
    if any("np" not in tags[n] for n in bad) or len(spare) < len(bad):
        raise ValueError(f"không thay được file hỏng: {bad}")
    return dict(zip(bad, spare))


def primary_group(t: frozenset[str], order: list[str]) -> str:
    """Nhóm chính để đặt thư mục và image_id: nhóm hiếm nhất trong tập nhãn."""
    for g in order:
        if g in t:
            return g
    return sorted(t)[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--exclude", default="data/annotations.csv")
    ap.add_argument("--out", default="data/ccpd_extra")
    ap.add_argument("--annotations", default="data/annotations_extra.csv")
    ap.add_argument("--splits", default="data/splits_extra.csv")
    ap.add_argument("--test-per-group", type=int, default=185)
    ap.add_argument("--test-base", type=int, default=800)
    ap.add_argument("--test-np", type=int, default=150)
    ap.add_argument("--train-per-group", type=int, default=190)
    ap.add_argument("--train-base", type=int, default=1500)
    ap.add_argument("--train-total", type=int, default=3000)
    ap.add_argument("--force", action="store_true", help="xoá --out cũ trước khi dựng")
    args = ap.parse_args()

    import csv
    with open(args.exclude, encoding="utf-8") as f:
        old = {r["orig_name"] for r in csv.DictReader(f) if r.get("orig_name")}

    listing: dict[str, list[str]] = {}
    for d in sorted(os.listdir(args.pool)):
        p = os.path.join(args.pool, d)
        if os.path.isdir(p) and d.startswith("ccpd_"):
            listing[d[len("ccpd_"):]] = [n for n in os.listdir(p) if n.lower().endswith(".jpg") and n not in old]
    tags = group_pool(listing)

    # Ảnh có biển nhưng chuỗi không hợp lệ (ký tự "O") bị loại; np không có nhãn biển.
    parsed: dict[str, dict | None] = {}
    for n, t in list(tags.items()):
        if "np" in t:
            parsed[n] = None
            continue
        try:
            info = parse_ccpd_filename(n)
        except ValueError:
            info = None
        if info is None or info["text"] is None:
            del tags[n]
            continue
        parsed[n] = info

    split = select_splits(tags, args.test_per_group, args.test_base, args.test_np,
                          args.train_per_group, args.train_base, args.train_total)
    junk = {n for g, names in listing.items() for n in names if not is_jpeg(os.path.join(args.pool, f"ccpd_{g}", n))}
    swap = replace_junk_np(split, tags, junk)
    if swap:
        print(f"thay file không phải ảnh: {swap}")

    if os.path.isdir(args.out):
        if not args.force:
            sys.exit(f"{args.out} đã có, thêm --force để dựng lại")
        shutil.rmtree(args.out)
    order = sorted(HARD, key=lambda g: sum(1 for t in tags.values() if g in t)) + ["np", "base"]
    rows, srows = [], []
    counters: dict[tuple[str, str], int] = {}
    for n in sorted(split, key=lambda n: (split[n], _key(n, "id"))):
        sp, t = split[n], tags[n]
        g = primary_group(t, order)
        i = counters.get((sp, g), 0)
        counters[(sp, g)] = i + 1
        image_id = f"ck{'te' if sp == 'test_ck' else 'tr'}_{g}_{i:04d}"
        src_dir = os.path.join(args.pool, f"ccpd_{g}")
        dst = os.path.join(ensure_dir(os.path.join(args.out, sp, g)), f"{image_id}.jpg")
        shutil.copy2(os.path.join(src_dir, swap.get(n, n)), dst)
        row = {"image_id": image_id, "source": "ccpd", "subset": g, "tags": "|".join(sorted(t)),
               "file": os.path.relpath(dst).replace("\\", "/"), "orig_name": swap.get(n, n), "n_lines": 1}
        info = parsed[n]
        if info is not None:
            q = info["quad"].astype(int)
            x1, y1, x2, y2 = info["bbox"]
            row.update({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "tl_x": q[0, 0], "tl_y": q[0, 1], "tr_x": q[1, 0], "tr_y": q[1, 1],
                        "br_x": q[2, 0], "br_y": q[2, 1], "bl_x": q[3, 0], "bl_y": q[3, 1],
                        "text": info["text"],
                        **{k: info[k] for k in ("area", "tilt_h", "tilt_v", "brightness", "blur")}})
        else:
            row["n_lines"] = 0
        rows.append({c: row.get(c, "") for c in COLUMNS})
        srows.append({"image_id": image_id, "split": sp})
    write_csv(rows, args.annotations)
    write_csv(srows, args.splits)

    for sp in ("train_ck", "test_ck"):
        names = [n for n in split if split[n] == sp]
        per = {g: sum(1 for n in names if g in tags[n]) for g in HARD + ["base", "np"]}
        print(f"{sp}: {len(names)} ảnh, theo nhãn {per}")


if __name__ == "__main__":
    main()
