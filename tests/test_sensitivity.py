"""Test E11 (C6a): độ nhạy theo điều kiện ảnh, số liệu giả nên không cần dữ liệu / model."""
from __future__ import annotations

import argparse
import dataclasses
import os

import numpy as np
import pandas as pd
import pytest

from lpr.config import load_config
from test_run_all import _record, run_all


def _rotated(deg: float) -> np.ndarray:
    a = np.radians(deg)
    pts = np.array([[0, 0], [220, 0], [220, 70], [0, 70]], float)
    return (pts @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + 300).astype(np.float32)


@pytest.mark.parametrize("deg", [0, 5, -12, 30])
def test_plate_tilt_of_rotated_plate(deg):
    assert run_all.plate_tilt(_rotated(deg)) == pytest.approx(abs(deg), abs=0.01)


def test_plate_tilt_sees_vertical_shear():
    quad = np.array([[70, 0], [290, 0], [220, 70], [0, 70]], np.float32)     # cạnh ngang thẳng, cạnh dọc lệch 45°
    assert run_all.plate_tilt(quad) == pytest.approx(45, abs=0.01)


def _data(n: int = 80) -> pd.DataFrame:
    v = np.arange(n, dtype=float)
    return pd.DataFrame({"plate_w": v, "tilt_deg": v, "brightness": 1.0, "blur": np.repeat([1, 2], n // 2),
                         "r_at_1": True, "ok": np.arange(n) % 2 == 0, "plate_acc": v >= n / 2})


def test_tables_quartiles_and_difference():
    rows, diffs = run_all.sensitivity_tables(_data())
    w = [r for r in rows if r["condition"] == "plate_w" and r["metric"] == "plate_acc"]
    assert [(r["lo"], r["hi"], r["n"], r["value"]) for r in w] == [
        (0, 19, 20, 0), (20, 39, 20, 0), (40, 59, 20, 1), (60, 79, 20, 1)]
    d = {(r["condition"], r["metric"]): r for r in diffs}
    assert d["plate_w", "plate_acc"]["diff"] == 1 and d["plate_w", "plate_acc"]["differs"]
    assert d["plate_w", "ok"]["diff"] == 0 and not d["plate_w", "ok"]["differs"]


def test_tables_keep_equal_values_together():
    rows, diffs = run_all.sensitivity_tables(_data())
    n = {c: sum(r["n"] for r in rows if r["condition"] == c and r["metric"] == "ok") for c in run_all.SENS_CONDITIONS}
    assert n == dict.fromkeys(run_all.SENS_CONDITIONS, 80)                   # không mất ảnh nào
    blur = [r for r in rows if r["condition"] == "blur" and r["metric"] == "ok"]
    assert all(a["hi"] < b["lo"] for a, b in zip(blur, blur[1:]))
    assert not [r for r in diffs if r["condition"] == "brightness"]          # mọi ảnh cùng giá trị: chỉ một nhóm


def _e10_csv(tmp_path, ids) -> None:
    os.makedirs(tmp_path / "predictions", exist_ok=True)
    rows = [{"image_id": i, "config": c, "loc_ok": c != "cuoi_ky_1gt" or k > 0, "seg_ok": k % 2 == 0,
             "plate_ok": k % 3 == 0, "plate_w": 100 + k, "brightness": 50 + k, "blur": k}
            for k, i in enumerate(ids) for c in run_all.E10_CONFIGS]
    pd.DataFrame(rows).to_csv(tmp_path / "predictions" / "end_to_end.csv", index=False)


def test_exp_sensitivity_reads_e10_and_checks_split(monkeypatch, tmp_path):
    cfg = load_config("config/default.yaml")
    cfg["paths"]["results"] = str(tmp_path)
    recs = [dataclasses.replace(_record(), image_id=f"im{k}") for k in range(24)]
    monkeypatch.setattr(run_all, "load_records", lambda c, split=None: recs)
    args = argparse.Namespace(split="tune", limit=None, config="config/default.yaml")
    with pytest.raises(SystemExit, match="--exp end_to_end --split tune"):
        run_all.exp_sensitivity(cfg, args)                                    # chưa chạy E10
    _e10_csv(tmp_path, [r.image_id for r in recs[:-1]])
    with pytest.raises(SystemExit, match="split / limit"):
        run_all.exp_sensitivity(cfg, args)                                    # file của tập ảnh khác
    _e10_csv(tmp_path, [r.image_id for r in recs])
    run_all.exp_sensitivity(cfg, args)
    t = pd.read_csv(tmp_path / "tables" / "e11_sensitivity.csv")
    g = t[(t.condition == "plate_w") & (t.metric == "r_at_1")]
    assert (g["value"] * g["n"]).sum() == pytest.approx(23, abs=0.01)         # R@1 lấy từ cấu hình một giả thuyết
    for name in ("width", "tilt", "brightness", "blur"):
        assert (tmp_path / "figures" / f"e11_sens_{name}.png").stat().st_size > 0
