"""Mỗi tập test có thư mục kết quả riêng, và script dừng trước khi chạy nếu ghép sai config với --split (#71)."""
import os
import sys

import pytest

from lpr.config import load_config

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import run_all  # noqa: E402
import triage_failures  # noqa: E402


def test_test_configs_only_change_results_dir():
    """Tham số thuật toán của hai lần chạy test phải trùng default.yaml."""
    base = load_config()
    dirs = {base["paths"]["results"]}
    for split, path in run_all.TEST_CONFIGS.items():
        cfg = load_config(path)
        assert cfg.pop("report_split") == split and "base" not in cfg
        dirs.add(cfg["paths"]["results"])
        cfg["paths"]["results"] = base["paths"]["results"]
        assert cfg == base
    assert len(dirs) == 3


def test_load_config_base_is_relative_and_overridable(tmp_path):
    (tmp_path / "a.yaml").write_text("x: {p: 1, q: 2}\ny: 3\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("base: a.yaml\nx: {q: 5}\n", encoding="utf-8")
    assert load_config(str(tmp_path / "b.yaml"), {"y": 4}) == {"x": {"p": 1, "q": 5}, "y": 4}


@pytest.mark.parametrize("config, split, ok", [
    ("config/default.yaml", "tune", True), ("config/default.yaml", "qual", True),
    ("config/default.yaml", "test", False), ("config/default.yaml", "test_ck", False),
    ("config/test_gk.yaml", "test", True), ("config/test_gk.yaml", "test_ck", False),
    ("config/test_gk.yaml", "tune", False),
    ("config/test_ck.yaml", "test_ck", True), ("config/test_ck.yaml", "test", False),
])
def test_run_all_checks_config_before_running(config, split, ok, monkeypatch):
    ran = []
    monkeypatch.setitem(run_all.EXPERIMENTS, "predict", lambda cfg, args: ran.append(cfg["paths"]["results"]))
    monkeypatch.setattr(sys, "argv", ["run_all.py", "--exp", "predict", "--split", split, "--config", config])
    if ok:
        run_all.main()
        assert ran == [load_config(config)["paths"]["results"]]
    else:
        with pytest.raises(SystemExit, match="chưa chạy gì"):
            run_all.main()
        assert not ran


def test_triage_refuses_default_config_on_test(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("đã chạy trước khi kiểm tra config")

    monkeypatch.setattr(triage_failures.run_all, "_chosen", fail)
    monkeypatch.setattr(sys, "argv", ["triage_failures.py"])      # mặc định --split test
    with pytest.raises(SystemExit, match="chưa chạy gì"):
        triage_failures.main()
