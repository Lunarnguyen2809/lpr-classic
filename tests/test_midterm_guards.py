"""check_ruler / regrade_midterm phải dừng trước khi chạy ảnh nếu thiếu dự đoán giữa kỳ (góp ý ở PR #63)."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import check_ruler  # noqa: E402
import regrade_midterm  # noqa: E402


def _no_images(*args, **kwargs):
    raise AssertionError("đã đọc danh sách ảnh trước khi kiểm tra file giữa kỳ")


@pytest.mark.parametrize("module, argv", [(check_ruler, ["x", "--final"]), (regrade_midterm, ["x"])])
def test_stops_before_images_when_midterm_files_missing(module, argv, tmp_path, monkeypatch):
    monkeypatch.setattr(module, "load_config", lambda *a: {"paths": {"results": str(tmp_path)}})
    monkeypatch.setattr(module, "load_records", _no_images)
    if hasattr(module, "load_models"):
        monkeypatch.setattr(module, "load_models", _no_images)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="thiếu"):
        module.main()


def test_load_midterm_reports_missing_column(tmp_path):
    (tmp_path / "predictions_gk").mkdir()
    pd.DataFrame({"image_id": ["a"]}).to_csv(tmp_path / "predictions_gk" / "segmentation.csv", index=False)
    with pytest.raises(SystemExit, match="n_boxes"):
        check_ruler.load_midterm({"paths": {"results": str(tmp_path)}})
