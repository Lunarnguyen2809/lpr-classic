# Thông tin bài lớn – Nhóm 5

**Mã nguồn (GitHub, public): https://github.com/Lunarnguyen2809/lpr-classic**

- Môn học: MAT3562E – Thị giác máy tính, học kỳ 1 năm học 2026–2027, giảng viên TS. Cao Văn Chung
- Đề tài: Dự án 9 – Phát hiện biển số xe và tách ký tự bằng xử lý ảnh cổ điển (không dùng học sâu)
- Nhóm trưởng nộp bài: Nguyễn Ngọc Bích

## 1. Thành viên và phần việc

| Họ tên | MSSV | Vai trò | GitHub |
|---|---|---|---|
| Nguyễn Ngọc Bích | 24001977 | Trưởng nhóm | Lunarnguyen2809 |
| Bùi Thuỳ Châu Anh | 24001963 | Thành viên | synaamin |

**Nguyễn Ngọc Bích**
- Phân tích hệ màu, nhị phân hóa, tách ký tự (`color_analysis.py`, `binarize.py`, `segment.py`).
- Khung chạy thí nghiệm `run_all.py`; thí nghiệm E0, E1, E5, E6; công cụ gán nhãn ký tự `label_chars.py`.
- Báo cáo và slide phần hệ màu, nhị phân hóa, tách ký tự, E8 và kết luận chung.

**Bùi Thuỳ Châu Anh**
- Tiền xử lý, định vị biển (cạnh + hình thái học, HOG + SVM), nắn phối cảnh, trực quan hóa (`preprocess.py`, `localize/`, `rectify.py`, `visualize.py`).
- Các độ đo đánh giá (`evaluate.py`).
- Thí nghiệm E2, E3, E4, E7, E8; huấn luyện SVM; phân tích lỗi theo bước; đo recall ứng viên.
- Dựng bộ ảnh biển số VN; notebook demo pipeline.
- Báo cáo và slide phần tiền xử lý, định vị, nắn, thời gian chạy, phân tích lỗi; chuyển báo cáo sang mẫu HUS và ghép bản chung.

**Cùng làm:** đặc tả thiết kế (`SPEC.md`), khung chung của thư viện, chuẩn bị dữ liệu CCPD, gán tay hộp ký tự cho 30 biển test (mỗi người 15 biển).

## 2. Pipeline

tiền xử lý → sinh ứng viên bằng cạnh Sobel và hình thái học → lọc theo hình học, xếp hạng lại bằng HOG + SVM → nắn phối cảnh về 220×70 → nhị phân hóa (Otsu, adaptive) → tách ký tự (CCA, projection).

## 3. Dữ liệu

Ảnh không nằm trong GitHub và không nằm trong file zip (xem mục 7 của README về quyền riêng tư).

- **Link tải dữ liệu đã dựng sẵn (Google Drive, mở được với tài khoản tên miền HUS):**
  https://drive.google.com/drive/folders/1Q_r_Qvm2wihl9WBUzz9FJ--pU7qtjkrd?usp=drive_link
  Tải thư mục `data/` và chép vào thư mục gốc repo (gộp với `data/` có sẵn). Sau khi chép cần có:
  - `data/ccpd_subset/{base,tilt,blur,db,challenge}/`: 660 ảnh CCPD đã lấy mẫu
  - `data/vn_custom/images/`: ảnh biển số Việt Nam cho E8
- Các file nhãn (CSV) đã có sẵn trong repo: `data/annotations.csv` (660 ảnh CCPD), `data/splits.csv` (tune 198 / test 462 / qual 139 ảnh VN), `data/char_labels/char_boxes.csv` (hộp ký tự gán tay, 30 biển), `data/vn_custom/annotations.csv`.
- **Dựng lại từ nguồn gốc** (không bắt buộc nếu đã tải Drive):
  - CCPD2019: https://github.com/detectRecog/CCPD
  - Ảnh VN: https://www.kaggle.com/datasets/tanhphp/vietnamese-license-plates và https://www.kaggle.com/datasets/duydieunguyen/licenseplates
  ```bash
  python scripts/download_data.py --source gdrive --out data/raw
  python scripts/build_subset.py --raw data/raw --out data/ccpd_subset --annotations data/annotations.csv
  python scripts/make_splits.py --annotations data/annotations.csv --vn data/vn_custom/annotations.csv --out data/splits.csv
  ```

## 4. Cấu trúc thư mục

```
lpr-classic/
├── README.md, SPEC.md, notes.md, requirements.txt, pyproject.toml
├── config/            # default.yaml: toàn bộ tham số pipeline và đường dẫn
├── data/              # nhãn CSV (có trên GitHub); ảnh tải từ Drive
├── src/lpr/           # thư viện chính
│   ├── preprocess.py, color_analysis.py, rectify.py, binarize.py, segment.py
│   ├── localize/      # edge.py (sinh và lọc ứng viên), hog_svm.py (chấm lại bằng SVM)
│   ├── evaluate.py    # IoU, P/R/F1, độ đo tách ký tự
│   └── visualize.py, data/, types.py, config.py, io_utils.py
├── scripts/           # tải và chuẩn bị dữ liệu, công cụ gán nhãn
├── experiments/       # run_all.py (E0–E8), train_hog_svm.py, triage_failures.py
├── notebooks/         # 02_pipeline_demo.ipynb: demo pipeline + kết quả E0–E8
├── tests/             # pytest
├── report/, slides/   # mã LaTeX báo cáo và slide
├── models/            # svm.joblib (sinh ra khi huấn luyện)
└── results/           # tables/, figures/, predictions/ (sinh ra khi chạy)
```

## 5. Cài đặt và mở notebook

Python 3.10 trở lên, chạy từ thư mục gốc repo.

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pip install jupyter
pytest -q
jupyter notebook notebooks/02_pipeline_demo.ipynb
```

Notebook đã lưu sẵn output nên mở xem được ngay. Phần "Kết quả E0–E8" chỉ đọc các file CSV trong `results/tables/` (do `run_all.py` sinh), không chạy lại thí nghiệm nặng. Phần demo từng bước cần `data/ccpd_subset/` và `models/svm.joblib`.

## 6. Kịch bản thí nghiệm E0–E8

Tham số đọc từ `config/default.yaml`; mọi lựa chọn phương pháp chọn trên tập tune, tập test chỉ dùng để báo cáo.

```bash
python experiments/train_hog_svm.py                      # huấn luyện SVM trên tune -> models/svm.joblib
python experiments/run_all.py --list                     # xem danh sách thí nghiệm
python experiments/run_all.py --exp all --split test     # chạy toàn bộ E0–E8
python experiments/run_all.py --exp <tên> [--split tune] [--limit N]   # chạy riêng một thí nghiệm
python experiments/triage_failures.py                    # phân tích lỗi theo bước (cần kết quả E0)
```

| Mã | `--exp` | Làm gì | File kết quả (`results/`) | Bảng/hình trong báo cáo |
|---|---|---|---|---|
| E0 | `predict` | Chạy toàn pipeline trên từng ảnh test, ghi dự đoán | `predictions/localization.csv`, `predictions/segmentation.csv` | không có bảng riêng; là nguồn chung của E3–E6 và phân tích lỗi (Bảng tab:triage, tab:cross, mục phân tích lỗi chương 4) |
| E1 | `color` | Độ tách biển/nền của 7 kênh màu (xám, H, S, V, L, a, b) trên tune | `tables/e1_color.csv`, `figures/e1_hist.png` | Bảng tab:e1, Hình fig:e1 |
| E2 | `filters` | So sánh bộ lọc nhiễu none, gaussian, median, bilateral | `tables/e2_filters.csv` | Bảng tab:e2 |
| E3 | `localization` | Định vị: heuristic cạnh (`edge`) và HOG + SVM (`edge_svm`) | `tables/e3_localization.csv` | Bảng tab:e3, Hình fig:e3 |
| E4 | `rectify` | Cắt theo bbox và nắn theo 4 góc | `tables/e4_rectify.csv` | Bảng tab:e4, tab:e4sub |
| E5 | `binarize` | Nhị phân hóa Otsu và adaptive | `tables/e5_binarize.csv` | Bảng tab:e5, Hình fig:e5 |
| E6 | `segmentation` | Tách ký tự CCA và projection | `tables/e6_segmentation.csv` | Bảng tab:e6, tab:charprf, Hình fig:e6 |
| E7 | `runtime` | Thời gian từng bước (ms/ảnh) | `tables/e7_runtime.csv` | Bảng tab:e7 |
| E8 | `vn_qualitative` | Ảnh biển số VN, đánh giá định tính | `figures/vn/*.png`, `tables/e8_vn.csv` | mục E8: 3 hình fig:e8-ok, fig:e8-two, fig:e8-loc (không có bảng số) |

Thí nghiệm sau tự đọc lựa chọn tốt nhất của thí nghiệm trước (E3 dùng bộ lọc E2 chọn; E0, E4, E7, E8 dùng bộ lọc và phương pháp định vị mà E2, E3 chọn; E5, E6 đọc kết quả của E0).

## 7. Danh sách file nộp

1. `<tên>_5_report.pdf`: báo cáo
2. `<tên>_5_slides.pdf`: slide
3. `<tên>_5_source.zip`: mã nguồn (không gồm `data/`, `models/`, `results/`)
4. `<tên>_5_ketqua.txt`: bảng kết quả E0–E8 dạng văn bản
5. `<tên>_5_thongtin.md`: file này
6. `<tên>_5_pipeline_demo.ipynb`: notebook demo đã chạy
