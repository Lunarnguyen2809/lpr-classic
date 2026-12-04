# Thông tin bài lớn – Nhóm 5

**Mã nguồn (GitHub, public): https://github.com/Lunarnguyen2809/lpr-classic**

- Môn học: MAT3562E – Thị giác máy tính, học kỳ 1 năm học 2026–2027, giảng viên TS. Cao Văn Chung
- Đề tài: Dự án 9 – Phát hiện biển số xe và tách ký tự bằng xử lý ảnh cổ điển (không dùng học sâu)

Tài liệu này gồm thông tin nhóm (mục 1–4) và hướng dẫn chạy lại để thầy kiểm tra chương trình (mục 5–10). Nếu chỉ cần chạy nhanh: làm lần lượt các bước 0 → 5 của mục 5; đối chiếu kết quả với mục 7.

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

Ảnh không nằm trong GitHub và không nằm trong file zip (xem mục 7 của README về quyền riêng tư). Zip và GitHub chỉ có file nhãn CSV.

- **Link tải dữ liệu đã dựng sẵn (Google Drive, mở được với tài khoản tên miền HUS):**
  https://drive.google.com/drive/folders/1Q_r_Qvm2wihl9WBUzz9FJ--pU7qtjkrd?usp=drive_link
  Tải thư mục `data/` và chép vào thư mục gốc repo (gộp với `data/` có sẵn). Sau khi chép cần có:
  - `data/ccpd_subset/{base,tilt,blur,db,challenge}/`: 660 ảnh CCPD đã lấy mẫu (base 500; tilt, blur, db, challenge mỗi nhóm 40)
  - `data/vn_custom/images/`: 139 ảnh biển số Việt Nam cho E8
- Các file nhãn (CSV) đã có sẵn trong repo và trong zip: `data/annotations.csv` (660 ảnh CCPD), `data/splits.csv` (tune 198 / test 462 / qual 139 ảnh VN), `data/char_labels/char_boxes.csv` (hộp ký tự gán tay, 30 biển), `data/vn_custom/annotations.csv` (hộp biển 139 ảnh VN: 44 biển một dòng, 95 biển hai dòng).
- **Nếu thầy không mở được link Drive** (chỉ tài khoản HUS mở được, hoặc Drive hết lượt tải): ảnh CCPD dựng lại được từ nguồn gốc theo lệnh dưới; các bước E0–E7 chỉ cần ảnh CCPD. Ảnh VN (chỉ dùng cho E8, đánh giá định tính, không ảnh hưởng E0–E7) khó dựng lại đúng từng ảnh; khi đó có thể bỏ E8 hoặc liên hệ nhóm.
- **Dựng lại từ nguồn gốc** (không bắt buộc nếu đã tải Drive):
  - CCPD2019: https://github.com/detectRecog/CCPD
  - Ảnh VN: https://www.kaggle.com/datasets/tanhphp/vietnamese-license-plates và https://www.kaggle.com/datasets/duydieunguyen/licenseplates
  ```bash
  python scripts/download_data.py --source gdrive --out data/raw
  python scripts/build_subset.py --raw data/raw --out data/ccpd_subset --annotations data/annotations.csv
  python scripts/make_splits.py --annotations data/annotations.csv --vn data/vn_custom/annotations.csv --out data/splits.csv
  ```
  Nếu `download_data.py` báo hết lượt tải Google Drive (thoát mã 2): tải tay `CCPD2019.tar.xz` từ repo CCPD rồi chạy `python scripts/download_data.py --source local --archive <đường dẫn>/CCPD2019.tar.xz --out data/raw`. `build_subset.py` lấy mẫu với seed 42 và đổi tên ảnh thành `<nhóm>_<số thứ tự>.jpg`.
  Lưu ý: lệnh `build_subset.py` và `make_splits.py` ghi đè `data/annotations.csv`, `data/splits.csv`; nếu muốn giữ nguyên nhãn đã nộp thì chỉ cần bước tải rồi chép ảnh, hoặc dùng Drive.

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
├── report/, slides/   # mã LaTeX báo cáo và slide (không có trong zip)
├── models/            # svm.joblib (sinh ra khi huấn luyện)
└── results/           # tables/, figures/, predictions/, failures/ (sinh ra khi chạy)
```

## 5. Hướng dẫn chạy lại

### A. Yêu cầu môi trường

- Python 3.10 trở lên. Nhóm đã chạy trên Windows 11 với Python 3.13 (numpy 2.5, opencv-python 5.0, scikit-learn 1.9, pandas 3.1). Linux/macOS chưa thử nhưng mã không có phần phụ thuộc hệ điều hành (đường dẫn dùng `os.path`).
- Không cần GPU. Mọi lệnh chạy từ **thư mục gốc repo** (nơi có `config/`, `src/`, `data/`).
- Thời gian tham khảo trên máy nhóm (CPU 8 luồng): `pytest` ~6 giây; huấn luyện SVM ~1,5 phút (gồm đánh giá trên test); toàn bộ E0–E7 ~12 phút; chi tiết từng bước ở bước 5.
- Thư viện cần: xem `requirements.txt` (opencv-python, numpy, scikit-image, scikit-learn, pandas, matplotlib, pyyaml, joblib, tqdm, pytest, ...). Riêng Jupyter cài thêm (bước 6).

### B. Các bước

**Bước 0. Cài đặt**

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```
Nếu PowerShell chặn script kích hoạt: chạy `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` rồi kích hoạt lại; hoặc bỏ qua kích hoạt và gọi `.\.venv\Scripts\python.exe` thay cho `python`.

Linux/macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```
Kiểm tra: `python -c "import lpr, cv2; print('ok')"` in `ok`. Windows nên đặt thêm (tránh lỗi in tiếng Việt, xem mục 8): `$env:PYTHONIOENCODING = "utf-8"`; Linux/macOS thường không cần.

**Bước 1. Giải nén zip**

Zip `<tên>_5_source.zip` chỉ có mã nguồn và nhãn CSV, không có ảnh (`data/ccpd_subset/`, `data/vn_custom/images/`), `models/`, `results/`. Giải nén ra một thư mục, đứng trong thư mục `lpr-classic` bên trong zip.

Windows (PowerShell):
```powershell
Expand-Archive <tên>_5_source.zip -DestinationPath .
cd lpr-classic
```
Linux/macOS:
```bash
unzip <tên>_5_source.zip && cd lpr-classic
```
Kiểm tra: thấy `config/default.yaml`, `src/lpr/`, `experiments/run_all.py`, `data/annotations.csv`. Thư mục `data/ccpd_subset/` chưa có là bình thường (bước 2). Sau đó làm bước 0.

**Bước 2. Lấy dữ liệu ảnh**

Tải thư mục `data/` từ link Drive ở mục 3, chép vào thư mục gốc repo, gộp với `data/` có sẵn (không xóa các file CSV). Nếu không mở được Drive thì dựng lại theo lệnh ở mục 3.

Kiểm tra bằng đếm ảnh (cùng lệnh cho cả hai hệ điều hành):
```
python -c "import pandas as pd, os; a = pd.read_csv('data/annotations.csv'); print(a.subset.value_counts().to_dict(), 'thiếu:', sum(not os.path.isfile(f) for f in a.file))"
```
Kết quả đúng: `{'base': 500, 'tilt': 40, 'blur': 40, 'db': 40, 'challenge': 40} thiếu: 0` (tổng 660 ảnh). Đếm tay: Windows `(Get-ChildItem data\ccpd_subset\base -File).Count` (kỳ vọng 500); Linux/macOS `ls data/ccpd_subset/base | wc -l`.

Ảnh VN (chỉ cần cho E8): `data/vn_custom/images/` phải có 139 ảnh `vn_*.jpg`:
```
python -c "import pandas as pd, os; v = pd.read_csv('data/vn_custom/annotations.csv'); print(len(v), 'thiếu:', sum(not os.path.isfile(f) for f in v.file))"
```
Kết quả đúng: `139 thiếu: 0`. Nếu `thiếu` lớn: chưa có ảnh VN, E8 sẽ lỗi (mục 8); E0–E7 vẫn chạy được.

**Bước 3. Chạy test tự động (pytest)**

```
python -m pytest -q
python experiments/run_all.py --list
```
Kết quả đúng: dòng cuối `215 passed in ~6s` (nếu README ghi số khác thì lấy số này; không có test thất bại hay lỗi). Lệnh `--list` in 9 dòng E0–E8 (`E0  predict`, ..., `E8  vn_qualitative`).

**Bước 4. Huấn luyện SVM (tạo `models/svm.joblib`)**

```
python experiments/train_hog_svm.py
python experiments/train_hog_svm.py --eval-splits test
```
Tham số của script: `--config` (mặc định `config/default.yaml`), `--out` (mặc định `models/svm.joblib`), `--eval-splits tune test` (chỉ đo top-1 `edge` so với `edge_svm`, không dùng để chỉnh tham số). SVM chỉ huấn luyện trên tập tune. Cần bước này trước E0, E3, E4, E5, E6, E7, E8 và phân tích lỗi (E1, E2 không cần). Lệnh sẽ ghi đè `models/svm.joblib` nếu đã có; nếu chỉ muốn thử mà không ghi đè dùng `--out <đường dẫn khác>`.

Kết quả đúng (seed 42):
- `tune: 198 ảnh -> X (792, 1620), dương 198, âm 594`
- CV 5 fold: accuracy ≈ 0.960, F1 ≈ 0.919
- Với `--eval-splits test`: `top1_edge` = 315/462 (0.682), `top1_edge_svm` = 347/462 (0.751), `with_candidates` = 432. Hai số 315 và 347 phải trùng TP của `edge` và `edge_svm` ở E3 (mục 7).

Thời gian đo được: ~1,5 phút cho lệnh có `--eval-splits test`.

**Bước 5. Chạy thí nghiệm E0–E8**

Tham số dòng lệnh của `run_all.py`: `--exp <tên>|all`, `--split {tune,test,qual}` (mặc định `test`), `--limit N` (chỉ N ảnh đầu), `--config <file yaml>`, `--list`.

Chạy toàn bộ (E0 → E8, theo thứ tự):
```
python experiments/run_all.py --exp all --split test
```
Windows có thể lưu log: `python experiments/run_all.py --exp all --split test *> results\_run_all.log` (PowerShell) hoặc `... 2>&1 | tee results/_run_all.log` (Linux/macOS).

Chạy riêng một thí nghiệm: `python experiments/run_all.py --exp <tên>` với `<tên>` lấy từ bảng ở mục 6 (`predict`, `color`, `filters`, `localization`, `rectify`, `binarize`, `segmentation`, `runtime`, `vn_qualitative`).

Quan hệ phụ thuộc giữa các thí nghiệm:
- E3 dùng bộ lọc nhiễu mà E2 chọn trên tune; E0, E4, E7, E8 dùng bộ lọc và phương pháp định vị mà E2, E3 chọn. Thiếu bảng E2/E3 thì chương trình tự chạy E2/E3 trước (tốn thêm thời gian), nên chạy `--exp all` theo thứ tự là gọn nhất.
- E5, E6 đọc `results/predictions/*.csv` do E0 sinh; thiếu hoặc khác tập ảnh thì tự chạy E0 trước.
- E1 luôn chạy trên tập tune; E8 luôn chạy trên ảnh VN (bỏ qua `--split`); `--split qual` bị từ chối ở các thí nghiệm còn lại (ảnh VN không có nhãn thật).
- Mỗi lần chạy ghi đè file kết quả của thí nghiệm đó, kể cả khi dùng `--limit`. **Nếu đã chạy với `--limit` thì phải chạy lại đầy đủ (không `--limit`) trước khi đối chiếu số ở mục 7.**
- Thử nhanh (không bắt buộc): `python experiments/run_all.py --exp predict --limit 20`.

Thời gian ước lượng trên máy nhóm (suy từ thời điểm ghi các file kết quả; tập test, lần chạy `--exp all` đầy đủ, tuần tự):

| Thí nghiệm | Thời gian ước lượng |
|---|---|
| E0 `predict` | ~2–3 phút |
| E1 `color` | ~15 giây |
| E2 `filters` | ~4 phút |
| E3 `localization` | ~1,5 phút |
| E4 `rectify` | ~1 phút 15 giây |
| E5 `binarize`, E6 `segmentation` | vài giây (đọc kết quả E0) |
| E7 `runtime` | ~2 phút |
| E8 `vn_qualitative` | ước ~1 phút (139 ảnh) |
| **Tổng E0–E7** | **~12 phút** |

Mỗi thí nghiệm in ra bảng tóm tắt ra màn hình và dòng `đã ghi <file>` cuối cùng. Cột `ms` (thời gian) phụ thuộc máy (xem mục 7).

**Bước 6. Notebook**

Notebook `notebooks/02_pipeline_demo.ipynb` đã lưu sẵn output nên mở ra xem được ngay, không cần chạy gì:
```
pip install jupyter
jupyter notebook notebooks/02_pipeline_demo.ipynb
```
(Windows và Linux/macOS giống nhau; có thể dùng `python -m jupyter ...`.) Cấu trúc: mục 1 cách chạy; mục 2 chọn 4 ảnh test cố định (`base_0013`, `tilt_0013`, `blur_0013`, `challenge_0001`); mục 3 từng bước trên một ảnh (tiền xử lý, Sobel-x + Otsu + morph close, ứng viên + NMS, chấm lại HOG + SVM, quad + warp 220×70, nhị phân hóa, CCA và projection, so với ground truth); mục 4 lưới so sánh 4 ảnh; mục 5 kết quả E0–E8 (bảng đọc từ CSV, hình chính, đối chiếu bảng báo cáo); ô cuối xuất `ketqua.txt`.

Chạy lại toàn bộ (cần ảnh CCPD và `models/svm.joblib` cho mục 1–4; mục 5 chỉ đọc `results/`, nên chạy bước 5 trước, nếu chưa thì ô tương ứng in lệnh để sinh lại thay vì báo lỗi):
```
python -m jupyter nbconvert --to notebook --execute --output demo_rerun.ipynb notebooks/02_pipeline_demo.ipynb
```
Thêm `--inplace` thay cho `--output` nếu muốn ghi đè chính notebook. Kết quả đúng: lệnh kết thúc không lỗi, in `Writing ... bytes`; in dòng `đã ghi ketqua.txt (... dòng)` trong output của ô cuối.

`ketqua.txt` được ô cuối của notebook sinh ra ở **thư mục gốc repo**; nội dung là bảng E0–E8 dạng văn bản, mỗi bảng ghi tương ứng bảng nào của báo cáo; E8 ghi "chưa chạy" nếu thiếu `e8_vn.csv`. File nộp `<tên>_5_ketqua.txt` là bản sao của file này.

**Bước 7. Phân tích lỗi theo bước pipeline**

```
python experiments/triage_failures.py
```
Tham số: `--split {tune,test}` (mặc định `test`), `--limit N`, `--config`, `--crop {...}` (mặc định `quad`), `--binarize`, `--segmenter` (mặc định theo config: Otsu, CCA), `--no-images` (bỏ lưới debug và biểu đồ, chạy nhanh hơn). Cần chạy E0 trước (`--exp predict`, ghi `results/predictions/*.csv` mà script đọc trực tiếp; thiếu thì báo `FileNotFoundError`), cần bảng E2/E3 (tự sinh nếu thiếu) và `models/svm.joblib`; chạy lại định vị trên ảnh tune và test nên mất thêm vài phút (chưa đo).

File ra trong `results/`: `tables/triage_stage_counts.csv`, `triage_gt_vs_pred.csv`, `triage_loc_subtags.csv`, `triage_stage_meta.csv`, `triage_per_image.csv`, `triage_thresholds.csv`; ảnh lỗi mẫu `failures/<bước lỗi>/*.png` (5 bước); hình `figures/triage_stages.png`.

Kết quả đúng: mỗi ảnh test thuộc đúng một bước, in bảng 6 bước × 5 nhóm + ALL; dòng ALL (462 ảnh) là `loc_no_candidate` 96, `loc_rank` 19, `rectify` 59, `segment_count` 123, `segment_position` 75, `ok` 90; ngưỡng sai số góc 22.3 px.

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

Ghi chú từng thí nghiệm:
- E0: `localization.csv` 9466 dòng, `segmentation.csv` 7392 dòng (= 462 ảnh × 16 tổ hợp crop/nhị phân/bộ tách).
- E1: chạy trên tập tune (198 ảnh), cũng sinh `figures/e1_hist.png`.
- E4: `crop_source` = `gt` (hộp thật), `pred` (top-1 dự đoán, mọi ảnh), `pred_tp` (chỉ ảnh top-1 đúng); `crop_method` = `bbox` hoặc `quad`; cột `corner_*` là sai số góc (pixel).
- E6: hai nguồn crop `gt` (đo riêng bộ tách) và `pred` (toàn hệ thống); P/R/F1 theo hộp ký tự gán tay (cột `char_*`) chỉ có ở crop `gt` (30 biển).
- E7: cột `ms_mean`, `ms_p95`; bước `localize_other` (Sobel, morph, lọc, NMS) là ước lượng bằng hiệu thời gian.
- E8: tính trên toàn bộ 139 ảnh VN. `tables/e8_vn.csv` có cột `image_id, plate_colour, vehicle, n_lines, conditions, score, iou, loc_ok, n_chars_gt, n_chars_pred, lines_gt, lines_pred, seg_ok_gt, seg_ok_pred`; in ra màn hình `loc_ok x/139, seg_ok_gt, seg_ok_pred` và bảng theo số dòng, màu biển, loại xe. Hình `figures/vn/vn_{success,loc_fail,seg_fail,two_line,colour,night}.png` (tối đa 6 hình, ví dụ chọn đều theo `image_id`, chỉ từ nguồn `kaggle_tanhphp` giấy phép Apache-2.0).

## 7. Kết quả mong đợi (để đối chiếu)

Số liệu chất lượng (P, R, F1, tỉ lệ, sai số góc, số đếm) **tái lập đúng** khi chạy lại với seed 42 và cùng dữ liệu (nhóm đã chạy lại toàn bộ E0–E7 và đối chiếu với số trong báo cáo: trùng sau khi làm tròn; CSV chỉ lưu 4 chữ số nên vài ô lệch 0.001, ví dụ E2 R tune bilateral 0.7475 và E6 F1 CCA base 0.9505). Riêng **thời gian (cột `ms`, E7) phụ thuộc máy và tải CPU**, chỉ so sánh tương đối giữa các bước (xem thứ tự lớn nhỏ), không so tuyệt đối. Số làm tròn 3 chữ số như báo cáo; trong bảng sau "test" là 462 ảnh, dòng `subset = ALL`.

| Mã | Số mong đợi | Cột / file đối chiếu |
|---|---|---|
| E0 | `localization.csv` 9466 dòng, `segmentation.csv` 7392 dòng; toàn hệ thống đúng hoàn toàn (crop `pred`, Otsu + CCA) 0.195, với projection 0.219 | `all_correct` trong `e6_segmentation.csv` (`segmenter`, `crop_source = pred`) |
| E1 (tune, n = 198) | độ tách: b 0.657, H 0.654, S 0.513, V 0.484, a 0.474, xám 0.472, L 0.465; b và H hạng 1–2 | `mean_separability`, `subset = ALL` trong `e1_color.csv` |
| E2 (F1 định vị `edge`, ALL) | tune: bilateral 0.761 (chọn), median 0.624, gaussian 0.615, none 0.584; test: bilateral 0.705 | `f1` trong `e2_filters.csv`, cột `chosen = True` ở bilateral |
| E3 (test, ALL) | `edge`: P 0.729, R 0.682, F1 0.705 (TP 315, FP 117, FN 147); `edge_svm`: P 0.803, R 0.751, F1 0.776 (TP 347, FP 85, FN 115); tune: `edge_svm` F1 0.818 > `edge` 0.761, nên chọn `edge_svm` | `e3_localization.csv`, `split = test`, `subset = ALL` |
| E4 (tỉ lệ đúng hoàn toàn, ALL) | crop `gt`: quad 0.563, bbox 0.262; crop `pred`: quad 0.195, bbox 0.093; crop `pred_tp`: quad 0.259, bbox 0.124; sai số góc (pred, quad, n = 347): trung bình 16.28 px, trung vị 13.83 px (bbox: 25.19 / 19.44) | `all_correct`, `corner_mean`, `corner_median` trong `e4_rectify.csv` |
| E5 (tỉ lệ đúng hoàn toàn, crop gt) | Otsu 0.563; adaptive 0.509 | `all_correct` trong `e5_binarize.csv` |
| E6 (tỉ lệ đúng hoàn toàn) | crop `gt`: CCA 0.563, projection 0.626; crop `pred`: CCA 0.195, projection 0.219; P/R/F1 theo hộp ký tự (30 biển): CCA 0.945 / 0.819 / 0.878, projection 0.962 / 0.838 / 0.896 | `all_correct`, `char_precision`, `char_recall`, `char_f1` trong `e6_segmentation.csv` |
| E7 (ms/ảnh, ALL) | tổng `total` ≈ 145 (p95 ≈ 206); tiền xử lý ≈ 95; sinh ứng viên khác ≈ 45; HOG + SVM ≈ 3; quad, nắn, nhị phân hóa, tách ký tự mỗi bước dưới 1 | `ms_mean`, `ms_p95` trong `e7_runtime.csv`; chỉ so tương đối |
| E8 | 139 ảnh VN: định vị đạt 40 (29%), tách đạt 33 (crop `gt`) và 22 (crop `pred`); biển một dòng (44): 28 / 30 / 22; biển hai dòng (95): 12 / 3 / 0; ô tô (66): định vị đạt 34, xe máy (61): 2, xe tải (12): 4. Hình ví dụ ở `results/figures/vn/` (6 file) | `e8_vn.csv` (139 ảnh) |
| Phân tích lỗi | `loc_no_candidate` 96, `loc_rank` 19, `rectify` 59, `segment_count` 123, `segment_position` 75, `ok` 90 (tổng 462) | `triage_stage_counts.csv`, `subset = ALL` |
| Huấn luyện SVM | CV 5 fold accuracy ≈ 0.960, F1 ≈ 0.919; top-1 test: 315/462 (`edge`), 347/462 (`edge_svm`) | in ra màn hình bước 4 |

Mốc kiểm nhanh: nếu E3 cho F1 test 0.705 (`edge`) và 0.776 (`edge_svm`), E6 cho đúng hoàn toàn 0.563 (CCA, crop `gt`) thì toàn bộ chuỗi E0–E6 đã chạy đúng.

## 8. Xử lý sự cố thường gặp

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| `FileNotFoundError` khi đọc ảnh (ví dụ `data/ccpd_subset/...` hoặc `data/vn_custom/images/vn_0049.jpg`) | Chưa chép ảnh vào `data/` (bước 2). Chạy lại lệnh kiểm tra ở bước 2 để biết thiếu bao nhiêu ảnh. Với `--exp all`, E8 là thí nghiệm cuối nên nếu chỉ thiếu ảnh VN thì E0–E7 vẫn đã chạy xong và kết quả vẫn ghi; chỉ E8 dừng với lỗi này. Có thể bỏ E8 hoặc bổ sung ảnh VN. |
| Thiếu `models/svm.joblib` (lỗi không tìm thấy model) | Chạy bước 4 (`python experiments/train_hog_svm.py`) trước E0, E3–E8. |
| Thiếu `data/` hoặc `results/`, `models/` sau khi giải nén zip | Đúng thiết kế: zip chỉ có code và nhãn CSV. Làm bước 2 (ảnh), bước 4 (model), bước 5 (kết quả). |
| Google Drive báo hết lượt tải hoặc không mở được link (chỉ tài khoản tên miền HUS mở được) | Dựng lại CCPD bằng lệnh ở mục 3; nếu `download_data.py` thoát mã 2 thì tải tay `CCPD2019.tar.xz` rồi dùng `--source local --archive ...`. Ảnh VN chỉ cần cho E8, có thể bỏ qua. Hoặc báo nhóm gửi bản khác. |
| Tiếng Việt in ra lỗi trên console Windows (`UnicodeEncodeError`, ký tự `cp1252`) | Đặt mã hóa trước khi chạy: PowerShell `$env:PYTHONIOENCODING = "utf-8"` (cmd: `set PYTHONIOENCODING=utf-8`). Script chính (`run_all.py`, `train_hog_svm.py`) đã tự chuyển stdout sang UTF-8 nhưng lệnh `python -c` tự viết thì không. |
| `ModuleNotFoundError: lpr` | Chưa chạy `pip install -e .` hoặc chưa kích hoạt `.venv`; làm lại bước 0. |
| `No module named jupyter` / `nbconvert` | `pip install jupyter` (Jupyter không nằm trong `requirements.txt`). |
| Mục 5 của notebook in "chưa có, tạo bằng ..." thay vì bảng | Chưa chạy bước 5; ô tương ứng chỉ in lệnh sinh lại, không phải lỗi. |
| Số liệu lệch với mục 7 | Kiểm tra: (1) đã chạy `--limit` trước đó thì chạy lại không `--limit`; (2) đủ 660 ảnh và đúng `data/splits.csv`; (3) đã train lại SVM trên đúng tập tune (bước 4); (4) chạy với `--split test` (mặc định); (5) không sửa `config/default.yaml`. Thời gian ms lệch là bình thường. |
| PowerShell không cho kích hoạt `.venv` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, hoặc gọi trực tiếp `.\.venv\Scripts\python.exe`. |

## 9. Tham số chính (`config/default.yaml`)

Mọi lệnh đọc `config/default.yaml`; muốn dùng file khác truyền `--config <file>` (có ở `run_all.py`, `train_hog_svm.py`, `triage_failures.py`). Sửa trực tiếp file rồi chạy lại là đủ; nếu đổi tham số `localize` hoặc `hog_svm` thì phải huấn luyện lại SVM (bước 4) và chạy lại toàn bộ (bước 5), và nên xóa `results/tables/e2_filters.csv`, `e3_localization.csv` để việc chọn bộ lọc/phương pháp được tính lại. Số ở mục 7 chỉ đúng với cấu hình gốc.

| Khối / tham số | Giá trị mặc định | Ý nghĩa |
|---|---|---|
| `seed` | 42 | hạt giống ngẫu nhiên (lấy mẫu dữ liệu, chia tune/test, SVM) |
| `paths.*` | `data/...`, `models`, `results` | đường dẫn dữ liệu, nhãn, model, thư mục kết quả |
| `data.subsets`, `data.tune_ratio` | base 500; tilt, blur, db, challenge mỗi nhóm 40; tune 0.3 | số ảnh mỗi nhóm CCPD; tỉ lệ tập tune (30% tune, 70% test theo từng nhóm) |
| `preprocess.resize_width` | 800 | ảnh được co về bề rộng 800 px trước khi xử lý |
| `preprocess.clahe` | clip 2.0, ô 8×8 | tăng tương phản cục bộ |
| `preprocess.denoise` | bilateral | bộ lọc nhiễu: `none`, `gaussian`, `median`, `bilateral`. Chỉ là mặc định: E3–E8 và phân tích lỗi dùng bộ lọc mà E2 chọn trên tune (hiện là bilateral). E2 luôn so cả bốn bộ lọc, thông số từng bộ lọc ở `gaussian`, `median`, `bilateral`. |
| `localize.close_kernel`, `extra_close_kernels` | [21, 5]; thêm [13, 3], [33, 7] | kernel close hình thái học (rộng × cao) sinh ứng viên đa tỉ lệ; `[]` để tắt thêm kernel |
| `localize.aspect_range`, `area_ratio_range` | [1.5, 7.0]; [0.008, 0.16] | lọc ứng viên theo tỉ lệ dài/ngắn và tỉ lệ diện tích bbox trên ảnh |
| `localize.min_fill_ratio`, `min_edge_density`, `max_angle` | 0.4; 0.12; 30 | các ngưỡng lọc hình học còn lại |
| `localize.top_k` | 5 | số ứng viên giữ lại sau xếp hạng (liên quan Recall@k) |
| `hog_svm.*` | patch 128×32, 9 hướng, ô 8×8, khối 2×2, `neg_per_pos` 3, `C` 1.0 | đặc trưng HOG và SVM tuyến tính chấm lại ứng viên |
| `rectify.plate_size`, `quad_method` | [220, 70]; `approxpoly` | kích thước biển sau nắn; cách ước lượng 4 góc (`minarearect` hoặc `approxpoly`) |
| `binarize.method`, `adaptive` | `otsu`; block 25, C 7 | nhị phân hóa; E5 so cả Otsu và adaptive, E4 cố định Otsu |
| `segment.method`, `char_height_range`, `char_aspect_range`, `min_area` | `cca`; [0.4, 0.9]; [0.10, 1.0]; 30 | bộ tách ký tự (`cca` hoặc `projection`) và bộ lọc hộp ký tự theo kích thước tương đối so với biển. E6 so cả hai, E8 dùng projection. |
| `evaluate.iou_threshold`, `char_iou_threshold` | 0.5; 0.5 | ngưỡng IoU coi định vị đúng / hộp ký tự đúng |
| `e8.figure_sources` | `[kaggle_tanhphp]` | nguồn ảnh được dùng làm ví dụ trong hình E8; `[]` = mọi nguồn (bảng thống kê luôn tính trên toàn bộ ảnh VN) |

Cách đổi nhanh để thử: chép `config/default.yaml` thành `config/thu.yaml`, sửa giá trị, rồi chạy `python experiments/run_all.py --exp localization --config config/thu.yaml` (nhớ train lại SVM với `--config` tương ứng và `--out` khác để không ghi đè model gốc).

## 10. Danh sách file nộp

1. `<tên>_5_report.pdf`: báo cáo
2. `<tên>_5_slides.pdf`: slide
3. `<tên>_5_source.zip`: mã nguồn và nhãn CSV (không gồm ảnh, `models/`, `results/`)
4. `<tên>_5_ketqua.txt`: bảng kết quả E0–E8 dạng văn bản
5. `<tên>_5_thongtin.md`: file này
6. `<tên>_5_pipeline_demo.ipynb`: notebook demo đã chạy
