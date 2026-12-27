# lpr-classic: Phát hiện biển số xe và tách ký tự bằng xử lý ảnh cổ điển

- **Môn học:** MAT3562E – Computer Vision, học kỳ 1 năm học 2026–2027
- **Giảng viên:** TS. Cao Văn Chung
- **Nhóm:** 5 · Đề tài: Dự án 9 (License Plate Detection and Character Segmentation)
- **Mã nguồn:** https://github.com/Lunarnguyen2809/lpr-classic

Bài toán: kiểm soát xe ra vào bãi gửi xe. Từ ảnh xe chụp bằng camera cố định, hệ thống tìm biển số, nắn biển về hình chữ nhật chuẩn 220×70, tách từng ký tự rồi đọc chuỗi biển số. Chỉ dùng xử lý ảnh cổ điển, không dùng học sâu.

**Pipeline cuối kỳ:** tiền xử lý → sinh ứng viên từ cạnh Sobel và màu nền xanh → xếp hạng ứng viên bằng SVM nhân RBF (HOG, màu, hình học) → nắn phối cảnh bằng fit bốn cạnh → nhị phân hóa Otsu → tách ký tự bằng khuôn 7 ô → đọc bằng kNN trên HOG. Pipeline đọc tối đa 2 ứng viên × 3 cách nắn, giữ lần đọc tin cậy nhất và từ chối khi độ tin cậy dưới 0.5.

**Pipeline giữa kỳ:** ứng viên từ cạnh Sobel, xếp hạng bằng HOG + SVM tuyến tính, nắn bằng `approxPolyDP`, tách ký tự bằng CCA hoặc projection; chưa đọc ký tự.

**Tỉ lệ đọc đúng cả 7 ký tự, tính từ ảnh gốc (E10):**

| Cấu hình | test giữa kỳ (462 ảnh) | test cuối kỳ (1862 ảnh) |
|---|---|---|
| Giữa kỳ, ghép thêm bộ đọc ký tự cuối kỳ | 0.251 | 0.214 |
| Cuối kỳ, một lần đọc | 0.552 | 0.469 |
| Cuối kỳ đầy đủ | **0.613** | **0.538** |

Trên 150 ảnh không có biển, bản đầy đủ nhận nhầm 11 ảnh. Pipeline cuối kỳ chỉ chạy một lần trên hai tập test, ngày 25/12/2026 (tag `v-final-run`). Mọi bảng kết quả: `notebooks/03_ket_qua_cuoi_ky.ipynb`.

## 1. Thành viên và phân công

| Họ tên | MSSV | Vai trò |
|---|---|---|
| Nguyễn Ngọc Bích | 24001977 | Trưởng nhóm |
| Bùi Thuỳ Châu Anh | 24001963 | Thành viên |

### Cuối kỳ

**Nguyễn Ngọc Bích**
- Tách ký tự bằng khuôn 7 ô; so kênh nhị phân (`segment.py`, `check_channels.py`).
- Dữ liệu ký tự; nhận dạng bằng so mẫu và kNN trên HOG; ngưỡng từ chối (`build_chars.py`, `ocr.py`, `train_ocr.py`, `eval_plate_ocr.py`).
- Giao diện Gradio bản đầu; thí nghiệm E11 (độ nhạy theo điều kiện ảnh).
- Sửa theo nhận xét giữa kỳ: chấm toàn quy trình, kiểm tra thước chấm bằng hộp gán tay, E1 theo loại nền (`regrade_midterm.py`, `check_ruler.py`, `color_regions.py`).
- Báo cáo phần từ E1 đến pipeline, tách và nhận dạng ký tự, chọn giả thuyết; slide bản đầu; notebook kết quả cuối kỳ.

**Bùi Thuỳ Châu Anh**
- Dữ liệu cuối kỳ (3000 ảnh huấn luyện, 2012 ảnh test); độ đo nhận dạng, IoU đa giác, khoảng tin cậy; đo lại thước chấm.
- Ứng viên theo màu, bộ xếp hạng ứng viên, nắn bằng fit bốn cạnh (`localize/color.py`, `localize/ranker.py`, `rectify.py`).
- Nhận dạng bằng SVM; `run_pipeline`, chọn giả thuyết, chế độ đọc cả lô, tăng tốc (`pipeline.py`, `batch_read.py`).
- Thí nghiệm E3, E4, E6 (dòng cuối kỳ), E7, E8, E9, E10; phân tích lỗi trước và sau; thử đổi phương pháp (`try_methods.py`); lượt chạy test 25/12/2026.
- Hình từng bước và bố cục cuối của báo cáo; slide và giao diện Gradio bản cuối.

**Cùng làm:** kế hoạch cuối kỳ, review chéo mã nguồn, soát số trong báo cáo và slide.

### Giữa kỳ

**Nguyễn Ngọc Bích**
- Phân tích hệ màu, nhị phân hóa, tách ký tự (`color_analysis.py`, `binarize.py`, `segment.py`).
- Khung chạy thí nghiệm `run_all.py`; thí nghiệm E0 (chạy toàn pipeline), E1 (hệ màu), E5 (nhị phân hóa), E6 (tách ký tự); công cụ gán nhãn ký tự `label_chars.py`.
- Báo cáo và slide phần hệ màu, nhị phân hóa, tách ký tự, E8 và kết luận chung.

**Bùi Thuỳ Châu Anh**
- Tiền xử lý, định vị biển bằng cạnh và hình thái học, chấm điểm lại ứng viên bằng HOG + SVM, nắn phối cảnh, trực quan hóa (`preprocess.py`, `localize/`, `rectify.py`, `visualize.py`).
- Các độ đo đánh giá (`evaluate.py`), gồm luật tâm cho hộp ký tự hẹp.
- Thí nghiệm E2 (bộ lọc nhiễu), E3 (định vị), E4 (nắn), E7 (thời gian), E8 (ảnh VN); huấn luyện SVM; phân tích lỗi theo bước; đo recall ứng viên (`train_hog_svm.py`, `triage_failures.py`, `measure_localize_recall.py`).
- Dựng bộ ảnh biển số VN (`crawl_vn_brave.py`, `build_vn_set.py`); notebook demo pipeline.
- Báo cáo và slide phần tiền xử lý, định vị, nắn, thời gian chạy, phân tích lỗi; chuyển báo cáo sang mẫu HUS và ghép bản chung.

**Cùng làm**
- Đặc tả thiết kế (`SPEC.md`).
- Khung chung của thư viện và chuẩn bị dữ liệu CCPD (`types.py`, `config.py`, `io_utils.py`, `src/lpr/data/`, `download_data.py`, `build_subset.py`, `make_splits.py`).
- Gán tay hộp ký tự cho 30 biển test, mỗi người 15 biển.

## 2. Cài đặt

Yêu cầu Python 3.10 trở lên. Mọi lệnh chạy từ thư mục gốc repo.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` cài thư viện `lpr` trong `src/` để các script import được.

## 3. Dữ liệu

### 3.1 Tải dữ liệu đã dựng sẵn (khuyến nghị)

Link Drive: **https://drive.google.com/drive/folders/1Q_r_Qvm2wihl9WBUzz9FJ--pU7qtjkrd?usp=drive_link** (chỉ người trong tên miền HUS mở được, gồm giảng viên; xem mục 7).

Tải thư mục `data/` trên Drive và chép vào thư mục gốc repo (gộp với `data/` có sẵn). Sau khi chép cần có:

```
data/ccpd_subset/{base,tilt,blur,db,challenge}/   660 ảnh CCPD đã lấy mẫu
data/ccpd_extra/{train_ck,test_ck}/               5012 ảnh CCPD cuối kỳ
data/vn_custom/images/                            ảnh biển số VN cho E8
```

Nếu trên Drive chưa có `ccpd_extra/` thì dựng lại bằng `scripts/fetch_extra.py` (mục 3.2).

Các file nhãn đã có sẵn trong repo (mục 3.3), nên không cần chạy lại các bước ở mục 3.2.

### 3.2 Nguồn dữ liệu gốc và cách dựng lại

**CCPD2019** (Xu và cộng sự, ECCV 2018), hơn 300 nghìn ảnh xe biển Trung Quốc:
- Repo gốc: https://github.com/detectRecog/CCPD
- Google Drive: https://drive.google.com/file/d/1rdEsCUcIUaYOVRkx5IMTRNA7PcGMmSgc/view
- BaiduYun: https://pan.baidu.com/s/1i5AOjAbtkwb17Zy-NQGqkw (mã: `hm0u`)

```bash
# 1. Tải và giải nén 5 nhóm base, tilt, blur, db, challenge vào data/raw
python scripts/download_data.py --source gdrive --out data/raw
#    Nếu Google Drive báo hết lượt tải (script thoát mã 2): tải tay CCPD2019.tar.xz từ một link ở trên, rồi chạy
python scripts/download_data.py --source local --archive <đường dẫn>/CCPD2019.tar.xz --out data/raw

# 2. Lấy mẫu 660 ảnh (seed 42) và đọc nhãn từ tên file
python scripts/build_subset.py --raw data/raw --out data/ccpd_subset --annotations data/annotations.csv

# 3. Chia tune 30% / test 70% theo từng nhóm
python scripts/make_splits.py --annotations data/annotations.csv --vn data/vn_custom/annotations.csv --out data/splits.csv
```

Tiêu chí lấy mẫu: nhóm base 500 ảnh, mỗi nhóm khó (tilt, blur, db, challenge) 40 ảnh; chỉ lấy ảnh có chuỗi biển hợp lệ đủ 7 ký tự. Ảnh được đổi tên thành `<nhóm>_<số thứ tự>.jpg` (ví dụ `base_0000.jpg`), tên gốc giữ ở cột `orig_name`.

**Dữ liệu cuối kỳ (5012 ảnh, cách chọn ở `plan/cuoi-ki.md` mục 0).** Trích thêm một pool ảnh từ 9 nhóm CCPD2019 (base, challenge, tilt, fn, blur, db, rotate, weather, np), loại 660 ảnh trên; chọn theo băm md5 tên file nên chạy lại ra cùng bộ ảnh. Pool để ngoài repo, sau đó chia thành train-ck (3000) và test-ck (2012).

```bash
python scripts/extract_pool.py --archive <đường dẫn>/CCPD2019.tar.xz --out <thư mục pool> --exclude data/annotations.csv
# Chia pool thành train-ck 3000 / test-ck 2012 (gộp ảnh trùng giữa các nhóm, chia theo ảnh duy nhất)
python scripts/build_extra.py --pool <thư mục pool>
```

Kết quả: ảnh ở `data/ccpd_extra/{train_ck,test_ck}/<nhóm>/`, nhãn ở `data/annotations_extra.csv` (thêm cột `tags` = tập nhóm của ảnh, vì CCPD có ảnh nằm ở nhiều nhóm khó), chia ở `data/splits_extra.csv`.

Máy khác đã có `annotations_extra.csv` (trong repo) thì không cần pool: lấy đúng 5012 ảnh từ file nén (đọc một lượt, ~100 phút), rồi dựng dữ liệu ký tự và model cho OCR:

```bash
python scripts/fetch_extra.py --archive <đường dẫn>/CCPD2019.tar.xz
python experiments/train_ranker.py --models rbf:1        # models/ranker.joblib (định vị cuối kỳ)
python scripts/build_chars.py                            # data/chars/chars_{train,val,tune}.npz
python experiments/train_ocr.py                          # models/ocr_knn.joblib, ocr_template.joblib, ocr_svm.joblib (~10 phút) + bảng c4_ocr.csv
python experiments/eval_plate_ocr.py                     # đầu-cuối trên tune: c4_plate_tune*.csv
```

**Ảnh biển số Việt Nam** (chỉ dùng cho E8, đánh giá định tính): 139 ảnh có hộp biển (44 biển một dòng, 95 biển hai dòng), lấy từ 2 bộ trên Kaggle:
- https://www.kaggle.com/datasets/tanhphp/vietnamese-license-plates (75 ảnh, giấy phép Apache-2.0)
- https://www.kaggle.com/datasets/duydieunguyen/licenseplates (64 ảnh, chưa rõ giấy phép)

Danh sách ảnh đã chọn và nguồn của từng ảnh nằm trong `data/vn_custom/selection.csv` và `data/vn_custom/sources.csv`. Ngoài ra có 48 ảnh tìm qua Brave Image Search chưa gán hộp biển nên chưa dùng.

### 3.3 Nhãn có sẵn trong repo

- `data/annotations.csv`: 660 ảnh CCPD. Gồm bbox, 4 góc biển (thứ tự trên-trái, trên-phải, dưới-phải, dưới-trái), chuỗi biển, độ nghiêng, độ sáng, độ mờ, đọc từ tên file gốc của CCPD.
- `data/splits.csv`: tune 198 ảnh, test 462 ảnh, qual 139 ảnh (ảnh VN).
- `data/char_labels/char_boxes.csv`: hộp ký tự gán tay cho 30 biển test (210 hộp), tọa độ trên ảnh biển đã nắn 220×70.
- `data/vn_custom/annotations.csv`: hộp biển của 139 ảnh VN.

## 4. Cấu trúc thư mục

```
lpr-classic/
├── README.md
├── SPEC.md                      # đặc tả thiết kế: chữ ký hàm, định dạng dữ liệu, độ đo
├── notes.md                     # sổ ghi các tham số đã thử và kết quả
├── requirements.txt
├── pyproject.toml               # cài thư viện lpr bằng pip install -e .
├── config/
│   ├── default.yaml             # toàn bộ tham số pipeline và đường dẫn
│   └── vn_crawl.yaml            # cấu hình tìm ảnh VN qua Brave
├── data/
│   ├── annotations.csv          # nhãn 660 ảnh CCPD
│   ├── splits.csv               # chia tune / test / qual
│   ├── annotations_extra.csv    # nhãn 5012 ảnh cuối kỳ (train-ck + test-ck)
│   ├── splits_extra.csv         # chia train_ck / test_ck
│   ├── char_labels/
│   │   └── char_boxes.csv       # hộp ký tự gán tay, 30 biển test
│   ├── vn_custom/
│   │   ├── annotations.csv      # hộp biển của 139 ảnh VN
│   │   ├── selection.csv        # danh sách ảnh VN đã chọn
│   │   ├── sources.csv          # nguồn, giấy phép, đặc điểm từng ảnh VN
│   │   ├── todo_cvat.txt        # 48 ảnh chưa gán hộp biển
│   │   └── images/              # (*) ảnh VN
│   ├── ccpd_subset/             # (*) 660 ảnh: base/ tilt/ blur/ db/ challenge/
│   ├── ccpd_extra/              # (*) 5012 ảnh cuối kỳ: train_ck/ test_ck/
│   ├── chars/                   # (*) (cuối kỳ) ký tự có nhãn chars_{train,val,tune}.npz cho OCR
│   └── raw/                     # (*) CCPD2019 gốc, chỉ có khi tự dựng lại
├── src/lpr/                     # thư viện chính
│   ├── types.py, config.py, io_utils.py
│   ├── fastmath.py              # (cuối kỳ) nhân ma trận với số luồng BLAS giới hạn
│   ├── data/                    # đọc nhãn CCPD, nạp tập dữ liệu
│   ├── preprocess.py            # resize, ảnh xám, CLAHE, lọc nhiễu
│   ├── color_analysis.py        # phân tích hệ màu (E1)
│   ├── localize/
│   │   ├── edge.py              # sinh và lọc ứng viên: Sobel-x, Otsu, hình thái học
│   │   ├── color.py             # (cuối kỳ) ứng viên theo màu nền xanh + gộp edge ∪ color
│   │   ├── ranker.py            # (cuối kỳ) xếp hạng lại ứng viên: HOG + màu + hình học, SVM
│   │   └── hog_svm.py           # chấm điểm lại ứng viên bằng HOG + SVM
│   ├── rectify.py               # nắn phối cảnh về 220×70
│   ├── binarize.py              # nhị phân hóa Otsu, adaptive
│   ├── segment.py               # tách ký tự CCA, projection, (cuối kỳ) khớp khuôn 7 ô
│   ├── ocr.py                   # (cuối kỳ) nhận dạng ký tự: template NCC, kNN HOG, ràng buộc vị trí
│   ├── pipeline.py              # (cuối kỳ) run_pipeline: cả pipeline cho một ảnh + log JSON
│   ├── evaluate.py              # IoU, P/R/F1, độ đo tách ký tự
│   └── visualize.py             # vẽ hộp, lưới các bước xử lý
├── scripts/
│   ├── download_data.py         # tải và giải nén CCPD2019
│   ├── build_subset.py          # lấy mẫu 660 ảnh, đọc nhãn
│   ├── make_splits.py           # chia tune / test
│   ├── extract_pool.py          # trích pool ảnh CCPD cho cuối kỳ (ngoài 660 ảnh)
│   ├── build_extra.py           # chia pool thành train-ck / test-ck
│   ├── fetch_extra.py           # (cuối kỳ) dựng lại ảnh ccpd_extra từ CCPD2019.tar.xz theo annotations_extra.csv
│   ├── build_chars.py           # (cuối kỳ) cắt ký tự có nhãn từ quad gt → data/chars
│   ├── label_chars.py           # công cụ gán tay hộp ký tự
│   ├── make_story_figures.py    # (cuối kỳ) hình story_* của slide: ảnh tune tilt_0016 qua từng khâu
│   ├── crawl_vn_brave.py        # tìm ảnh VN qua Brave
│   └── build_vn_set.py          # dựng bộ ảnh VN từ selection.csv
├── experiments/
│   ├── run_all.py               # chạy thí nghiệm E0–E11
│   ├── train_hog_svm.py         # huấn luyện SVM trên tune
│   ├── train_ranker.py          # (cuối kỳ) huấn luyện bộ xếp hạng ứng viên trên train-ck
│   ├── calibrate_quad.py        # (cuối kỳ) hiệu chỉnh lệch góc quad lines trên train-ck
│   ├── ablate_quad_mask.py      # (cuối kỳ) đo riêng mặt nạ kênh b khi tìm 4 góc, tune
│   ├── ablate_steps.py          # (cuối kỳ) sửa lần lượt từng khâu, đếm biển đọc đúng, tune
│   ├── color_regions.py         # (cuối kỳ) E1 với tứ giác biển thật và 3 loại nền, b so với H, tune
│   ├── regrade_midterm.py       # (cuối kỳ) chấm lại số giữa kỳ có đòi định vị đúng, từ dự đoán đã lưu
│   ├── check_ruler.py           # (cuối kỳ) thước khuôn so với hộp gán tay 2D trên 30 biển
│   ├── check_polarity.py        # (cuối kỳ) tỉ lệ đoán sai cực tính trên tune
│   ├── calibrate_char_template.py # (cuối kỳ) E7: đo lại thước chấm tách ký tự trên train-ck
│   ├── train_ocr.py             # (cuối kỳ) huấn luyện + đo OCR template / kNN trên data/chars
│   ├── eval_plate_ocr.py        # (cuối kỳ) tách + OCR đầu-cuối trên tune, crop gt / pred, ngưỡng từ chối
│   ├── try_methods.py           # (cuối kỳ) đổi cách nhị phân, tách, đọc trong pipeline đầy đủ và thử tự chọn, tune + val của OCR
│   ├── batch_read.py            # (cuối kỳ) đọc cả thư mục / split bằng run_pipeline, log CSV + JSONL
│   ├── triage_failures.py       # phân tích lỗi theo bước
│   └── measure_*.py, check_*.py # script phụ dùng khi tinh chỉnh trên tune
├── notebooks/
│   ├── 02_pipeline_demo.ipynb   # (giữa kỳ) demo từng bước trên 4 ảnh test
│   └── 03_ket_qua_cuoi_ky.ipynb # (cuối kỳ) mọi bảng, hình kết quả theo thứ tự báo cáo, đọc từ CSV
├── app/
│   └── gradio_app.py            # (cuối kỳ) giao diện Gradio offline, xem từng bước của một ảnh
├── tests/                       # 29 file test (pytest)
├── report/                      # mã LaTeX báo cáo, hình, bảng
├── slides/                      # mã LaTeX slide: slides.tex (giữa kỳ), slides_cuoiky.tex (cuối kỳ)
├── models/                      # (*) svm.joblib, (cuối kỳ) ranker.joblib, ocr_knn.joblib, ocr_template.joblib, ocr_svm.joblib
└── results/                     # (*) predictions/ tables/ figures/ failures/
```

(*) Không có trên GitHub: tải từ Drive (mục 3.1) hoặc được tạo ra khi chạy.

## 5. Chạy lại thí nghiệm

Tham số đọc từ `config/default.yaml`. Mọi tham số và lựa chọn phương pháp đều chọn trên tập tune; tập test chỉ dùng để báo cáo.

```bash
# 1. Kiểm tra cài đặt (401 test, không cần dữ liệu)
pytest -q
python experiments/run_all.py --list

# 2. Huấn luyện SVM trên tập tune, lưu models/svm.joblib (cần trước mọi thí nghiệm trừ E1, E2)
#    Thêm --cv-only để chỉ in kiểm chứng chéo (chia theo ảnh và theo patch), không ghi đè model
python experiments/train_hog_svm.py

#    (cuối kỳ) Bộ xếp hạng ứng viên edge ∪ color trên train-ck, lưu models/ranker.joblib; cần data/ccpd_extra
python experiments/train_ranker.py --models rbf:1
#    (cuối kỳ) Đo lệch góc có hệ thống của quad lines trên train-ck (kết quả đã ghi sẵn ở rectify.LINES_OFFSET)
python experiments/calibrate_quad.py

# 3. Chạy thử nhanh trên 20 ảnh tune (không bắt buộc)
python experiments/run_all.py --exp predict --split tune --limit 20

# 4. Chạy toàn bộ E0–E11 trên từng tập test, mỗi tập một config để kết quả nằm riêng
python experiments/run_all.py --exp all --config config/test_gk.yaml                    # results/test_gk/
python experiments/run_all.py --exp all --config config/test_ck.yaml --split test_ck    # results/test_ck/

# 5. Phân tích lỗi theo bước pipeline (cần kết quả E0 và E10 trong cùng thư mục)
python experiments/triage_failures.py --config config/test_gk.yaml
python experiments/triage_failures.py --config config/test_ck.yaml --split test_ck
```

Chạy riêng một thí nghiệm: `python experiments/run_all.py --exp <tên> --split tune`, thêm `--limit N` nếu chỉ muốn thử vài ảnh. `--split` mặc định là `test`; hai tập test chỉ chạy được với config riêng (`config/test_gk.yaml`, `config/test_ck.yaml`: kế thừa `default.yaml`, chỉ đổi thư mục kết quả), ghép sai thì script dừng trước khi chạy. Thiếu file model nào mà thí nghiệm cần thì script cũng dừng ngay từ đầu và in lệnh dựng. Đường dẫn `tables/`, `predictions/`, `figures/` trong bảng dưới tính từ thư mục kết quả của config. `--split test_ck` chạy trên tập test cuối kỳ (2012 ảnh, bỏ 150 ảnh không biển). Hai tập test đã chạy **một lần duy nhất** ngày 25/12/2026, mã nguồn và config ở tag `v-final-run`; không chỉnh tham số theo kết quả này. Bảng định vị có thêm CI 95% của R@1 và R@1 theo IoU đa giác; bảng tách ký tự có CI của all_correct.

Bảng E4, E5, E6 có hai loại số: `count_match`, `pos*`, `all_correct` chỉ chấm trên crop (để chẩn đoán từng khâu); `e2e_*` tính cả quy trình, ảnh định vị sai (IoU < 0.5) là hỏng. E10 có `plate_acc` (đọc đúng cả biển) và `plate_loc_acc` (đọc đúng và định vị đúng). Dự đoán từng ảnh của lần chạy test giữa kỳ, đã rút gọn: `report/data/gk_test_per_image.csv`.

Bảng E4, E6 có cột `config`: `giua_ky` là cấu hình đã báo cáo giữa kỳ (`edge_svm`, nắn `approxpoly`, luôn cố định dù config mặc định đổi), `cuoi_ky` dùng định vị `ranked`. Cột có đuôi `_gk` chấm bằng khuôn giữa kỳ, cột không đuôi chấm bằng khuôn đo lại cuối kỳ; hai khuôn cho số rất khác nhau trên crop dự đoán, nên khi so trước/sau phải dùng cùng một khuôn và báo cả hai. `template` luôn trả 7 hộp nên `count_match` của nó luôn đúng.

| Mã | `--exp` | Nội dung | Kết quả (trong thư mục kết quả) |
|---|---|---|---|
| E0 | `predict` | Chạy toàn pipeline, ghi dự đoán từng ảnh | `predictions/localization.csv`, `predictions/segmentation.csv` (giữa kỳ), `predictions/segmentation_final.csv` (cuối kỳ) |
| E1 | `color` | Độ tách biển/nền của 7 kênh màu (xám, H, S, V, L, a, b), trên tune | `tables/e1_color.csv`, `figures/e1_hist.png` |
| E2 | `filters` | Bộ lọc nhiễu: none, gaussian, median, bilateral | `tables/e2_filters.csv` |
| E3 | `localization` | Định vị: điểm heuristic (`edge`), HOG + SVM (`edge_svm`); cuối kỳ: chỉ màu (`color`), cạnh + màu có xếp hạng lại (`ranked`) | `tables/e3_localization.csv` |
| E4 | `rectify` | Cắt theo bbox và nắn theo 4 góc, trên định vị giữa kỳ và `ranked` | `tables/e4_rectify.csv` |
| E5 | `binarize` | Nhị phân hóa: Otsu và adaptive | `tables/e5_binarize.csv` |
| E6 | `segmentation` | Tách ký tự: CCA, projection và khớp khuôn (`template`) | `tables/e6_segmentation.csv` |
| E7 | `runtime` | Thời gian từng bước của giữa kỳ và cuối kỳ, đo xen kẽ trên cùng ảnh (chạy khi máy rảnh, cắm sạc). Cuối kỳ có OCR, giữa kỳ không, nên so bằng dòng `total_no_ocr` | `tables/e7_runtime.csv`, `predictions/runtime.csv` |
| E8 | `vn_qualitative` | Ảnh biển số VN, đánh giá định tính (cần `data/vn_custom/images/`; có thêm ảnh CCPD tune thì ghi dòng đối chiếu); bảng tính trên mọi ảnh, ví dụ trong hình chỉ chọn từ nguồn ở `e8.figure_sources` (`config/default.yaml`, mặc định `kaggle_tanhphp`, Apache-2.0) | `figures/vn/*.png`, `tables/e8_vn.csv` (từng ảnh), `tables/e8_vn_groups.csv` (số ảnh theo nhóm, phần giao, tần suất lùi về `minAreaRect`) |
| E9 | `ocr` | (cuối kỳ) OCR: so mẫu NCC, kNN, SVM; có / không ràng buộc vị trí; crop gt và crop dự đoán | `tables/e9_ocr.csv`, `tables/e9_confusion.csv`, `predictions/ocr.csv` |
| E10 | `end_to_end` | (cuối kỳ) Ảnh → chuỗi biển: giữa kỳ + OCR, cuối kỳ một giả thuyết, cuối kỳ đầy đủ; với `test_ck` thêm báo nhầm trên ảnh không biển | `tables/e10_end_to_end.csv`, `tables/e10_no_plate.csv`, `predictions/end_to_end.csv`, `figures/e10_examples.png` |
| E11 | `sensitivity` | (cuối kỳ) Độ nhạy theo cỡ biển, độ nghiêng, độ sáng, độ mờ (tứ phân vị, CI 95%); chỉ đọc kết quả E10 nên phải chạy E10 cùng `--split` trước | `tables/e11_sensitivity.csv`, `tables/e11_sensitivity_diff.csv`, `figures/e11_sens_*.png` |

Thí nghiệm sau tự đọc lựa chọn tốt nhất của thí nghiệm trước: E3 dùng bộ lọc E2 chọn; E0, E4, E7, E8 dùng bộ lọc và phương pháp định vị mà E2, E3 chọn (E3 chỉ chọn giữa `edge` và `edge_svm`); thiếu bảng thì tự chạy lại. E5, E6 đọc kết quả của E0. Bước phân tích lỗi chạy một lần cho ba cấu hình (giữa kỳ + CCA, giữa kỳ + projection, cuối kỳ), chấm bằng cả hai khuôn: `tables/triage_compare*.csv`, `triage_transition.csv` (ảnh đổi bước lỗi thế nào), `triage_reading.csv` (vẫn đọc đúng biển hay không), `failures/cuoi_ky/<bước lỗi>/`, `figures/triage_compare.png`. Các file `triage_*.csv` còn lại, `failures/<bước lỗi>/` và `figures/triage_stages.png` là của cấu hình giữa kỳ + CCA với khuôn giữa kỳ.

**Đổi phương pháp trong pipeline đầy đủ (cuối kỳ):** `experiments/try_methods.py` thay cách nhị phân, tách, đọc ký tự, thử để máy tự chọn cách tin cậy nhất và thử bắt kNN và SVM đọc trùng nhau. Chạy trên tune và 423 ảnh train-ck không dùng để huấn luyện OCR (val), không chạy trên test, không đổi pipeline mặc định. Kết quả ở `results/tune/try_methods/`:

```bash
python experiments/try_methods.py --split tune
python experiments/try_methods.py --split val --mask 423     # thêm 423 ảnh đã xóa biển để đếm báo nhầm
```

Mỗi tiến trình cần khoảng 650 MB RAM; máy ít RAM thì thêm `--workers 2`.

**Giao diện demo (cuối kỳ):** ba nút tình huống (ảnh tune) đặt giữa kỳ cạnh cuối kỳ, hoặc đọc một lần cạnh có thử lại, rồi xem 4 góc biển trên ảnh, biển đã nắn, 7 ô ký tự, chuỗi đọc được kèm độ tin cậy và log JSON. Dưới mỗi ảnh là sơ đồ pipeline của cột đó (định vị, nắn, nhị phân, tách, đọc, ngưỡng nhận), mỗi ô ghi phương pháp đang dùng, ô khác bộ cuối kỳ được tô màu. Bên dưới có 43 ảnh mẫu chia sáu nhóm (ảnh thường, nghiêng, mờ, tối hoặc chói, cảnh khó, biển Việt Nam), mỗi ảnh ghi sẵn đọc đúng, từ chối hay đọc sai; bấm là đọc. Mục "Thử ảnh khác hoặc đổi phương pháp" để tải ảnh lên, đổi phương pháp từng khâu (khâu nắn mặc định "Tự động": thử nhiều cách, giữ kết quả tin cậy nhất; chọn một cách thì chỉ chạy cách đó). Chạy trên máy, không cần mạng. Cần `models/ranker.joblib`, `ocr_knn.joblib`, `ocr_template.joblib` (lệnh dựng ở trên), thêm `svm.joblib` để hiện cột giữa kỳ (thiếu thì trang chỉ hiện cuối kỳ):

```bash
python app/gradio_app.py    # mở http://127.0.0.1:7860
```

**Đọc cả lô ảnh (cuối kỳ):** giao diện và chế độ lô cùng gọi `lpr.pipeline.run_pipeline` (định vị → nắn → tách → OCR). Mặc định pipeline **chọn giả thuyết** (`pipeline.hypotheses` trong config): đọc 2 ứng viên đầu × 3 cách nắn, giữ kết quả có độ tin cậy OCR cao nhất, dừng sớm khi đã đủ chắc. Mỗi ảnh ghi trạng thái (`ok` / `rejected` / `bad_segmentation` / `no_plate`), chuỗi, độ tin cậy, điểm định vị, bbox, quad, thời gian từng khâu; chạy theo split có nhãn thì thêm cột đúng/sai và file tóm tắt có plate acc + CI 95%:

```bash
python experiments/batch_read.py --dir <thư mục ảnh> --out results/batch/demo     # ra demo.csv, demo.jsonl, demo_summary.json
python experiments/batch_read.py --split tune --out results/batch/tune
```

**Notebook kết quả cuối kỳ:** `notebooks/03_ket_qua_cuoi_ky.ipynb` đọc các bảng CSV, chạy pipeline trên 4 ảnh tune và tự so các số chính trong báo cáo với CSV. Notebook không chạy lại test. Bảng giữa kỳ đọc từ `results/tables/`, bảng cuối kỳ từ `results/tune/`, `results/test_gk/`, `results/test_ck/`; bảng chưa có thì ghi "chưa có". Kết quả test ghi vào đúng thư mục khi chạy `run_all.py` với `config/test_gk.yaml` hoặc `config/test_ck.yaml` (bước 4 ở trên). Riêng tune: tạo một file config gồm `base: <đường dẫn tới default.yaml>` và `paths: {results: results/tune}`, rồi chạy với `--split tune --config <file đó>`. Chạy lại notebook:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_ket_qua_cuoi_ky.ipynb
```

**Notebook demo giữa kỳ:** `notebooks/02_pipeline_demo.ipynb` minh họa từng bước trên 4 ảnh test cố định và đã lưu sẵn output. Muốn chạy lại cần có `data/ccpd_subset/`, `models/svm.joblib` và Jupyter (`pip install jupyter`):

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_pipeline_demo.ipynb
```

## 6. Ảnh kết quả minh họa

- `notebooks/02_pipeline_demo.ipynb`: từng bước trên 4 ảnh test (tiền xử lý, bản đồ cạnh và hình thái học, ứng viên, xếp hạng bằng SVM, nắn, nhị phân hóa, hộp ký tự).
- `report/figures/morph_steps.png`, `morph_open.png`: ảnh cạnh, đóng, mở, lọc trên một biển nghiêng và một biển nhỏ; phần bị phép mở 2×2 và 3×3 xóa (tune).
- `report/figures/blur_0013.png`: đủ 7 hộp nhưng chỉ một vị trí khớp khuôn.
- `report/figures/e5_binarize.jpg`: Otsu và adaptive trên ảnh biển, kèm hộp ký tự và khuôn 7 vị trí.
- `report/figures/e6_segment.png`: tách ký tự bằng CCA, projection và khuôn 7 ô (tune).
- `report/figures/grid_loc_no_candidate.jpg`, `grid_loc_rank.jpg`, `grid_rectify.jpg`, `grid_segment_count.jpg`, `grid_segment_position.jpg`: các bước xử lý của 5 ảnh test, mỗi ảnh lỗi ở một bước.
- `report/figures/e8_cases.jpg`: năm ca tiêu biểu trên biển VN; hộp thật (xanh lá), ứng viên top-1 (đỏ) và hộp ký tự.

Sau khi chạy, ảnh mới nằm trong `figures/` và `failures/<bước lỗi>/` của thư mục kết quả (`results/`, `results/test_gk/` hoặc `results/test_ck/`, tùy config).

## 7. Giấy phép và quyền riêng tư

Chi tiết ở mục "Pháp lý và quyền riêng tư trong xử lý dữ liệu", chương 1 của báo cáo.

- Giấy phép nguồn: kho mã CCPD dùng giấy phép MIT, ảnh chỉ dùng cho học tập và nghiên cứu. Bộ Kaggle `tanhphp/vietnamese-license-plates` khai báo Apache 2.0. Bộ `duydieunguyen/licenseplates` khai báo giấy phép "Unknown" và ảnh crawl Brave gắn nhãn `internal_only`, nên hai nguồn này chỉ dùng nội bộ. Nguồn và giấy phép từng ảnh VN ghi trong `data/vn_custom/sources.csv`.
- Biển số và hình ảnh cá nhân được coi là dữ liệu cá nhân theo Luật Bảo vệ dữ liệu cá nhân 91/2025/QH15 và Nghị định 356/2025/NĐ-CP (hiệu lực từ 01/01/2026). Dự án xử lý ảnh biển số như dữ liệu có thể nhận dạng được.
- Ảnh gốc (`data/raw/`, `data/ccpd_subset/`, `data/ccpd_extra/`, `data/vn_custom/images/`, `data/vn_custom/candidates/`) nằm trong `.gitignore`, không đưa lên GitHub. Repo chỉ giữ mã nguồn, nhãn CSV và metadata, cùng một số ảnh minh họa trong báo cáo, slide và notebook. Link Drive ở mục 3.1 chỉ người trong tên miền HUS mở được (gồm giảng viên), dùng để kiểm tra bài.
- Thí nghiệm trên ảnh VN (E8) dừng ở bước tách ký tự, không chạy OCR, nên không sinh chuỗi biển số cho ảnh VN.
