# Kế hoạch cuối kỳ — lpr-classic (Project 9)

Lập 2026-12-21, sửa 2026-12-21 (bỏ học sâu, nâng mục tiêu số). Căn cứ: đề `CV_20_Project_2026_English.pdf` (Project 9 + General Requirements), số giữa kỳ (báo cáo ch3–ch4, `notes.md`).

> **Ràng buộc:** chỉ xử lý ảnh + học máy cổ điển (HOG, SVM, kNN, template). **Không** YOLO/CNN/Tesseract (Tesseract ≥4 là LSTM) / EasyOCR.
> **Khung thời gian:** lịch ban đầu 14 ngày, 22/12/2026 → 04/01/2027. **Hạn mới theo thông báo của thầy (23/12): nộp trước 12:00 ngày 27/12/2026, thi 08:00 ngày 28/12/2026** (issue #72). Mỗi việc ≤ nửa ngày, có điều kiện "xong khi" đo được.
> **Mốc so sánh:** tag `v-midterm` = số giữa kỳ. Mọi số cuối kỳ báo cáo dạng *giữa kỳ → cuối kỳ*.

## 0. Dữ liệu cuối kỳ (phương án A, chốt 2026-12-21)

| Tập | Số ảnh | Thành phần | Dùng cho |
|---|---|---|---|
| tune (cũ) | 198 | 5 nhóm giữa kỳ | chọn tham số, thêm vào train |
| **train-ck** (mới) | 3000 | base 1500 + 7 nhóm khó, mỗi nhóm 238–269 ảnh theo nhãn (challenge, tilt, fn, blur, db, rotate, weather) | huấn luyện SVM định vị + OCR, chọn tham số |
| **test-gk** (cũ) | 462 | base 350 + 4 nhóm × 28 | so giữa kỳ → cuối kỳ, cùng tập |
| **test-ck** (mới) | 2012 | base 800 + 7 nhóm khó × ≥185 (đếm theo nhãn, ảnh có thể mang 2+ nhãn) + np 150 | **số chính cuối kỳ**, CI nhóm khó ±~7%, phân tích low-res (fn), night/reflection (db, weather), tilt (tilt, rotate), báo nhầm (np) |

Nguồn: `CCPD2019.tar.xz` (13.2 GB, đã có ở `~/Downloads`). Bước 1 `scripts/extract_pool.py` trích pool theo băm md5 tên file, loại 660 ảnh cũ → `C:/Users/chous/datasets/ccpd2019_pool` (ngoài OneDrive). Bước 2 `build_extra.py` (N2) chia chính xác train-ck / test-ck, ghi `data/annotations_extra.csv` + `data/splits_extra.csv`. Không ảnh nào thuộc cả train lẫn test.

**Pool đã trích (2026-12-21, 61 phút):** 7193 file / **6585 ảnh duy nhất**, 503 MB. CCPD2019 thật có 355 013 file (base 199 996, challenge 50 003, tilt 30 216, fn 20 967, blur 20 611, db 10 132, rotate 10 053, weather 9 999, np 3 036).

⚠ **CCPD có ảnh trùng giữa các nhóm khó**: cùng tên file, cùng byte nằm ở 2–5 thư mục (vd. blur ∩ challenge, fn ∩ tilt). Trong pool 544 tên trùng; 123 bản sao của 660 ảnh cũ nằm ở nhóm khác (đã loại). 660 ảnh giữa kỳ không trùng nhau (đã kiểm), nên tune/test cũ không rò rỉ.
→ `build_extra.py` phải: (1) gộp theo tên file, mỗi ảnh mang **tập nhãn nhóm** (multi-label); (2) chia train/test theo **ảnh duy nhất**; (3) số theo nhóm tính mọi ảnh có nhãn đó (một ảnh có thể đếm ở cả blur và challenge); (4) chọn test trước theo nhóm hiếm nhất, đủ 185 ảnh/nhóm (150 chỉ ra 1802 ảnh duy nhất vì trùng nhãn), base 800, np 150; phần còn lại cho train-ck. Test đơn vị: giao train-ck ∩ test-ck ∩ 660 cũ = ∅.

✅ **Đã dựng (2026-12-21):** `data/annotations_extra.csv` + `data/splits_extra.csv` (train_ck 3000, test_ck 2012), ảnh ở `data/ccpd_extra/` (gitignore). Kiểm: 0 trùng tên và 0 trùng byte (md5) với 660 ảnh cũ, 0 trùng trong 5012 ảnh mới, mọi ảnh có biển đều có chuỗi 7 ký tự. Cột `tags` ghi tập nhãn (vd. `blur|challenge`), `subset` = nhãn hiếm nhất.

---

## 1. Painpoint (rà lại từ số giữa kỳ, test n=462 CCPD)

Pipeline giữa kỳ: `edge_svm` → quad `approxpoly` → Otsu → CCA. Chỉ **90/462 = 19.5%** ảnh đúng trọn (định vị + tách ký tự). Chưa có OCR → chưa có "đọc ra biển số".

### 1.1 Lỗi theo bước (bước nào mất bao nhiêu ảnh)

| # | Bước | Mất | Bằng chứng | Gốc rễ | Đòn bẩy cổ điển |
|---|---|---|---|---|---|
| P1 | Sinh ứng viên | 96 (20.8%) | 30 ảnh 0 ứng viên, 66 ảnh có nhưng IoU<0.5; chỉ 12 do cận diện tích | chỉ Sobel-x trên ảnh xám; mặt nạ morph dính lưới tản nhiệt / nền | **CCPD 2019 toàn biển xanh**: E1 cho b/H tách 0.65 vs gray 0.47 → thêm nguồn ứng viên theo màu |
| P2 | Xếp hạng | 19 (4.1%) | 18/19 biển đúng ở hạng 2; top-1 là logo / chữ hãng | SVM thiếu mẫu âm khó; huấn luyện 198 ảnh | mẫu âm khó + thêm đặc trưng màu, tỉ lệ xanh, số "nét đứng" vào điểm |
| P3 | Nắn | 59 (12.8%) | sai số góc nhóm lỗi 34.9 px (ok: 10.8); 152/257 ảnh top-1 đúng mà lỗi sẽ tách đúng nếu crop `gt` | `approxpoly` trên mặt nạ thô | góc từ mặt nạ màu + fit 4 cạnh (Hough / `fitLine`), tinh chỉnh bằng tối đa hoá ô nền xanh |
| P4 | Tách ký tự | 198 (42.8%) | 6 hộp do **Hán dính A** 54/123; 8 hộp do khung/viền 27/123; 105 ảnh sai cả crop `gt` | CCA không biết bố cục; mặc định vẫn CCA dù projection tốt hơn (gt 0.626) | **bố cục CCPD cố định** (7 ký tự, khe sau ký tự 2) → khớp khuôn 7 ô bằng projection, không đoán số mảnh |
| P5 | OCR | — | chưa có | — | HOG + SVM theo **ràng buộc vị trí** (ô 0 = Hán, ô 1 = chữ, ô 2–6 = chữ/số) |

### 1.2 Painpoint đánh giá / đề bài

| # | Vấn đề | Hệ quả | Xử lý |
|---|---|---|---|
| E1 | Chưa có độ đo cuối (đọc đúng biển) | không trả lời được "hệ thống dùng được không" | thêm **plate accuracy** (đúng cả 7 ký tự) + char accuracy |
| E2 | Nhóm khó 28 ảnh/nhóm, 0–3 ảnh đúng, không CI | so sánh không tin được | bootstrap CI 95%; trục liên tục (độ rộng biển px, mã nghiêng, mã mờ/sáng CCPD) — đề bắt phân tích tilt, low-res, night, reflection |
| E3 | IoU bbox ngang phạt biển nghiêng | P1 bị thổi phồng ở `tilt` | báo cả IoU đa giác |
| E4 | Dữ liệu huấn luyện ít (tune 198 ảnh → ~1.4k ký tự, Hán gần như chỉ 皖) | SVM định vị + OCR thiếu mẫu | train-ck 3000 ảnh ngoài 660 ảnh cũ (mục 0) + augment |
| E5 | Đề: visualization + confidence logging + sản phẩm chạy được | thiếu | `run_pipeline` trả score từng bước, log JSON/CSV, giao diện Gradio offline |
| E6 | Biển VN (E8) gần như thất bại | không phải trọng tâm | giữ định tính, ghi hạn chế; không tốn sức |
| E7 | Thước chấm tách ký tự `char_template_mm` (khuôn mm theo chuẩn biển) lệch phải 2.5–5 px so với chữ thật trên crop gt | hộp đúng chữ vẫn bị chấm trượt ở ô phải; template 7/7 bị chấm 0.778 | ✅ 22/12: đo lại trên train-ck (`calibrate_char_template.py`), khuôn cũ giữ ở `char_template_mm_gk` để đối chiếu; template 0.778 → 0.874, projection 0.520 → 0.581, CCA 0.475 → 0.520 (tune, crop gt) |

### 1.3 Quy trình nhóm

| # | Vấn đề | Xử lý |
|---|---|---|
| Q1 | Giữa kỳ việc dồn một phía | mỗi ngày cả hai có việc; mỗi người hiểu được mọi bước khi bị hỏi |
| Q2 | Thuyết trình giữa kỳ nói ~5.9 âm tiết/s | kịch bản ≤ 3 âm tiết/s, tập bấm giờ 2 lần |
| Q3 | Số lệch giữa CSV / báo cáo / slide dễ xảy ra | bảng `.tex` sinh từ CSV; khoá số ở Mốc 3 |
| Q4 | OneDrive chậm, Overleaf biên dịch tay | worktree tạm ở scratchpad; chạy dài để nền |

---

## 2. Mục tiêu cuối kỳ (đo trên test-ck 2012; test-gk 462 để so giữa kỳ)

| Chỉ số | Giữa kỳ | **Mục tiêu** | Mức "đạt tối thiểu" |
|---|---|---|---|
| Định vị R@1 (IoU ≥ 0.5), ALL | 0.751 | **≥ 0.90** | 0.85 |
| Định vị R@1, `base` | 0.834 | **≥ 0.95** | 0.92 |
| Sai số góc quad, trung vị | ~16 px TB | **≤ 8 px** | ≤ 11 px |
| Tách đúng 7/7 trên crop `gt` | 0.626 (projection) | **≥ 0.90** | 0.80 |
| Đúng trọn định vị + tách (`ok`) | 0.195 | **≥ 0.65** | 0.50 |
| OCR: char acc trên crop `gt` | — | **≥ 0.95** | 0.90 |
| OCR: **plate acc đầu-cuối** (ảnh → chuỗi 7 ký tự đúng) | — | **≥ 0.60** (base ≥ 0.70) | 0.45 |
| Thời gian / ảnh | 140 ms | ≤ 250 ms | ≤ 400 ms |

Mọi số kèm CI 95% bootstrap. Không tune trên test: chọn tham số trên tune (hoặc tập train thêm), test chạy **một lần** ở Mốc 3.

So sánh bắt buộc của đề (≥ 2 phương pháp cổ điển mỗi khâu):

- **Định vị:** `edge` vs `color` vs `edge ∪ color + SVM` (đề xuất chính).
- **Nắn:** `approxpoly` vs `color-corner + line-fit`.
- **Tách:** CCA vs projection vs **khớp khuôn 7 ô**.
- **OCR:** template matching (NCC) vs kNN vs **HOG + SVM** (có / không ràng buộc vị trí).

---

## 3. Luồng mới

```text
ảnh ─► preprocess (resize 800, CLAHE)
   ├─► ứng viên edge (Sobel-x + morph, như cũ)
   └─► ứng viên màu (HSV H∈[100,130], S,V đủ cao | Lab b thấp → morph → contour)
        └─► gộp + NMS ─► điểm = SVM(HOG) + tỉ lệ xanh + tỉ lệ cạnh ─► top-1 (+ score)
              └─► quad: góc từ mặt nạ xanh trong ROI mở rộng, fit 4 cạnh, fallback approxpoly
                    └─► warp 220×70 ─► nhị phân (Otsu trên kênh tương phản tốt nhất: S hoặc 255−b)
                          └─► khớp khuôn 7 ô: projection dọc + quét lệch/scale khuôn, tối đa hoá điểm phân tách
                                └─► OCR từng ô: HOG(32×16) → SVM theo nhóm vị trí ─► chuỗi + xác suất
                                      └─► confidence = min(score định vị, min xác suất ký tự) ─► log JSON/CSV + hình
```

Quy tắc: thêm hàm mới (`localize_color`, `quad_color`, `segment_template`, `ocr_*`), **không đổi chữ ký hàm SPEC cũ** để test cũ không vỡ; chọn phương pháp qua `config/default.yaml`.

---

## 4. Lịch

Lịch 14 ngày ban đầu, các ngày từ Mốc 3 trở đi đã dời theo hạn mới 27/12. Ngày của việc đã xong giữ nguyên để tra cứu.

**CA** = Châu Anh, **B** = Bích. ◆ = mốc kiểm; chưa đạt thì xử lý ở cột "Nếu trượt" trước khi đi tiếp.

### Giai đoạn 1 — nền đo + dữ liệu (N1–N2)

| Ngày | Người | Việc | Xong khi |
|---|---|---|---|
| N1 T3 22/12 | CA | Tag `v-midterm`; mở issue C1–C7 (mục 5); nhánh `final/*` | issue có người |
| N1 | CA | ✅ `evaluate.py`: `plate_correct`, `char_accuracy`, `poly_iou`, `bootstrap_ci` | 4 test mới pass |
| N5 | CA | ✅ **C2b** nối vào `run_all`: cột `iou_poly`, R@1 + CI + R@1 đa giác (E2/E3), CI `all_correct` (E4–E6), nhóm fn/rotate/weather, `--split test_ck`, `load_records(cfg, "train_ck"/"test_ck")` | 4 test mới; chạy thử E3 tune 30 ảnh ra đủ cột |
| N1 | B | ✅ không cần: `lpr.data.ccpd.parse_ccpd_filename` + `decode_plate` đã giải mã chuỗi (cột `text`) | — |
| N1 | CA | ✅ đã chạy nền: `extract_pool.py` trích pool từ `CCPD2019.tar.xz` | `POOL_INFO.json` có số mỗi nhóm |
| N2 T4 23/12 | CA | ✅ `build_extra.py`: chọn theo băm → train-ck 3000 / test-ck 2012 (mục 0), copy vào `data/ccpd_extra/{train_ck,test_ck}/<nhóm>/`, ghi `annotations_extra.csv` + `splits_extra.csv`; test kiểm không trùng | 0 ảnh trùng giữa train-ck, test-ck, 660 cũ |
| N2 | B | ✅ Cắt ký tự từ quad `gt` của train-ck + tune (warp + chia theo khuôn) → `data/chars/` có nhãn (`build_chars.py`; dựng ảnh bằng `fetch_extra.py`) | ✅ train 36 078 / val 2961 / tune 1386 ký tự; soát lưới 50 ký tự val |

### Giai đoạn 2 — định vị + nắn (N3–N6)

| Ngày | Người | Việc | Xong khi |
|---|---|---|---|
| N3 T5 24/12 | CA | ✅ **C1a** `localize_color` + `localize_edge_color` (HSV 2 mức + mặt nạ chuyển tiếp xanh–trắng) | train-ck 500: R@pool 0.736 → 0.888, xem `notes.md` |
| N3 | B | ✅ **C3a** khuôn 7 ô CCPD đo từ crop `gt` tune → `segment.template` (lệch trái ~4 px so `char_template_mm`) | ✅ khuôn + `c3a_template_overlay.png` |
| N4 T6 25/12 | CA | ✅ **C1b** `localize/ranker.py` + `train_ranker.py`: HOG ⊕ màu ⊕ hình học, SVM RBF, học trên ứng viên của pipeline (mẫu âm khó thật), CV theo ảnh | ✅ tune R@1 0.687 → **0.909** (trần 0.924); CV train-ck 0.872 (trần 0.886) |
| N4 | B | ✅ **C3b** `segment_template`: quét dịch ±10 px, scale 0.9–1.1, điểm tam giác trong ô − khe | ⚠ crop `gt` tune 7/7 **0.778** (projection 0.520) < 0.85 chấm bằng khuôn giữa kỳ; ✅ chấm bằng thước E7: **0.874** (projection 0.581), xem `notes.md` E7 |
| N5 T7 26/12 | CA | ✅ **C2a** `quad_method: lines`: Otsu "độ xanh" (255−b) trong vùng nới 20%, fit Huber 4 cạnh (đoạn giữa), bù lệch viền trắng hiệu chỉnh trên train-ck; lùi approxpoly | tune trung vị 12.9 → **8.4 px** (base 6.8), train-ck 14.4 → 9.1; ≤ 8 px 13% → 43% (đạt mức tối thiểu ≤ 11, sát mục tiêu 8) |
| N5 | B | ✅ **C3c** nhị phân: so Otsu gray / S / 255−b / adaptive trên crop `gt` tune | ✅ chọn Otsu gray (template 0.778, adaptive 0.763, S 0.495, 255−b 0.359) |
| N6 CN 27/12 | CA | ✅ **C1c** sinh ứng viên: gray-world, màu 2 tỉ lệ, cạnh trên ảnh gamma khi chói, H từ 88; xếp hạng huấn luyện lại. Còn: Platt (để C5a) | ✅ R@pool train-ck 0.886 → 0.926 (db 0.685 → 0.827, fn 0.729 → 0.833); R@1 CV 0.904, tune 0.924. ⚠ 490 ms/ảnh → 23/12 tối ưu cả pipeline nhanh ~3 lần, kết quả không đổi (`plan/a-toc-do.md`); ms tuyệt đối còn đo lại khi máy rảnh |
| N6 | B | ✅ **C3d** khớp khuôn trên crop **pred** (tune): luôn 7 hộp (Hán dính A, khung viền không đổi số hộp) | ✅ plate acc pred: template 0.586 vs CCA 0.439, projection 0.439 |
| N6 | chung | ◆ **Mốc 1 (tune):** R@1 ≥ 0.88, góc ≤ 8 px, tách `gt` ≥ 0.85 | Nếu trượt: dồn N7 sửa khâu kém nhất, OCR lùi nửa ngày. **22/12:** R@1 0.924 ✅, góc trung vị 8.4 px (sát), tách gt 0.874 ✅ (thước E7) |

### Giai đoạn 3 — OCR + tích hợp (N7–N9)

| Ngày | Người | Việc | Xong khi |
|---|---|---|---|
| N7 T2 28/12 | B | ✅ **C4a** OCR baseline: template NCC + kNN (HOG) trên `data/chars/` (`src/lpr/ocr.py`) | ✅ char acc val: kNN 0.885, template 0.693 (có ràng buộc) |
| N7 | CA | ✅ **C4b** `CharClassifier("svm")`: SVC RBF trên HOG, ràng buộc vị trí, softmax có temperature hiệu chỉnh trên val; so Linear SVM, đặc trưng giàu hơn. **Giữ kNN mặc định**: SVM hơn ở crop gt nhưng không hơn đầu-cuối, độ tin cậy kém để từ chối, chậm 20× | ⚠ char acc val 0.904 (kNN 0.885), **chưa đạt 0.95**; đầu-cuối tune pred 0.581 (kNN 0.586) |
| N8 T3 29/12 | B | ✅ **C4c** đo OCR trên crop `gt` + `pred` tune, bảng nhầm lẫn | ✅ `c4_confusion_*.csv`; top: 皖→京, 7/2/3→1, 3→5, 0→D |
| N8 | CA | ✅ **C5a** `lpr/pipeline.py`: `run_pipeline` + `to_log` + `load_models`; Gradio gọi qua đây (làm sớm 22/12). Platt chưa làm: confidence = min xác suất ký tự, điểm định vị ghi thô | ✅ 6 test; batch tune khớp đúng bảng `eval_plate_ocr` của B: plate acc 0.586 [0.51, 0.65], nhận 73%, đúng/nhận 0.80 |
| N9 T4 30/12 | CA | ✅ **C5b** `run_all.py`: E9 OCR, E10 đầu-cuối; CSV + hình chồng kết quả (làm sớm 23/12) | ✅ tune ~4,5 phút; plate acc 0.278 (giữa kỳ + OCR) → 0.672 |
| trước Mốc 3 | CA | ✅ E3 (`color`, `ranked`), E4 (nắn `lines` trên `ranked`), E6 (`template`) xong 23/12 (#64). ✅ E7 có thời gian pipeline cuối kỳ, đo thử trên tune 23/12 (#65); đo chính thức ở Mốc 3, cắm sạc và để Power mode = Best performance | bảng tune có đủ dòng giữa kỳ và cuối kỳ |
| N9 | B | ✅ **C4d** ràng buộc nhóm vị trí + ngưỡng từ chối `ocr.reject_threshold: 0.3` | ✅ pred: ràng buộc 0.551 → 0.586; ngưỡng 0.3 từ chối 27%, ảnh nhận đúng 0.80. 22/12 chọn lại **0.5** khi có chọn giả thuyết: nhận 75%, đúng 0.88 |
| N9 | chung | ◆ **Mốc 2 (tune):** plate acc đầu-cuối ≥ 0.65 | Nếu trượt: xem triage mới, sửa khâu mất nhiều nhất trong N10 sáng. **21/12 (B): 0.586 [0.51, 0.65], chưa đạt**; mất chủ yếu ở quad pred (34 ảnh, sai số góc trung vị 21.0 px), xem `notes.md` C3d. ✅ **22/12 (CA): 0.672 [0.606, 0.737], đạt** nhờ chọn giả thuyết (2 ứng viên × 3 cách nắn, giữ confidence OCR cao nhất, dừng sớm ở 0.9); train-ck 400 ảnh 0.537 → 0.610 |

### Giai đoạn 4 — chạy test, phân tích, sản phẩm (N10–N11)

| Ngày | Người | Việc | Xong khi |
|---|---|---|---|
| tối 25/12 | chung | ◆ **Mốc 3: khoá code + config**, chạy test **một lần**: E3–E11 + triage mới + `check_ruler.py --final` (hộp 2D trên 30 biển). Mỗi tập test một config: `test_gk.yaml`, `test_ck.yaml`. Script tự kiểm đủ model trước khi chạy; nếu vẫn bị dừng giữa chừng thì chỉ chạy tiếp các `--exp` còn lại, không chạy lại `all`. Cắm sạc, Best performance, không dùng máy (E7 đo thời gian trong lượt này). Triage chạy sau E0 và E10 trên cả hai tập | CSV trong `results/test_gk`, `results/test_ck`; `ruler_*.csv` của `check_ruler.py` trong `results/tables`; tag `v-final-run` |
| N10 | B | ✅ **C6a** `run_all.py --exp sensitivity` (E11, làm sớm 23/12): R@1, `ok`, plate acc theo độ rộng biển px, độ nghiêng (tính từ quad vì mã CCPD không xếp thứ tự được), mã sáng, mã mờ (tứ phân vị) + CI. Mốc 3: chạy lại sau E10 trên test | ✅ 4 hình trên tune; nhóm mờ nhất 0.38 so với ~0.77 (lẫn với nhóm ảnh khó) |
| N10 | CA | ✅ (tune, 24/12, #66) **C6b** triage trước/sau (giữa kỳ → cuối kỳ), lưới ảnh lỗi mỗi bước | bảng + 5 lưới |
| N11 T6 1/1 | B | ✅ **C5c** Gradio offline (`app/gradio_app.py`, làm sớm 22/12): upload → khung, quad, crop nắn, hộp ký tự, chuỗi, score, log JSON; chọn phương pháp từng khâu. Gọi `run_pipeline`; khâu nắn có "Tự động" | ✅ 7 ảnh mẫu tune: 6 đọc đúng, 1 bị từ chối |
| N11 | CA | ✅ **C5d** `experiments/batch_read.py` (thư mục hoặc split → CSV + JSONL + tóm tắt); còn: video demo 60 s dự phòng | ✅ tune 198 ảnh; video chưa |

### Giai đoạn 5 — báo cáo, slide, nộp (N12–N14)

| Ngày | Người | Việc | Xong khi |
|---|---|---|---|
| 26/12 | chung | Báo cáo: phương pháp mới theo luồng mục 3; bảng `.tex` sinh từ CSV; quyền riêng tư giữ. 23/12 (B): nháp phần của B ở `ch2b_cuoiky.tex`, `ch3b_cuoiky.tex`, xem `plan/bao-cao-cuoi-ki-b.md` | ch2–ch3 xong |
| N12 | chung | Báo cáo: triage trước/sau, sensitivity, nhầm lẫn OCR, hạn chế, hướng phát triển | ch4 + kết luận xong |
| 26/12 | chung | Slide ≤ 20 chính theo luồng + 1 slide demo; notebook + `ketqua.txt`; zip < 5 MB + `pytest` pass | đủ file nộp |
| N13 | chung | Review độc lập: CSV = báo cáo = slide = ketqua.txt; không code trong báo cáo/slide; tập lần 1 | danh sách lệch = 0 |
| sáng 27/12 | chung | Sửa theo review; Overleaf bản cuối; tập lần 2 + hỏi chéo | nộp + link GitHub |

---

## 5. Issue

| Issue | Việc | Người |
|---|---|---|
| C1 (#46) | định vị: `localize_color`, gộp, SVM retrain + mẫu âm khó, điểm/xác suất | CA |
| C2 (#47) | nắn: `quad_color` + line-fit | CA |
| C3 (#48) | tách: khuôn 7 ô, nhị phân theo kênh, Hán–A | B |
| C4 (#49) | OCR: dữ liệu ký tự, template/kNN/SVM, hậu xử lý, từ chối | B (C4b: CA) |
| C5 (#50) | `run_pipeline`, E9/E10, Gradio, batch log | chung |
| C6 (#51) | sensitivity + triage trước/sau | chung |
| C7 (#52) | báo cáo, slide, bộ nộp | chung |

Phụ thuộc: N2 (dữ liệu) → C1/C4; C2 → C3d → C4c → C5b. Mốc 3 sau đó không sửa code.

---

## 6. Rủi ro

| Rủi ro | Dấu hiệu | Ứng phó |
|---|---|---|
| Pool thiếu ảnh ở nhóm nhỏ (np, db) | `POOL_INFO.json` < số cần | giảm test-ck nhóm đó, ghi rõ số thật |
| Màu không cứu nhóm `db` / `challenge` (tối, chói) | R@1 nhóm khó < 0.6 | CLAHE trên V trước mặt nạ; ngưỡng S/V thích nghi theo histogram ảnh; báo trung thực |
| Khuôn 7 ô lệch do nắn sai | tách `pred` << `gt` | quét khuôn rộng hơn; dùng mép trên/dưới ký tự để tinh chỉnh quad lần 2 |
| Ký tự Hán ít lớp (hầu hết 皖) | acc Hán ảo cao | báo riêng acc 6 ký tự Latin; ghi hạn chế |
| Overfit tune | tune cao, test thấp | chọn tham số trên tập train thêm / CV theo ảnh; test chạy một lần |
| Trễ > 1 ngày | Mốc 1 trượt | cắt theo thứ tự: template OCR baseline → Platt → batch mode; giữ C1, C2, C3, C4b, C5a |

## 7. Câu hỏi mở

Không còn. Hạn nộp 12:00 ngày 27/12/2026, thi 08:00 ngày 28/12/2026.
