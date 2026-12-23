# Phần B (Bích) cuối kỳ — tách ký tự + OCR cổ điển

Lập 2026-12-21. Nhánh `final/b-segment-ocr` (từ `final/data-metrics`). Căn cứ: `plan/cuoi-ki.md` mục 3–4, issue #48 (C3), #49 (C4).

impact: tách ký tự là khâu mất nhiều nhất giữa kỳ (P4, 42.8%), OCR chưa có → hai khâu quyết định plate acc cuối kỳ.

## Quy ước dữ liệu

- Chọn tham số trên **tune** (198) và **train-ck** (3000). Không chạm test-gk / test-ck (chạy một lần ở Mốc 3).
- OCR học trên train-ck; **val** = 15% ảnh train-ck chọn theo băm md5 `image_id` (tách theo ảnh, không theo ký tự).
- tune **không** đưa vào huấn luyện OCR, để Mốc 2 (plate acc đầu-cuối tune) không bị rò.
- Ký tự cắt bằng `segment_template` trên crop warp từ quad `gt`; nhãn = ký tự thứ i của chuỗi biển.

## Checklist

- [x] 0. `scripts/fetch_extra.py`: dựng lại `data/ccpd_extra/` (5012 ảnh) từ `CCPD2019.tar.xz` trên máy B
- [x] C3a. Đo khuôn 7 ô từ crop `gt` tune (profile cột trung bình) → `segment.template` trong config + hình chồng khuôn 20 crop
- [x] C3b. `segment_template(binary, cfg)`: quét dịch ±10 px, scale 0.9–1.1, điểm = projection trong ô − trong khe; co hộp theo y; test đơn vị
- [x] C3c. So nhị phân Otsu gray / S / 255−b / adaptive trên crop `gt` tune (CCA, projection, template) → chọn kênh, ghi `notes.md`
- [x] N2-B. `scripts/build_chars.py` → `data/chars/chars_{train,val,tune}.npz` + bảng đếm lớp + lưới soát 50 ký tự
- [x] C4a. `src/lpr/ocr.py`: đặc trưng HOG, template NCC, kNN; ràng buộc nhóm vị trí (Hán / chữ / chữ-số); test đơn vị
- [x] C4c. Đo OCR trên crop `gt` tune (+ val), bảng nhầm lẫn, top-5 cặp nhầm
- [x] C3d. Chạy tách + OCR trên crop **pred** tune (localize CA + quad lines), so CCA/projection/template
- [x] C4d. Luật hậu xử lý theo vị trí + ngưỡng từ chối; plate acc tune trước/sau, tỉ lệ từ chối
- [x] `pytest -q` pass (250); README, `notes.md`, `plan/cuoi-ki.md` cập nhật; gate độc lập
- [x] Commit trên nhánh, push + PR #53
- [x] C5c. `app/gradio_app.py` + `tests/test_gradio_app.py`, nhánh `final/b-gradio` (xếp trên PR #53): `analyze` nối các bước, 6 ảnh mẫu tune, kiểm trên trình duyệt
- [x] C5c: commit, push + PR xếp trên PR #53
- [x] Sửa sau merge (nhánh `final/b-fix-app`): chọn một cách nắn thì chỉ chạy cách đó + "Tự động" trong app; ngưỡng từ chối 0.5; thêm ảnh mẫu bị từ chối; cache `eval_plate_ocr` kiểm config/model; `build_chars` dùng `load_records`
- [x] Sửa sau merge: commit, push + PR vào `main`
- [x] C6a. E11 `--exp sensitivity` trong `run_all.py` + `tests/test_sensitivity.py`, nhánh `final/b-sensitivity` (xếp trên PR #60), chạy trên tune
- [x] C6a: commit, push + PR

## Chưa làm ở đây (phụ thuộc CA / Mốc 3)

- C6a: chạy lại `--exp sensitivity` trên test sau E10 ở Mốc 3 (N10).
- C4b HOG + SVM: CA đã làm (`CharClassifier("svm")`), giữ kNN làm mặc định.

## Kết quả (tune, chi tiết ở `notes.md` mục Cuối kỳ C3–C4)

- Template 7/7 crop gt 0.778 theo thước giữa kỳ; **0.874** theo thước E7 của CA (mục tiêu 0.85 đạt).
- OCR kNN có ràng buộc: char acc val 0.885 (mục tiêu 0.95 là của C4b SVM).
- Plate acc đầu-cuối tune: crop gt 0.763, crop pred **0.586** → Mốc 2 (≥ 0.65) chưa đạt với một giả thuyết; CA thêm chọn giả thuyết → **0.672**, đạt.
- Ngưỡng từ chối 0.5 (với chọn giả thuyết): nhận 75%, ảnh nhận đúng 0.88.
- C6a (tune): nhóm mờ nhất đọc đúng 0.38, còn lại ~0.77 (lẫn với nhóm ảnh khó, xem `notes.md`).
