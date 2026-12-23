# Tối ưu tốc độ pipeline (CA), 2026-12-23

Nhánh `final/a-speed` từ `main` (sau #58). Mục tiêu: ≤ 400 ms/ảnh (tối thiểu), cố ≤ 250 ms (`plan/cuoi-ki.md` mục 2).
Ràng buộc: kết quả không đổi (chuỗi, ứng viên, quad, hộp ký tự) nên không phải huấn luyện lại ranker / OCR;
kiểm trên tune 198 + train-ck 250 ảnh, không chạm test-gk / test-ck.

- [x] Đo baseline: 66 ảnh tune, một tiến trình: TB 708 ms, trung vị 622, p90 1066; lưu kết quả chuẩn 448 ảnh
- [x] Khoá cache `eval_plate_ocr` tính cả code định vị / nắn (góp ý #58) + thông báo đúng lý do
- [x] kNN OCR: tích ma trận thay `KNeighborsClassifier.predict_proba`
- [x] `fit_template`: quét khuôn bằng ma trận dựng sẵn
- [x] Ranker: hàm quyết định RBF bằng numpy
- [x] `filter_candidates`: loại theo hình học trước khi tính đặc trưng pixel
- [x] `gray_world` bằng LUT (giữ trung bình float32 cũ); bilateral chia dải chạy song song
- [x] So kết quả với bản cũ trên 448 ảnh; test đơn vị so cách nhanh với cách gốc
- [x] pytest, notes.md, README, plan/cuoi-ki.md; gate
- [x] Đo lại khi cắm sạc: cũ ~1360 ms, mới ~490 ms (~2.8 lần); máy đang chậm hơn đầu phiên (708 ms)
- [ ] Đo lại khi máy rảnh để chốt mục tiêu 400 / 250 ms
- [x] Commit, PR
