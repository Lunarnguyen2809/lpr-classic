# E3, E4, E6: thêm phương pháp cuối kỳ và số toàn quy trình (#64)

impact: lần chạy test duy nhất ở Mốc 3 có đủ dòng trước/sau · conf 8/10

Nhánh `final/a-e3-e4-e6`, tách từ `main` sau khi merge #62, #63. Chỉ chạy trên tune.

- [x] Ghim dòng giữa kỳ về đúng cấu hình đã báo cáo: config mặc định giờ là `quad_method: lines` và khuôn chấm mới, nên nếu không ghim thì dòng "giữa kỳ" thành cấu hình lai
- [x] Thêm cột `all_correct_gk` (khuôn giữa kỳ) để đối chiếu với số đã báo cáo
- [x] E3: thêm `color`, `ranked`; `chosen` vẫn chỉ chọn trong hai phương pháp giữa kỳ
- [x] E4: thêm định vị `ranked` × `bbox` / `approxpoly` / `lines` × `cca` / `template`
- [x] E6: thêm `template` trên crop gt và ba bộ tách trên crop cuối kỳ
- [x] `make_figures.py` chỉ lấy dòng giữa kỳ cho bảng E4 cũ; `triage_failures.py` dùng cùng cấu hình đã ghim
- [x] Test, chạy thử E0/E3/E4/E6 trên tune, đối chiếu với E10
- [x] SPEC, README, notes
- [x] Gate độc lập: lần 1 FAIL (E6 và triage dùng lại file dự đoán của code cũ), đã sửa; lần 2 PASS
- [x] Commit, push, PR
