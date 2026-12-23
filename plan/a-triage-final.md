# Triage cho projection và pipeline cuối kỳ (#66)

impact: trả lời góp ý của thầy về phân tích lỗi, có bảng trước/sau · conf 8/10

Nhánh `final/a-triage-final`, xếp trên `final/a-results-per-split` (#77).

- [x] E10 ghi thêm `seg_ok_gk`, `n_boxes` để chấm cuối kỳ bằng cả hai khuôn mà không chạy lại
- [x] `triage_failures.py`: ba cấu hình, hai khuôn, một ngưỡng; nhận `--split test_ck`, ảnh nhiều nhãn
- [x] Bảng giữa kỳ trùng hẳn code cũ trên tune (CCA, 5 bảng) và cùng số đếm (projection)
- [x] Xem lưới ảnh trước khi viết nguyên nhân
- [x] Test, notes, báo cáo (số tune, ô chờ số test), README
- [x] Diễn tập nhánh `test_ck` bằng 12 ảnh tune, không đọc tập test
- [ ] Mốc 3: chạy trên `test` và `test_ck`, điền số
