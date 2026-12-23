# E7: đo thời gian trong một lần chạy, thêm pipeline cuối kỳ (#65)

impact: số thời gian trước/sau đo cùng máy, cùng ảnh, không còn ước lượng · conf 8/10

Nhánh `final/a-e7-runtime`, xếp trên `final/a-e3-e4-e6` (PR #73).

- [x] Đo tiền xử lý bên trong lần gọi `localize_edge`, mỗi ảnh một lượt; tổng đo bằng đồng hồ riêng, ghi phần chênh
- [x] Ghim cấu hình giữa kỳ (`edge_svm`, `approxpoly`, CCA)
- [x] Thêm hai cấu hình cuối kỳ qua `run_pipeline`, đo xen kẽ và xoay thứ tự trên từng ảnh
- [x] Bảng có cấu hình, bộ tách, trung bình, trung vị, p95, máy đo (loại CPU, không ghi tên máy)
- [x] E8 không tự chạy E2/E3 trên test khi bảng lệch `--limit`
- [x] Test, docs, gate, PR
- [x] Đo trên tune khi máy rảnh, hai lượt (số trong `notes.md`)
- [ ] Đo chính thức trên test ở Mốc 3
