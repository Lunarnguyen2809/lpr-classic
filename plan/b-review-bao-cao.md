# Sửa báo cáo cuối kỳ sau lượt đọc lại toàn bộ

impact: bỏ các câu sai hoặc lỗi thời, nêu mức tăng theo cả hai thước · conf 9/10

Lập 2026-12-25, nhánh `final/b-review-bao-cao`, tách từ `final/slide-bai-hoc` (PR #85). Chỉ sửa chữ và bảng trong `report/`; không đổi code, config, không chạy lại tập test.

## Phải sửa
- [x] Bảng 3.12 và mục 4.1.1: thêm số toàn quy trình theo thước giữa kỳ (lấy từ `e6_segmentation.csv` cột `e2e_all_gk`, `triage_compare.csv` của lượt chạy `v-final-run`)
- [x] Mục 2.9: thêm mô tả bộ xếp hạng `ranked`
- [x] Mục 1.1, 1.4: cuối kỳ đã có OCR
- [x] Mục 4.4 và kết luận: khoảng tin cậy và cỡ nhóm khó của test-ck

## Nên sửa
- [x] Bảng 2.4, mục 2.10: ghi rõ số đo khi không có bước mở 2×2
- [x] E7: phân biệt hai lần đo thời gian
- [x] Gắn tên E9 cho phần so ba bộ nhận dạng
- [x] Mục 3.11: thêm tỉ lệ nhận trên hai tập test
- [x] Tóm tắt: giới hạn của pipeline cuối kỳ
- [x] Không ngắt trang giữa câu dẫn và danh sách

## Kiểm
- [x] `check_tex.py`, toàn bộ test (376 qua), đối chiếu số với CSV
- [x] Gate độc lập: PASS; hai góp ý không chặn đã sửa (số mẫu huấn luyện `ranked`, phạm vi khoảng tin cậy)
- [x] Biên dịch và đếm lại trang (MiKTeX, 26/12): 50 trang, tính từ sau bìa tới hết tài liệu tham khảo
- [x] Đối chiếu "18 biển đạt hộp 2D, 14 và 16 biển" ở phụ lục B: khớp `ruler_vs_boxes.csv` Châu Anh gửi 26/12

## Gộp với bản mới của #85 (2026-12-26)
- [x] Gộp `final/slide-bai-hoc` (6c68ef5); ba file xung đột (`main.tex`, `ch1_gioithieu.tex`, `ketluan.tex`) lấy bố cục mới của Châu Anh, thêm lại chỗ nằm của E9 và đường dẫn tới mục OCR
- [x] Gate độc lập cho bản gộp: PASS; đã thêm Phụ lục D vào mục bố cục
