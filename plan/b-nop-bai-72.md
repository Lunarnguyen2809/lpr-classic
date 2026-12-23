# Bộ nộp cuối kỳ: báo cáo, slide, notebook (#72)

impact: đủ ba sản phẩm phải nộp, sau Mốc 3 chỉ còn điền số · conf 7/10 (máy dev không có LaTeX)

Nhánh `final/b-submission`, tách từ `main`. Hạn nộp 12:00 ngày 27/12/2026.

## Làm trước Mốc 3
- [x] Báo cáo: bìa "cuối kỳ"; macro `\giuaky` ở đầu mỗi phần đã có trong báo cáo giữa kỳ, ghi kèm chỗ đã sửa hoặc bổ sung
- [x] Báo cáo: chương 1 thêm phạm vi và dữ liệu cuối kỳ, sửa bố cục
- [x] Báo cáo: phụ lục A (tinh chỉnh tham số), B (hộp ký tự gán tay), trong bài ghi rõ phụ lục và số trang
- [x] Slide `slides/slides_cuoiky.tex`: phần giữa kỳ chỉ còn tiêu đề và chú thích, phần cuối kỳ đầy đủ
- [x] Notebook `notebooks/03_ket_qua_cuoi_ky.ipynb`: đọc CSV, theo thứ tự bảng của báo cáo, đã chạy sẵn trên tune
- [x] Test, `check_tex.py`, gộp thử với #76, đồng bộ README, gate (hai lượt, đã sửa hết góp ý; lượt sửa cuối chỉ đổi lời ghi chú)

## Chờ người khác
- [ ] Biên dịch trên Overleaf để biết số trang (Bích). Quá 50 trang thì chuyển thêm sang phụ lục
- [x] Sau khi #76 merge: ở mục HOG + SVM và E3 ghi thêm "cuối kỳ chia fold theo ảnh"

## Trước khi chạy Mốc 3
- [x] Máy chạy test phải có `models/ocr_svm.joblib`, thiếu thì E9 dừng ngay. Máy Bích thiếu file này, đã dựng 24/12 (`train_ocr.py` dựng cả ba model, khoảng 10 phút)
- [x] Chạy thử E9, E10, E11 vào thư mục riêng `results/tune` bằng `--config`; E10 ra đúng số cũ

## Sau Mốc 3
- [ ] Điền `\choso` trong báo cáo và slide (`grep -rn choso report slides`)
- [ ] Thêm bảng cuối kỳ của E3, E4, E6, E7 và triage vào báo cáo
- [ ] Chạy lại notebook khi đã có `results/test_gk` và `results/test_ck`
- [ ] Thay `slides/figures/ck_e10_examples.jpg` bằng ví dụ trên test
