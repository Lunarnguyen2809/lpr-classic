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

## Hình của Bích ở #69
- [x] Hình 3.1 (`e1_hist.png`): chữ khoảng 8–9 pt ở khổ in, số không đổi
- [x] Hình 3.4 (`e6_segment.png`): bản chốt, Otsu, thêm cột khuôn 7 ô; chọn ảnh theo quy tắc cố định

## Chờ người khác
- [x] Biên dịch bản gộp để biết số trang (MiKTeX trên máy Bích, 26/12): 50 trang, đúng giới hạn; slide 30 trang, không tràn
- [x] Sau khi #76 merge: ở mục HOG + SVM và E3 ghi thêm "cuối kỳ chia fold theo ảnh"

## Góp ý của Châu Anh ở #78
- [x] Slide: test-gk đã dùng ở giữa kỳ, test-ck là số chính; 18 039 ký tự gốc; ký tự tỉnh ngoài An Huy đúng 11/21 (tính lại trên val, góp ý ghi 11/20); chương 2 sửa theo
- [x] README: dùng `config/test_gk.yaml`, `config/test_ck.yaml`
- [x] Gộp `main` sau khi #79, #80 merge: sửa xung đột README và chương 4, ghi chú giữa kỳ cho phần triage và E8, thêm `e8_vn_groups.csv` và bảng triage trước/sau vào notebook

## Trước khi chạy Mốc 3
- [x] Máy chạy test phải có `models/ocr_svm.joblib`, thiếu thì E9 dừng ngay. Máy Bích thiếu file này, đã dựng 24/12 (`train_ocr.py` dựng cả ba model, khoảng 10 phút)
- [x] Chạy thử E9, E10, E11 vào thư mục riêng `results/tune` bằng `--config`; E10 ra đúng số cũ

## Sau Mốc 3
- [x] Điền `\choso` trong báo cáo và slide (`grep -rn choso report slides`)
- [x] Thêm bảng cuối kỳ của E3, E4, E6, E7 vào báo cáo; điền số test của triage (bảng tune đã có)
- [x] Notebook có số `results/test_gk`, `results/test_ck` và ô đối chiếu 30 số test (chạy lại mục 4, 5 và ô cuối trên máy Châu Anh; ô mục 1–3 giữ output cũ vì máy này thiếu CSV giữa kỳ)
- [x] Chạy lại trọn notebook trên máy Bích (26/12): 20 ô chạy liền một lượt, đọc CSV test của lượt `v-final-run` và `ruler_vs_boxes.csv` mới, 29 + 30 số khớp. E7 tune đo trên máy Bích nên khác bản cũ; E7 test vẫn là số đo trên máy Châu Anh
- [ ] Thay `slides/figures/ck_e10_examples.jpg` bằng ví dụ trên test

## Bộ file nộp (26/12), để ở `results/nop_cuoi_ky/`, không commit
- [x] `ketqua.txt`: E0–E11 sinh từ CSV, đối chiếu báo cáo
- [x] `thongtin.md`: phân công cuối kỳ, dữ liệu, cách chạy lại, số để đối chiếu
- [x] `source.zip` (4,2 MB): giải nén thử, chạy test, notebook và `batch_read.py --split tune`
- [ ] Ảnh `data/ccpd_extra/` trên Drive (Bích kiểm tra, thiếu thì tải lên)
- [ ] Chữ ký trang 2, ghép vào `report.pdf`
- [ ] Nộp, rồi mở lại file vừa nộp để kiểm tra
- [x] README: phân công và pipeline cuối kỳ, bảng kết quả E10, dữ liệu cuối kỳ; đóng lại `source.zip` với README mới
