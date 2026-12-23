# Báo cáo cuối kỳ, phần của Bích (C7, #52)

impact: có sẵn phần phương pháp của B trước Mốc 3, trả lời góp ý "chưa vận dụng E1" · conf 8/10

- [x] Đọc báo cáo giữa kỳ, đối chiếu code và `notes.md`
- [x] Chạy lại so kênh nhị phân trên tune bằng thước E7 để bảng dùng chung một thước
- [x] `report/chapters/ch2b_cuoiky.tex`: từ E1 đến pipeline, khuôn 7 ô, OCR, chọn giả thuyết và ngưỡng từ chối, giao diện
- [x] `report/chapters/ch3b_cuoiky.tex`: khung E10, E11; số tune đã điền, ô test để `\choso`
- [x] Hình `ck_template_profile.png` (chỉ số trung bình, không lộ biển số), script `report/make_ck_figures.py`
- [x] `check_tex.py` không lỗi
- [x] Đo riêng mặt nạ kênh b: `experiments/ablate_quad_mask.py` (tune, plate acc 0.354 → 0.586)
- [x] Gate lần 1: FAIL, 5 chỗ ở ch2b (gán mức giảm sai số góc, n của db, chữ tỉnh hiếm), đã sửa
- [x] Gate lần 2: PASS
- [ ] Biên dịch thử trên Overleaf (máy không có LaTeX)
- [ ] Sau Mốc 3 (31/12): điền các ô `\choso` từ `e10_*.csv`, `e11_*.csv`, rồi xóa macro
- [x] Commit, push + PR

## Việc chung, chưa sửa ở đây (N12)

- Phần của CA: chi tiết `localize_color`, bộ xếp hạng, quad `lines`, tốc độ; E3, E4, E6, E7 thêm dòng cuối kỳ; C6b.
- Câu giữa kỳ sẽ sai khi nộp cuối kỳ: ch1 (mục Bài toán, Phạm vi, Chia tập, và "Pipeline dừng ở bước tách ký tự, chưa có OCR" ở mục quyền riêng tư), ch3 mục E1 ("Pipeline hiện định vị trên ảnh xám" và "hướng này chưa được thử"), ch4 (Thảo luận, Hạn chế, Hướng cải thiện), `ketluan.tex`. ch1 còn ghi "mô hình học sâu" để lại cho cuối kỳ: phải bỏ, nhóm chỉ dùng phương pháp cổ điển.
