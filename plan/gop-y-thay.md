# Sửa bài cuối kỳ theo nhận xét giữa kỳ của thầy

impact: sửa cách chấm có thể tính nhầm định vị sai là thành công, và các kết luận quá mạnh trong báo cáo · conf 8/10

Lập 2026-12-23, nhánh `final/b-feedback` (xếp trên PR #62). Số chi tiết: `notes.md`, mục "Góp ý giữa kỳ của thầy".

## Phần của Bích

- [x] **Ưu tiên 1: định vị sai vẫn được tính.** `segmentation.csv` có thêm `loc_ok`; bảng E4–E6 có `e2e_*`; giữ số trên crop để chẩn đoán. Test đúng ví dụ của thầy (ảnh 520×100, hai vùng 7 vạch, IoU 0) cho CCA và projection
- [x] Chấm lại 462 ảnh test giữa kỳ từ dự đoán đã lưu, ghép theo `image_id`, kiểm mỗi ảnh đúng một top-1
- [x] **Ưu tiên 2: thước khuôn.** So với hộp gán tay 2D, ghép một-một, đưa về tọa độ ảnh gốc; xem lại 4 biển thầy nêu; test hộp sai hàng vẫn trúng 7/7
- [x] E1: tứ giác thật, vành sát biển, ứng viên sai; b so với H kèm CI; H ở vùng bão hòa thấp
- [x] E5: bỏ kết luận "tương đương"; bốn tổ hợp trên tune; tỉ lệ đoán sai cực tính
- [x] E6: nêu tiêu chí và giới hạn của "projection tốt hơn"
- [x] Sai số góc chia đường chéo biển; bỏ cách quy 152/257 cho sai số góc
- [x] E10: thêm `plate_loc_acc` (đọc đúng và định vị đúng)
- [x] Báo cáo: giải thích `gt` / `pred` / `pred_tp` ở bảng E4, cấu hình ở các bảng đã sửa, kết luận nêu rõ CCA hay projection
- [x] Bảng kết quả từng ảnh kèm báo cáo: `report/data/gk_test_per_image.csv`
- [x] `check_tex.py`, toàn bộ test
- [x] Gate độc lập: lần 1 FAIL (chữ trong báo cáo: số cũ ở Tóm tắt, p-value lấy nhầm thước, kết luận quá mạnh), đã sửa; lần 2 PASS
- [x] Commit, push + PR
- [x] Góp ý của Châu Anh ở #63: hai script dừng sớm khi thiếu dự đoán giữa kỳ, triage giữa kỳ đọc từ `predictions_gk/`; báo cáo sửa E1, kết luận, tên "tỉ lệ đủ hộp và khớp khuôn"
- [ ] Mốc 3 (tối 25/12): `python experiments/check_ruler.py --final`, thêm dòng cuối kỳ vào bảng thước

## Còn hở, cần quyết định

- Nhãn 30 biển thiên về CCA (147/210 hộp là gợi ý giữ nguyên). Báo cáo đã nói rõ. Muốn hết hẳn thì gán lại từ đầu, không hiện gợi ý.
- Giới hạn 50 trang: chưa biên dịch được trên máy này nên chưa biết số trang.

## Phần của Châu Anh

- [x] E8: tần suất phải lùi về `minAreaRect` trên biển trắng; đếm giao "định vị đúng" và "đạt sơ bộ" theo từng ảnh; 70/95 hộp biển hai dòng có tỉ lệ < 1.5 (#68)
- [x] Hình cạnh / đóng / mở / lọc đặt cạnh nhau cho một biển nghiêng và một biển nhỏ; tách riêng phép mở 2×2 và 3×3 (#69)
- [x] SVM: chia fold theo ảnh, ghi F1 trên patch tách khỏi F1 định vị (#67; bộ xếp hạng cuối kỳ đã chia theo ảnh)
- [x] Triage (Bảng 4.2) chạy lại cho projection và cho pipeline cuối kỳ; nói rõ ngưỡng chỉ là quy ước chẩn đoán (#66; số tune xong, số test điền ở Mốc 3)
- [x] E7: đo thời gian trong một lần chạy, không lấy hiệu (#65; số chính thức đo ở Mốc 3)
- [x] Hình 3.1 chữ to hơn; Hình 3.4 thay bằng bản chốt (#69, Bích)
- [x] Hình E8: chữ to hơn, phóng to vài ca; ví dụ `blur_0013` (#69, Châu Anh)
- [ ] (làm được thì làm) biển hai dòng: `split_lines`, chuẩn hóa từng dòng rồi chiếu
