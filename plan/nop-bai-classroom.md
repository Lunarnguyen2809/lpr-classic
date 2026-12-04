# Nộp bài lpr-classic lên Google Classroom

Căn cứ: yêu cầu năm trước (năm nay thầy chưa ghi chi tiết) — file rời không nén, không chèn code vào báo cáo/slide, code < 5MB nộp trực tiếp, 1 đại diện nộp, sai định dạng trừ 25%.
Thầy KHÔNG bắt ipynb → giữ code `.py` + file text kết quả; bổ sung notebook demo cho đủ E0–E8 (không viết lại tự chứa).

Tên file: `<HoTenTruongNhom khong dau viet lien>_<NhomSo>_<loai>` — CHƯA CÓ: số nhóm, tên trưởng nhóm.

## Bộ file nộp (upload rời lên Classroom)

| # | File | Nội dung | Trạng thái |
|---|---|---|---|
| 1 | `..._report.pdf` | Báo cáo, không code, thêm 1 dòng link GitHub | có sẵn, sửa 1 dòng |
| 2 | `..._slides.pdf` | Slide, không code (link GitHub: tuỳ user) | có sẵn |
| 3 | `..._source.zip` | Chỉ code: src/ experiments/ scripts/ config/ tests/ notebooks/ README.md requirements.txt pyproject.toml — KHÔNG data/models/results | cần làm |
| 4 | `..._ketqua.txt` | Bảng kết quả E0–E8, khớp báo cáo, xuất từ notebook | cần làm |
| 5 | `..._thongtin.md/.docx` | Link GitHub; thành viên + phần việc; link + cách tải data; cây thư mục; kịch bản chạy E0–E8; cách mở notebook | cần làm |
| 6 | `..._pipeline_demo.ipynb` | Demo + phần "Kết quả E0–E8", đã chạy, có output | cần bổ sung |
| + | Đính kèm link | https://github.com/Lunarnguyen2809/lpr-classic (public) | lúc nộp |

Link GitHub ghi ở: file 5 (bắt buộc), đính kèm Classroom, báo cáo (1 dòng); slide tuỳ.

## Checklist

- [x] Hỏi user: số nhóm, tên trưởng nhóm, link vào slide có/không, file 5 .md hay .docx
- [x] Xem thay đổi chưa commit trong `report/main.tex` (hỏi user trước khi đụng)
- [x] Nhánh mới `submit/classroom` từ main mới nhất
- [x] Có `models/svm.joblib` chưa; chưa → `train_hog_svm.py`
- [x] Chạy lại `run_all.py --exp all --split test` → đủ CSV E0–E8 trong `results/tables`
- [x] Đối chiếu từng số trong CSV với bảng trong `report/main.tex`; lệch → tìm nguyên nhân, báo user, chưa sửa báo cáo
- [x] Bổ sung `notebooks/02_pipeline_demo.ipynb`: mục "Kết quả E0–E8" (đọc CSV, bảng + hình chính, ghi chú bảng tương ứng trong báo cáo); cell cuối xuất `ketqua.txt`
- [x] Chạy lại toàn bộ notebook (`jupyter nbconvert --execute --inplace`), lưu output, kiểm tra < 5MB
- [x] Viết file 5 từ README §1, §3, §4, §5 (phân công theo issue #9–#16)
- [ ] Thêm dòng link GitHub vào báo cáo (đã thêm vào main.tex; CÒN: user biên dịch lại trên Overleaf; slide: chờ user quyết)
- [x] Đóng zip file 3, kiểm tra < 5MB, giải nén vào thư mục tạm + `pip install -e .` + `pytest` chạy được
- [x] Review độc lập (subagent) toàn bộ file 1–6 + số liệu khớp
- [x] Sync docs (README mục notebook/kết quả nếu đổi), commit, PR → Bích review/merge
- [ ] Gom file đặt tên đúng vào `submission/` (đã có 5/6, thiếu report.pdf); 1 người đại diện upload
