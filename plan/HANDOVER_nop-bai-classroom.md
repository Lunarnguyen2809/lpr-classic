# Handover — chuẩn bị bộ nộp lpr-classic lên Classroom

Người làm: **Bích** (cùng Claude Code trên máy Bích). Người gửi: Châu Anh.

Cách dùng: `git fetch && git checkout submit/classroom` (nhánh + PR nháp Châu Anh đã mở), mở Claude Code trong thư mục repo `lpr-classic`, dán nguyên phần dưới dấu `---`.
Checklist chi tiết: `plan/nop-bai-classroom.md` (có trong cùng PR/nhánh với file này).

---

Làm bộ nộp bài lớn môn MAT3562E Thị giác máy tính (HUS, HK1 2026–2027, GV TS. Cao Văn Chung) cho repo này (`Lunarnguyen2809/lpr-classic`, public).
Nhóm: Nguyễn Ngọc Bích (24001977, GitHub `Lunarnguyen2809`, chủ repo — người đang chạy session này) và Bùi Thuỳ Châu Anh (24001963, GitHub `synaamin`).

Đọc `plan/nop-bai-classroom.md` trước, làm theo, tick từng mục khi xong.

## Bối cảnh đã chốt (đừng hỏi lại)

- Thầy KHÔNG bắt nộp ipynb (chỉ là vài nhóm trong lớp nộp vậy). Phương án: giữ code `.py`, nộp file zip chỉ chứa code (< 5MB) + link GitHub + file text kết quả + notebook demo đã bổ sung.
- KHÔNG viết lại notebook tự chứa. Chỉ BỔ SUNG `notebooks/02_pipeline_demo.ipynb` mục "Kết quả E0–E8". Notebook chỉ ĐỌC CSV do `experiments/run_all.py` sinh, không tự chạy thí nghiệm nặng.
- Luật nộp lấy theo đề năm trước làm chuẩn: file rời không nén (trừ zip code), KHÔNG chèn code vào báo cáo/slide, code < 5MB nộp trực tiếp, 1 người đại diện nộp, sai định dạng trừ 25%. Tên file `<HoTenTruongNhom khong dau viet lien>_<NhomSo>_<loai>`.
- Link GitHub ghi ở: file thông tin (bắt buộc), đính kèm link trên Classroom, 1 dòng trong báo cáo (bìa hoặc cuối phần Thực nghiệm). Slide: tuỳ nhóm.
- Bích đã/sẽ gửi mail hỏi thầy 3 điều: (1) .py + zip + link + ketqua.txt + notebook có đủ không, hay phải notebook tự chứa; (2) notebook chỉ đọc CSV có được không; (3) zip code có phạm luật "không nén" không.

## Chia 2 giai đoạn

### Giai đoạn 1 — làm NGAY (không phụ thuộc thầy)

1. Làm trên nhánh `submit/classroom` (đã có, chứa 2 file plan + sửa bib). Main có commit mới thì `git merge origin/main` trước.
2. Kiểm tra `models/svm.joblib`; chưa có → `python experiments/train_hog_svm.py` (README §5). Cần data dựng sẵn theo README §3 (`data/ccpd_subset` 660 ảnh + bộ ảnh VN).
3. Chạy `python experiments/run_all.py --exp all --split test` (dùng `--list` xem tên thí nghiệm). Chạy lâu → chạy nền. Kết quả: đủ CSV E0–E8 trong `results/tables`.
4. Đối chiếu TỪNG số trong CSV với các bảng trong `report/chapters/*.tex` + `report/main.tex`. Lập bảng: thí nghiệm | bảng báo cáo | số báo cáo | số chạy lại | khớp?. Lệch → tìm nguyên nhân (seed, config, commit nào đổi), BÁO NHÓM, KHÔNG tự sửa báo cáo.
5. Viết file thông tin `submission/thongtin.md` (hoặc .docx nếu nhóm chọn) gồm:
   - Link GitHub (đầu file).
   - Thành viên + phần việc (lấy README §1 + issue #9–#16). Chỉ mục này được ghi theo người; mọi phần khác viết chung, sắp theo pipeline.
   - Link dữ liệu + cách tải/dựng lại (README §3).
   - Cây thư mục + vai trò từng thư mục (README §4).
   - Kịch bản thí nghiệm E0–E8: mỗi thí nghiệm làm gì, lệnh chạy, file CSV ra, bảng tương ứng trong báo cáo (README §5).
   - Cách cài (`pip install -e .`) và mở notebook.
6. Thêm 1 dòng `Mã nguồn: https://github.com/Lunarnguyen2809/lpr-classic` vào báo cáo. LƯU Ý: nhánh đã có sửa của Châu Anh trong `report/main.tex` phần TÀI LIỆU THAM KHẢO (bỏ `\chapter*` trùng, dùng `\renewcommand{\bibname}`) → giữ nguyên đoạn đó.
7. Commit + push vào nhánh `submit/classroom`; cập nhật mô tả PR nháp (giai đoạn 2 chờ thầy).

### Giai đoạn 2 — SAU KHI thầy trả lời

- Thầy OK phương án → làm tiếp:
  8. Bổ sung notebook: giữ nguyên phần demo; thêm mục "Kết quả E0–E8" đọc CSV, in đủ bảng, vẽ hình chính (E0 theo từng nhóm ảnh, E1 màu, E8 ảnh VN); mỗi bảng ghi chú "tương ứng Bảng X.Y trong báo cáo"; cell cuối xuất `ketqua.txt` (đủ bảng E0–E8, dạng text dễ đọc).
  9. Chạy lại toàn bộ notebook (`jupyter nbconvert --to notebook --execute --inplace notebooks/02_pipeline_demo.ipynb`), lưu output, kiểm tra < 5MB (to quá → hình jpeg, dpi thấp).
  10. Đóng zip code: `src/ experiments/ scripts/ config/ tests/ notebooks/ README.md requirements.txt pyproject.toml` — KHÔNG `data/ models/ results/ .git/`. Kiểm tra < 5MB; giải nén vào thư mục tạm, `pip install -e .` + `pytest` phải pass.
- Thầy đòi notebook tự chứa / không cho zip → DỪNG, báo nhóm, lập lại kế hoạch.

### Cuối cùng

11. Review độc lập (subagent khác hoặc Châu Anh): đủ file, tên đúng, số liệu notebook = ketqua.txt = báo cáo, báo cáo/slide không có code.
12. Cập nhật README nếu đổi (mục notebook / kết quả), tick plan, merge PR.
13. Gom vào `submission/` (thêm vào `.gitignore`), đặt tên đúng:
    1. `..._report.pdf` (biên dịch lại trên Overleaf, pdfLaTeX template HUS — tectonic local vỡ dấu tiếng Việt)
    2. `..._slides.pdf`
    3. `..._source.zip`
    4. `..._ketqua.txt`
    5. `..._thongtin.md/.docx`
    6. `..._pipeline_demo.ipynb`
    + Đính kèm link GitHub trên Classroom.
14. CHỈ 1 người đại diện (trưởng nhóm) bấm nộp.

## Cần hỏi nhóm (chưa có)

1. Số nhóm? 2. Trưởng nhóm là ai (để đặt tên file)? 3. Thêm link GitHub vào slide không? 4. File thông tin `.md` hay `.docx`?

## Ràng buộc

- KHÔNG sửa logic bất kỳ module nào trong `src/lpr/` — việc này chỉ là chạy, trình bày, đóng gói.
- Tài liệu là bài CHUNG: không chia nội dung theo người (trừ mục "Thành viên và phần việc").
- Số liệu lệch → báo, không tự sửa báo cáo.
- Ổ đĩa chậm (OneDrive): `find`/`du` toàn repo dễ treo → luôn loại `data/`, `.git/`.

## Xong khi

- Đủ 6 file trong `submission/`, tên đúng, mở được.
- Notebook đã chạy, có output, < 5MB; `ketqua.txt` khớp CSV và báo cáo (hoặc chỗ lệch đã báo nhóm).
- Zip giải nén + `pip install -e .` + `pytest` pass.
- PR merge, plan tick đủ.
- Báo nhóm: danh sách file + đường dẫn, chỗ lệch (nếu có), việc còn tay (Overleaf, upload Classroom).
