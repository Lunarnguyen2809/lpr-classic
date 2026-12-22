# E7: sửa thước chấm tách ký tự (`char_template_mm`), CA, 2026-12-22

Painpoint: `position_hits` chấm theo khuôn mm giữa kỳ, lệch phải 2.5–5 px so với chữ thật trên crop gt
(notes giữa kỳ: 5 biển lệch TB −2.8 px; C3a của Bích: −2.5…−5 px). Ô phải bị chấm trượt dù hộp trúng chữ.
Giữa kỳ đã báo cáo → được sửa; số cũ giữ lại để đối chiếu.

- [x] Nhánh `final/a-seg-ruler` trên `final/a-pipeline`
- [x] `experiments/calibrate_char_template.py`: đo tâm 7 ô trên crop gt **train-ck** (không dùng tune để khỏi vòng
      lặp với `segment.template` đo trên tune), đề xuất `char_template_mm` mới; kiểm (không chỉnh) với 30 biển gán tay
- [x] Config: `char_template_mm` = khuôn mới; khuôn cũ giữ ở `char_template_mm_gk` để chạy lại số giữa kỳ
- [x] Bảng trước / sau trên tune (crop gt, Otsu gray, cca / projection / template): `results/tables/e7_ruler_tune.csv`
- [x] pytest pass
- [x] Docs: notes.md (mục E7), plan/cuoi-ki.md (painpoint E7 + dòng việc), SPEC.md (khuôn), config comment
- [x] Gate, commit, push, PR
