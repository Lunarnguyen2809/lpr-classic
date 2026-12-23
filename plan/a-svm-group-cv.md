# SVM: kiểm chứng chéo theo ảnh (#67)

impact: số F1 của SVM không còn rò rỉ patch cùng ảnh, tách khỏi F1 định vị · conf 9/10

Nhánh `final/a-svm-group-cv`, xếp trên `final/a-e7-runtime` (PR #74).

- [x] `build_patch_dataset_grouped`: giữ image_id của từng patch, hàm cũ giữ chữ ký
- [x] `image_folds` + `cross_validate_by_image` (`GroupKFold`), huấn luyện lại từng fold
- [x] `train_hog_svm.py`: in cả hai cách chia, `--cv-only`, lặp 20 lần chia
- [x] Test: không ảnh nào ở cả hai phía; dữ liệu cố tình rò rỉ thì chia theo ảnh không học thuộc được
- [x] Báo cáo ch2, ch3, ch4: số mới, kèm số cũ, tách F1 patch khỏi F1 định vị
- [x] notes, SPEC, README, `plan/gop-y-thay.md`
- [x] Gate, PR
