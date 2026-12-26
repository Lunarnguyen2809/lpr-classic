# Ghi chú thí nghiệm

Ghi lại mọi tham số đã thử kèm kết quả (ngày, người thử, cấu hình, metric).

## Hệ màu

### E1: độ tách biển / nền theo kênh màu, 2026-11-08, Bích

`python experiments/run_all.py --exp color` (luôn dùng tune n=198, ~20 giây). Độ tách = khoảng cách Bhattacharyya D = sqrt(1 − Σ sqrt(p·q)) giữa histogram 64 bin trong bbox biển và phần ảnh còn lại; 0 = giống hệt, 1 = không chồng lấn. Bảng `results/tables/e1_color.csv`, hình `results/figures/e1_hist.png`.

| hạng | kênh | base | blur | challenge | db | tilt | **ALL** (std) |
|---|---|---|---|---|---|---|---|
| 1 | b (Lab) | 0.687 | 0.629 | 0.670 | 0.481 | 0.466 | **0.657** (0.130) |
| 2 | H (HSV) | 0.681 | 0.621 | 0.697 | 0.500 | 0.462 | **0.654** (0.141) |
| 3 | S | 0.525 | 0.558 | 0.569 | 0.385 | 0.387 | 0.513 (0.135) |
| 4 | V | 0.485 | 0.537 | 0.527 | 0.496 | 0.358 | 0.484 (0.121) |
| 5 | a | 0.502 | 0.414 | 0.451 | 0.328 | 0.347 | 0.474 (0.129) |
| 6 | gray | 0.474 | 0.495 | 0.552 | 0.451 | 0.370 | 0.472 (0.106) |
| 7 | L | 0.465 | 0.491 | 0.548 | 0.468 | 0.357 | 0.465 (0.112) |

Nhận xét:
- **b và H tách tốt nhất (~0.65), S kế tiếp (0.51); gray, L, V, a gần như hòa (~0.47).** Biển CCPD màu xanh dương: trong Lab xanh dương nằm ở b < 128 (phía xanh), trong HSV dồn vào H ≈ 100–120, nên hai kênh này gom gọn vùng biển và lệch khỏi nền. Gray / L chỉ đo độ sáng, mà biển xanh đậm có độ sáng lẫn với thân xe, đường.
- **Ổn định theo số bin:** đo lại với 32 và 128 bin, 3 hạng đầu không đổi (b ≈ H > S). Bốn kênh cuối đổi chỗ cho nhau, chênh < 0.02, coi như hòa.
- **Theo subset:** db và tilt tách kém nhất ở mọi kênh (biển tối hoặc chói, bbox nghiêng ôm cả nền). Trên db, V ≈ H (0.50) vì biển tối làm màu mất bão hòa.
- **Hình histogram:** H ngoài biển có đỉnh lớn ở 0 (pixel xám/trắng, S ≈ 0 nên H không xác định → 0). Gray / L / V có răng cưa đều giữa các bin kề nhau ở cả hai đường: do lượng tử hóa khi giải nén JPEG và đổi hệ màu, không phải do biển; không đổi thứ hạng ở trên.
- **Hệ quả cho pipeline:** `localize_edge` hiện dùng gray (Sobel-x trên ảnh xám). Kênh b hoặc H có thể giúp lọc ứng viên theo màu (biển xanh). Nhưng biển VN nền trắng / vàng (tập crawl còn có xanh dương của cơ quan nhà nước và đỏ của quân đội), nên đây là đặc trưng riêng của CCPD, cần ghi vào phần hạn chế. Đề xuất cho Châu Anh (#10): thử thêm độ đo "tỉ lệ pixel xanh" (H trong [95, 135], S đủ cao) khi chấm điểm ứng viên. `rectify.approxpoly` đang làm việc tương tự.
- Hạn chế: "ngoài biển" là toàn ảnh còn lại, nên độ tách phản ánh biển so với toàn cảnh, không phải so với vùng ngay sát biển. Trong bbox có cả ký tự trắng và viền nên histogram trong biển có hai đỉnh.

## Tiền xử lý

2026-11-05, tune (n=198), cấu hình localize = B + close [25,5] (fill 0.35, dens 0.10), chỉ đổi `preprocess.resize_width`:

| resize_width | P | R | F1 | R@5 |
|---|---|---|---|---|
| 640 | 0.639 | 0.591 | 0.614 | 0.727 |
| 720 (không đổi tỉ lệ) | 0.640 | 0.601 | 0.620 | 0.758 |
| 800 (mặc định, upscale) | 0.647 | 0.621 | 0.634 | 0.778 |

Giữ 800.

## Định vị

Ngày 2026-11-05, phương pháp A (`localize_edge`), tập **tune** (n=198: base 150, blur/challenge/db/tilt 12 mỗi nhóm), IoU ≥ 0.5, top-1 cho P/R/F1, Recall@k với k=5. Script đo nằm ngoài repo (scratchpad). Mặc định chung: sobel_ksize 3, open_kernel [3,3], area_ratio_range [0.002, 0.10], max_angle 30, resize 800 (trừ khi ghi khác). B = fill 0.35, density 0.10.

| # | Cấu hình (khác mặc định cũ) | P | R | F1 | R@5 | ms/ảnh | Ghi chú |
|---|---|---|---|---|---|---|---|
| 0 | mặc định cũ: close [17,3], fill 0.5, dens 0.15 | 0.570 | 0.348 | 0.433 | 0.384 | 146 | baseline |
| 1 | fill 0.35, dens 0.10 (close [17,3]) | 0.545 | 0.515 | 0.530 | 0.682 | 279 | |
| 2 | B + close [25,5] | 0.647 | 0.621 | 0.634 | 0.778 | 271 | |
| 3 | B + close [33,5] | 0.644 | 0.586 | 0.614 | 0.697 | 268 | |
| 4 | B + close [25,9] | 0.647 | 0.601 | 0.623 | 0.702 | 270 | |
| 5 | B + close [25,5] + aspect [1.8,6.5] | 0.641 | 0.621 | 0.631 | 0.783 | 342 | |
| 6 | B + close [25,5] + aspect [2.3,5.0] | 0.676 | 0.621 | 0.647 | 0.753 | 333 | |
| 7 | fill 0.30, dens 0.08 + close [25,5] | 0.617 | 0.611 | 0.614 | 0.788 | 342 | |
| 8 | fill 0.45, dens 0.12 + close [25,5] | 0.682 | 0.586 | 0.630 | 0.707 | 333 | |
| 9 | B + close [21,5] | 0.672 | 0.641 | 0.656 | 0.783 | 347 | |
| 10 | B + close [29,5] | 0.683 | 0.641 | 0.661 | 0.737 | 329 | |
| 11 | B + close [17,5] | 0.593 | 0.566 | 0.579 | 0.687 | 414 | |
| 12 | B + close [21,3] | 0.625 | 0.606 | 0.615 | 0.778 | 320 | |
| 13 | B + close [21,7] | 0.684 | 0.646 | 0.665 | 0.747 | 402 | |
| 14 | B + close [21,5] + aspect [2.3,5.0] | 0.681 | 0.636 | 0.658 | 0.758 | 409 | |
| 15 | B + close [21,5] + open [5,5] | 0.599 | 0.581 | 0.590 | 0.778 | 389 | |
| 16 | B + close [21,5] + max_angle 20 | 0.672 | 0.631 | 0.651 | 0.763 | 312 | |
| **17** | **close [21,5], fill 0.40, dens 0.12 (CHỐT)** | **0.703** | **0.646** | **0.674** | **0.768** | 281 | đã ghi vào default.yaml |

(ms/ảnh dao động 150-420 vì chạy 4 tiến trình song song; không so sánh tốc độ giữa các dòng.)

Kết quả chốt theo nhóm (tune):

| Nhóm | n | P | R | F1 | R@5 |
|---|---|---|---|---|---|
| base | 150 | 0.769 | 0.733 | 0.751 | 0.847 |
| blur | 12 | 0.400 | 0.333 | 0.364 | 0.583 |
| challenge | 12 | 0.636 | 0.583 | 0.609 | 0.750 |
| db | 12 | 0.455 | 0.417 | 0.435 | 0.417 |
| tilt | 12 | 0.286 | 0.167 | 0.211 | 0.333 |
| ALL | 198 | 0.703 | 0.646 | 0.674 | 0.768 |

Nhận xét: nới ngưỡng fill/density là bước tăng lớn nhất (mặt nạ biển thật chỉ lấp ~0.5, density ~0.2). Close ngang 21-29 rộng tốt hơn 17. Nhóm tilt và db yếu: tilt do mask nghiêng làm minAreaRect rộng ra, db do ngược sáng/chói. Chưa tune trên test.

### Issue #10: recall ứng viên của `localize_edge`, 2026-11-09

Mục tiêu: biển thật bị bỏ sót vì vùng biển vỡ mảnh sau morph hoặc bị ứng viên nhỏ (logo, chữ) xếp trên. Đo bằng `PYTHONPATH=src python experiments/measure_localize_recall.py [--split test] [--set key=json ...]`. `cand_recall` = có ít nhất một ứng viên (trong top_k) IoU ≥ 0.5 với GT; `top1` = Recall SPEC 9.1; P = TP/(TP+FP) với top-1. Chọn tham số CHỈ trên tune (n=198); test (n=462) đo đúng một lần cho cấu hình chốt.

Quan sát: bộ lọc mới là nút thắt (tăng `top_k` 5 → 10 không đổi recall). Vùng top-1 sai thường là blob rất nhỏ (area_ratio 0.002-0.003) trong khi biển thật 0.015-0.05. Diện tích bbox GT trên tune: min 0.0054, p5 0.0116, p50 0.027, p98 0.092, max 0.153; aspect bbox GT p5 1.43, p95 3.68 (biển nghiêng).

Quét trên tune (ALL, đổi một thứ so với cấu hình cũ trừ khi ghi khác; ms/ảnh dao động do máy tải, không so giữa các dòng):

| cấu hình | cand_recall | top1 | P |
|---|---|---|---|
| cũ (close [21,5], aspect [2,6], area [0.002,0.10]) | 0.768 | 0.646 | 0.703 |
| top_k 10 | 0.768 | 0.646 | 0.703 |
| close thêm [33,7] | 0.768 | 0.646 | 0.688 |
| close thêm [13,3] + [33,7] | 0.828 | 0.652 | 0.665 |
| close thêm [13,3] + [33,7] + [45,9] | 0.823 | 0.636 | 0.649 |
| fill 0.3, density 0.08 | 0.783 | 0.636 | 0.653 |
| aspect [1.5,7.0] | 0.783 | 0.652 | 0.690 |
| area [0.001,0.2] | 0.768 | 0.540 | 0.557 |
| max_angle 45 | 0.768 | 0.621 | 0.668 |
| close [21,9] | 0.697 | 0.616 | 0.705 |
| area [0.005,0.16] | 0.758 | 0.697 | 0.793 |
| area [0.008,0.16] | 0.753 | 0.712 | 0.829 |
| area [0.01,0.16] | 0.722 | 0.687 | 0.834 |
| area [0.008,0.16] + 2 kernel thêm | 0.818 | 0.747 | 0.787 |
| **area [0.008,0.16] + 2 kernel thêm + aspect [1.5,7.0] (CHỐT)** | **0.828** | **0.747** | **0.775** |
| chốt + fill 0.3, density 0.08 (không chọn) | 0.843 | 0.758 | 0.761 |

Thay đổi (config + code, đều có ghi trong SPEC 7 và 8.6):
- `localize.extra_close_kernels: [[13,3],[33,7]]`: đa tỉ lệ. Chạy thêm morph với mỗi kernel, gộp ứng viên, NMS bbox (`nms_iou` 0.5), giữ top_k. Biển vỡ ở kernel này có thể liền ở kernel khác. Kernel đã tính theo ảnh resize 800 px nên không phụ thuộc kích thước ảnh gốc. `[]` tắt (hành vi cũ). `close_kernel` [21,5] vẫn là kernel chính (và là mặt nạ ghi vào debug "morph").
- `area_ratio_range` [0.002,0.10] → [0.008,0.16]: cận dưới theo phân bố GT (loại logo/chữ nhỏ), cận trên theo max GT.
- `aspect_range` [2,6] → [1.5,7]: minAreaRect của vùng cạnh nghiêng hoặc dính viền dài/ngắn hơn biển thật.
- Không đổi fill/density: nới tiếp chỉ được +1.5 pt recall nhưng P giảm (0.775 → 0.761), trong nhiễu của subset 12 ảnh, nên giữ ngưỡng.

Trước → sau, tune (n=198), cấu hình cũ → chốt:

| subset | n | cand_recall | top1 (Recall@1) | P |
|---|---|---|---|---|
| base | 150 | 0.847 → 0.907 | 0.733 → 0.820 | 0.769 → 0.826 |
| blur | 12 | 0.583 → 0.583 | 0.333 → 0.417 | 0.400 → 0.455 |
| challenge | 12 | 0.750 → 0.750 | 0.583 → 0.750 | 0.636 → 0.818 |
| db | 12 | 0.417 → 0.500 | 0.417 → 0.417 | 0.455 → 0.500 |
| tilt | 12 | 0.333 → 0.500 | 0.167 → 0.500 | 0.286 → 0.600 |
| ALL | 198 | 0.768 → 0.828 | 0.646 → 0.747 | 0.703 → 0.775 |

Test (n=462), đo một lần, không chỉnh lại sau đó:

| subset | n | cand_recall | top1 (Recall@1) | P |
|---|---|---|---|---|
| base | 350 | 0.729 → 0.874 | 0.609 → 0.751 | 0.644 → 0.771 |
| blur | 28 | 0.500 → 0.643 | 0.357 → 0.643 | 0.400 → 0.750 |
| challenge | 28 | 0.571 → 0.500 | 0.429 → 0.464 | 0.500 → 0.619 |
| db | 28 | 0.464 → 0.429 | 0.321 → 0.321 | 0.409 → 0.409 |
| tilt | 28 | 0.357 → 0.571 | 0.286 → 0.429 | 0.348 → 0.500 |
| ALL | 462 | 0.667 → 0.792 | 0.545 → 0.682 | 0.593 → 0.729 |

Thời gian (một tiến trình, máy đang tải nên chỉ mang tính tương đối): tune 309 → 426 ms/ảnh, test 269 → 396 ms/ảnh (khoảng +40-50%, do thêm 2 lượt morph + contour + features). Số ứng viên TB mỗi ảnh gần như không đổi (2.0 → 2.05 trên tune).

Giới hạn do `area_ratio_range` cận dưới 0.008 (đã kiểm bằng script đếm trên GT bbox): tune 3/198 và test 16/462 bbox GT có area_ratio < 0.008 (test min 0.0032, tune min 0.0054), và 1 bbox GT test > 0.16 (max 0.182). Đây không phải trần cứng: bộ lọc xét diện tích minAreaRect của *ứng viên*, không phải của GT, và IoU ≥ 0.5 cho phép ứng viên lớn hơn GT, nên GT nhỏ vẫn có thể được khớp. Triage (mục "Triage lỗi") cho thấy trong 16 GT nhỏ ở test chỉ 12 bị mất ở định vị (`loc_no_candidate`/`gt_too_small`); 4 ảnh còn lại không mất (base_0327 `ok`; base_0251, base_0452 lỗi ở `segment_position`; blur_0034 lỗi ở `segment_count`). GT lớn duy nhất (tilt_0022, 0.182) cũng không mất ở bộ lọc mà là `loc_rank` (ứng viên đúng có mặt, không phải top-1).

Còn yếu: db (ngược sáng/chói) và challenge không cải thiện, n mỗi nhóm nhỏ (12 tune, 28 test) nên chênh lệch ±1-2 ảnh. Chưa thử bù nghiêng trước morph (xoay mặt nạ) cho tilt. Cải thiện top-1 chủ yếu nhờ cận dưới area; muốn nâng thêm cần xếp hạng tốt hơn (score hiện chỉ gồm density, fill, aspect).

### hog_svm (#9)

`localize/hog_svm.py` chấm lại ứng viên của `localize_edge` bằng HOG + LinearSVC (SPEC 8.7). Train/đo: `PYTHONPATH=src python experiments/train_hog_svm.py --eval-splits tune test` (lưu `models/svm.joblib`, gitignore). Cấu hình HOG: patch 128×32, 9 hướng, cell 8×8, block 2×2 (D = 1620), C = 1.0, seed 42. Cấu hình `localize` là cấu hình của #22 (close [21,5] + extra [[13,3],[33,7]], area_ratio_range [0.008,0.16], aspect_range [1.5,7.0], top_k 5); số liệu dưới đây chạy lại sau khi merge #22.

Dữ liệu: **chỉ split tune** (n=198 ảnh), 198 dương (crop bbox thật) + 594 âm (neg_per_pos = 3: ứng viên sai của `localize_edge` với IoU < 0.3, bù bằng vùng ngẫu nhiên, aspect lấy từ `localize.aspect_range`). Cross-validation 5 fold (StratifiedKFold, shuffle, seed 42), trung bình ± độ lệch chuẩn giữa các fold:

| accuracy | precision | recall | F1 |
|---|---|---|---|
| 0.960 ± 0.006 | 0.922 ± 0.035 | 0.919 ± 0.041 | 0.919 ± 0.013 |

Lưu ý: CV này chia theo patch, nên các mẫu từ cùng một ảnh nằm ở cả train lẫn validation. Đã thay bằng CV chia theo ảnh, xem mục #67 ở cuối file. Mẫu âm ngẫu nhiên khá dễ, nên CV cao hơn nhiều so với độ chính xác định vị thực tế bên dưới.

Top-1 định vị (IoU ≥ 0.5, top-1 theo điểm; model train trên tune, **không chỉnh gì trên test**):

| split | n | top-1 `localize_edge` | top-1 `localize_edge_svm` |
|---|---|---|---|
| tune | 198 | 0.747 (148) | 0.803 (159) |
| test | 462 | 0.682 (315) | 0.751 (347) |

Nhận xét: SVM chỉ xếp lại ≤ top_k = 5 ứng viên nên không cứu được ảnh `localize_edge` không sinh ứng viên đúng (trần xếp lại là `cand_recall`, tức ảnh có ứng viên đúng trong top_k, đo bằng `measure_localize_recall.py` với cấu hình #22: tune 0.828 (164/198), test 0.792 (366/462); top-1 SVM đạt 0.803/0.751, còn cách trần 2.5/4.1 điểm). Tăng +6.9 điểm trên test (+5.6 trên tune) cho thấy cải thiện không chỉ do khớp tune. Số tune lạc quan vì đã train trên chính tập này. Chưa phân tích theo subset (việc của E3).

Quyết định khi SPEC chưa nói rõ: `build_patch_dataset` raise `ValueError` nếu có record không phải tune; âm ngẫu nhiên có rộng 8-45% rộng ảnh, aspect trong `localize.aspect_range`, IoU < 0.3 với bbox thật; HOG dùng L2-Hys; `score_candidates` không lọc theo `score_threshold` (để tính Recall@k) và bỏ ứng viên có bbox rỗng; dict CV có khóa accuracy/precision/recall/f1 (+ `_std`, `folds`).

### Cuối kỳ C1a: ứng viên theo màu (`localize_color`), 2026-12-21, Châu Anh

Cấu hình `localize_color` trong `default.yaml`. Đo R@k (IoU bbox ≥ 0.5) theo điểm heuristic, chưa có SVM. `R@pool` = có ứng viên đúng trong toàn bộ danh sách (edge_color tối đa 10). Script đo ở scratchpad (không trong repo).

HSV trong biển (tune, base): H trung vị 107 (p5 94, p95 116), S 160 (p5 79), V 199 (p5 80). db lệch hẳn: S trung vị 48, V 42, nên mặt nạ màu yếu ở ảnh tối.

Lỗi chính của mặt nạ xanh thuần: vùng biển dính vào thân xe / nền xanh lớn gấp 2–36 lần biển (41/150 ảnh base tune bỏ sót, phần lớn kiểu này). Sửa bằng **mặt nạ chuyển tiếp xanh–trắng** (pixel có cả xanh và trắng trong lân cận ngang 9 px, tức nền xanh sát ký tự trắng): color tune R@5 0.662 → 0.793. Thử "thu hộp về lõi xanh" cho ứng viên quá rộng: không thêm ảnh nào trúng (trần recall giữ 0.929), còn làm hỏng ứng viên đúng (R@5 0.889 → 0.808–0.833) nên bỏ.

**tune** (n=198):

| Cách | R@1 | R@5 | R@pool | 0 ứng viên | ms/ảnh |
|---|---|---|---|---|---|
| edge | 0.747 | 0.828 | 0.828 | 7 | 230 |
| color | 0.646 | 0.793 | 0.793 | 9 | 39 |
| edge ∪ color (top 5) | 0.687 | 0.889 | — | 0 | 270 |

**train-ck mẫu 500 ảnh** (random_state 0, có fn/rotate/weather):

| Nhóm | n | edge R@5 | color R@5 | edge∪color R@5 | edge∪color R@pool |
|---|---|---|---|---|---|
| base | 262 | 0.878 | 0.828 | 0.901 | **0.966** |
| blur | 38 | 0.447 | 0.632 | 0.711 | 0.763 |
| challenge | 25 | 0.640 | 0.440 | 0.560 | 0.720 |
| db | 34 | 0.588 | 0.382 | 0.706 | 0.735 |
| fn | 43 | 0.302 | 0.674 | 0.721 | 0.721 |
| rotate | 35 | 0.686 | 0.686 | 0.714 | 0.886 |
| tilt | 23 | 0.565 | 0.739 | 0.783 | 0.826 |
| weather | 40 | 0.875 | 0.775 | 0.850 | 0.950 |
| **ALL** | 500 | 0.736 | 0.732 | 0.818 | **0.888** |

Nhận xét:
- Màu bù đúng chỗ cạnh yếu: fn (biển xa, nhỏ) 0.30 → 0.72, blur 0.45 → 0.71. Cạnh bù chỗ màu yếu: db (tối, S thấp).
- Gộp lại không ảnh nào còn 0 ứng viên. Khoảng cách R@1 (0.606) với R@pool (0.888) là lỗi **xếp hạng**: điểm heuristic của edge và color không cùng thang. Việc tiếp theo C1b: SVM chấm lại toàn bộ pool.
- Còn mất ở challenge, db, blur (~25%): ứng viên đúng chỗ nhưng hộp ôm cả vùng xung quanh (IoU 0.3–0.47).

### Cuối kỳ C1b: xếp hạng lại ứng viên (`localize/ranker.py`), 2026-12-21, Châu Anh

`experiments/train_ranker.py`. Mỗi ứng viên của `localize_edge_color` → HOG xám (như hog_svm) ⊕ 15 đặc trưng tay (tỉ lệ xanh chặt/lỏng, trắng, chuyển tiếp xanh–trắng, S/V trung bình, độ lệch V, tỉ lệ cạnh, log diện tích, |góc|, tâm x/y, độ rộng tương đối, cờ nguồn color, điểm heuristic). Nhãn: IoU ≥ 0.5 → 1, < 0.3 → 0, ở giữa bỏ. Học trên **chính ứng viên pipeline** nên mẫu âm là mẫu khó thật. Không dùng bbox thật làm mẫu dương: đặc trưng nguồn của nó là giả (model sẽ học lối tắt). CV **GroupKFold(5) theo ảnh** trên train-ck (3000 ảnh, 15 914 ứng viên); tune (198) không dùng để fit.

| Bộ xếp hạng | CV train-ck R@1 | tune R@1 | tune R@5 | fit (s) |
|---|---|---|---|---|
| điểm heuristic (C1a) | 0.624 | 0.687 | 0.889 | — |
| Linear C=0.1 | 0.842 | 0.869 | 0.924 | 57 |
| Linear C=0.01 | 0.850 | 0.874 | 0.924 | 31 |
| Linear C=0.003 | 0.856 | 0.884 | 0.924 | 26 |
| Linear C=0.001 | 0.858 | 0.904 | 0.924 | 27 |
| **RBF C=1 (chọn, theo CV)** | **0.872** | **0.909** | 0.924 | 238 |
| RBF C=10 | 0.872 | 0.909 | 0.924 | 273 |

Trần (có ứng viên đúng trong pool ≤ 10): train-ck 0.886 (toàn bộ 3000 ảnh; mẫu 500 ảnh ở C1a ra 0.888), tune 0.924. RBF đạt 98% trần, nên **xếp hạng đã gần bão hòa; nút thắt giờ là sinh ứng viên** (C1c).

R@1 theo nhóm, CV train-ck, RBF C=1 (giữa ngoặc: điểm heuristic): base 0.948 (0.709), blur 0.782 (0.576), challenge 0.817 (0.520), db 0.670 (0.523), fn 0.690 (0.473), rotate 0.852 (0.463), tilt 0.798 (0.581), weather 0.931 (0.620). db và fn yếu nhất.

Thời gian (40 ảnh tune): sinh ứng viên 266 ms, xếp hạng 53 ms (RBF 2551 vector hỗ trợ). Model ở `models/ranker.joblib` (gitignore, dựng lại bằng script).

### Cuối kỳ C1c: sinh thêm ứng viên cho db, fn, 2026-12-21, Châu Anh

Phân tích 341/3000 ảnh train-ck không có ứng viên đúng (sau C1b): db 62, base 61, fn 55, blur 47, tilt 38. Xem lưới ảnh sót:
- **db**: ảnh sót phần lớn là ảnh **chói / cháy sáng** (độ sáng CCPD trung vị 199 ở ảnh sót, 26 ở ảnh trúng), biển bạc màu, S thấp; và ảnh có **ám màu** (đèn vàng ban đêm, biển ngả lục lam, H < 95).
- **fn**: biển rất gần (to, nghiêng phối cảnh) mà kernel close thiết kế cho ảnh rộng 800 không nối nổi các mảnh; một số biển xa nhỏ.

Thử từng biến thể, đo R@pool (có ứng viên IoU ≥ 0.5 trong pool) trên **toàn bộ train-ck 3000 ảnh** (script scratchpad `eval_pool.py`):

| Biến thể | ALL | base | blur | challenge | db | fn | rotate | tilt | weather | pool TB |
|---|---|---|---|---|---|---|---|---|---|---|
| C1a (cũ) | 0.886 | 0.959 | 0.803 | 0.817 | 0.685 | 0.729 | 0.869 | 0.808 | 0.943 | 4.3 |
| + gray-world | 0.910 | 0.969 | 0.803 | 0.880 | 0.787 | 0.783 | 0.885 | 0.848 | 0.959 | 5.0 |
| + 2 tỉ lệ (800, 400) | 0.891 | 0.961 | 0.798 | 0.840 | 0.690 | 0.749 | 0.865 | 0.833 | 0.943 | 4.5 |
| gray-world + 2 tỉ lệ | 0.912 | 0.966 | 0.815 | 0.880 | 0.772 | 0.808 | 0.885 | 0.859 | 0.963 | 5.2 |
| ... + color top 8, pool 12 | 0.919 | 0.969 | 0.815 | 0.897 | 0.782 | 0.828 | 0.906 | 0.874 | 0.963 | 6.4 |
| ... + cạnh trên ảnh gamma 2 khi xám TB ≥ 120 | 0.923 | 0.972 | 0.828 | 0.903 | 0.797 | 0.828 | 0.910 | 0.874 | 0.967 | 6.7 |
| ... + H từ 88 (thay vì 95) | 0.922 | 0.969 | 0.819 | 0.909 | 0.822 | 0.833 | 0.914 | 0.848 | 0.963 | 6.7 |
| **gamma + H 88 (chọn)** | **0.926** | 0.973 | 0.824 | 0.914 | **0.827** | **0.833** | 0.918 | 0.848 | 0.971 | 7.0 |

Gray-world là bước lớn nhất (+0.024, db +0.10): cân bằng trắng trả biển ám màu về dải xanh. Nới H xuống 88 giúp db (+0.03) nhưng tilt giảm 0.874 → 0.848 (~7 ảnh); tổng vẫn tăng nên giữ.

Huấn luyện lại bộ xếp hạng trên pool mới (cache dựng lại, 20 983 ứng viên train-ck):

| | CV train-ck R@1 | tune R@1 | tune R@5 | trần train-ck / tune |
|---|---|---|---|---|
| C1b (pool cũ), RBF C=1 | 0.872 | 0.909 | 0.924 | 0.886 / 0.924 |
| C1c, Linear C=0.001 | 0.887 | 0.919 | 0.955 | 0.926 / 0.955 |
| **C1c, RBF C=1 (chọn)** | **0.904** | **0.924** | 0.955 | 0.926 / 0.955 |

R@1 theo nhóm (CV train-ck, RBF): base 0.959, blur 0.803, challenge 0.897, db 0.787, fn 0.788, rotate 0.889, tilt 0.808, weather 0.955.

⚠ **Thời gian tăng**: sinh ứng viên 416 ms + xếp hạng 75 ms (3237 vector hỗ trợ) ≈ 490 ms/ảnh (40 ảnh tune), vượt mức tối thiểu 400 ms. Phần nặng là `localize_edge` (3 kernel close) chạy thêm lần gamma. Để sau (tối ưu ở N10): chỉ chạy gamma khi thật chói, bỏ bớt kernel, hoặc dùng Linear (R@1 thấp hơn 0.017 nhưng nhanh hơn). → Đã xử lý 23/12 mà không phải bỏ gì, xem mục "Tối ưu tốc độ".

### Cuối kỳ C5a/C5d: `run_pipeline` + chế độ lô, 2026-12-22, Châu Anh

`src/lpr/pipeline.py` gom phần nối các khâu (trước nằm trong `app/gradio_app.py.analyze` của Bích) thành `run_pipeline(img, cfg, models, ...)`; Gradio và `experiments/batch_read.py` đều gọi hàm này. Khóa thời gian trong log đổi sang `localize / rectify / segment / ocr`.

Kiểm tính nhất quán: `batch_read.py --split tune` (198 ảnh, mặc định: ranked → lines → Otsu → template → kNN có ràng buộc, ngưỡng 0.3) ra **plate acc 0.586 [0.510, 0.652]**, char acc 0.767, định vị 0.924, nhận 73.2%, đúng trên ảnh nhận 0.80 — trùng khớp bảng `eval_plate_ocr` của Bích (dòng pred / template). Thời gian TB 835 ms/ảnh khi chạy 6 tiến trình song song (máy bận; không dùng làm số E7).

Bộ nhớ: mỗi tiến trình nạp ranker RBF (42 MB) + kNN OCR (109 MB, giữ toàn bộ ảnh huấn luyện); 20 tiến trình làm OpenCV báo hết bộ nhớ, nên mặc định `--workers` ≤ 6. kNN to và chậm là thêm một lý do cho C4b (SVM gọn hơn).

### Cuối kỳ C4b: OCR HOG + SVM, 2026-12-22, Châu Anh

`CharClassifier("svm")` trong `ocr.py`: SVC nhân RBF (C = 5, gamma "scale") trên cùng HOG của kNN (9 hướng, ô 4×4, khối 2×2); xác suất = softmax(điểm ovr / T) rồi ràng buộc nhóm vị trí; T chọn trên **val** (cực tiểu NLL, `calibrate`). Dữ liệu: `data/chars` của Bích (train 36 078 ký tự có rung quad, val 2 961, tune 1 386; 58 lớp). Thời gian fit trong bảng đo bằng script thử chạy riêng (máy rảnh hơn); trong lần chạy `train_ocr.py` chính thức (máy bận, chạy cùng việc khác) `c4_ocr.csv` ghi fit kNN 29 s, SVM 1406 s. Đo bằng `experiments/train_ocr.py` (crop gt) và `batch_read.py --ocr svm` (đầu-cuối, crop pred).

Thử (char acc / plate acc crop gt, có ràng buộc):

| Bộ phân lớp | val char | val Hán | val ô 1–6 | val plate | tune char | tune plate | fit | ms/ký tự |
|---|---|---|---|---|---|---|---|---|
| template NCC (B) | 0.693 | 0.494 | 0.726 | 0.236 | 0.750 | 0.308 | <1 s | 0.01 |
| kNN k=5 (B) | 0.885 | 0.924 | 0.878 | 0.681 | 0.922 | 0.763 | ~1 s | 1.2 |
| Linear SVM C=0.1 (chuẩn hóa) | 0.857 | 0.941 | 0.843 | 0.631 | 0.903 | 0.732 | 10 phút | — |
| Linear SVM C=1 | 0.843 | 0.941 | 0.827 | 0.598 | 0.886 | 0.687 | 39 phút | — |
| **SVM RBF C=5, HOG** | **0.904** | **0.974** | **0.892** | **0.709** | **0.937** | **0.778** | 10 phút | 23 |
| SVM RBF C=5, HOG + HOG ô 8×8 + pixel 8×16 | 0.906 | 0.969 | 0.895 | 0.714 | 0.937 | 0.783 | 18 phút | — |

**Đầu-cuối trên tune** (ranked → lines → template → OCR, ngưỡng từ chối 0.3):

| OCR | plate acc [CI 95%] | char acc | tỉ lệ nhận | đúng / nhận |
|---|---|---|---|---|
| kNN | **0.586** [0.510, 0.652] | 0.767 | 0.73 | **0.80** |
| SVM RBF | 0.581 [0.510, 0.652] | 0.789 | 1.00 | 0.58 |

Nhận xét:
- SVM RBF tốt hơn kNN trên crop gt (+0.02 char, +0.03 plate val), rõ nhất ở ô Hán (0.974 vs 0.924: kNN hay nhầm 皖 → 京). Đặc trưng giàu hơn gần như không thêm gì. Linear SVM kém hơn kNN.
- **Đầu-cuối thì không hơn** (0.581 vs 0.586): trên crop dự đoán, ô ký tự lệch / vỡ nét nên mọi bộ phân lớp cùng sai. Khớp kết luận C4 của Bích: nút thắt là ô cắt, không phải bộ phân lớp. Mục tiêu char acc val ≥ 0.95 **không đạt** bằng thay bộ phân lớp.
- **Độ tin cậy của SVM kém cho từ chối**: điểm ovr của SVC suy từ bỏ phiếu một-đấu-một, lớp nhất thường hơn lớp nhì đúng ~1 phiếu, nên softmax dồn về ~0.63 ở cả ảnh đúng lẫn sai (T tối ưu NLL = 1 trong lưới 0.05–20). kNN (tỉ lệ láng giềng) tách tốt: ngưỡng 0.7 còn nhận 54% với 97% đúng. Platt 5-fold của sklearn có thể sửa nhưng fit chậm gấp 5.
- Nhầm lẫn chính của SVM trên val: chữ số → "A" (7, 8, 3, 0, 2, 6 → A; 5–8 lần mỗi cặp), tức ô lệch cắt phải nửa chữ.
- SVM chậm 20× (23 ms/ký tự, ~160 ms/biển). **Giữ kNN làm mặc định** (`ocr.method: knn`); SVM có trong app và `train_ocr.py` để so sánh trong báo cáo.

### Cuối kỳ: chọn giả thuyết trong `run_pipeline` (Mốc 2), 2026-12-22, Châu Anh

Ý tưởng: C4b cho thấy nút thắt đầu-cuối là ô ký tự cắt lệch từ quad dự đoán, không phải bộ phân lớp; mà độ tin cậy kNN (tỉ lệ láng giềng) tách đúng/sai tốt. Vậy đọc biển với nhiều **giả thuyết** (k ứng viên đầu của bộ xếp hạng × các cách nắn `lines` / `approxpoly` / `minarearect`) rồi giữ kết quả có confidence OCR (min xác suất ký tự) cao nhất. Giả thuyết đầu (ứng viên 1, `lines`) được ưu tiên: một giả thuyết sau chỉ thay giả thuyết tốt nhất hiện tại khi confidence hơn nó ít nhất `switch_margin`. Cấu hình `pipeline.hypotheses`; kết quả ghi `hypothesis` (giả thuyết được chọn). Script so sánh ở scratchpad (`eval_hyp.py`, định vị chạy một lần mỗi ảnh rồi dùng lại).

Plate acc đầu-cuối (OCR kNN, ngưỡng từ chối 0.3):

| Cấu hình | tune (198) | train-ck 400 ảnh* | nhận (tune) | đúng / nhận (tune) |
|---|---|---|---|---|
| V0: 1 ứng viên × lines (trước) | 0.586 [0.510, 0.652] | 0.537 [0.487, 0.588] | 0.73 | 0.800 |
| V1: 1 × 3 cách nắn | 0.662 [0.596, 0.722] | 0.585 | 0.83 | 0.794 |
| V2: 2 × lines | 0.601 | 0.555 | 0.79 | 0.763 |
| V3: 2 × 3 | 0.672 [0.601, 0.732] | 0.600 | 0.88 | 0.764 |
| V4: 3 × 3 | 0.682 [0.616, 0.742] | 0.603 | 0.92 | 0.738 |
| **V3, margin 0.05 (chọn)** | **0.672** [0.606, 0.737] | **0.610** [0.560, 0.660] | 0.88 | 0.764 |
| V3, margin 0.15 | 0.667 | 0.608 | 0.86 | 0.772 |

\* train-ck: 400 ảnh đầu của split, có các nhóm fn / rotate / weather; lạc quan vì OCR học từ crop gt của chính các ảnh này, chỉ dùng để so tương đối giữa cấu hình (không dùng để chọn tham số OCR).

Nhận xét:
- Đổi cách nắn là đòn bẩy chính (+0.076 ở tune, +0.048 ở train-ck); thêm ứng viên thứ 2 cộng thêm ~0.01–0.02. Trên tune, giả thuyết được chọn: ứng viên 1 với lines 120–127 ảnh, minarearect 25–30, approxpoly 24–26, ứng viên 2 10–11.
- Chọn V3 + margin 0.05: tốt nhất trên train-ck, ngang V3 trên tune; V4 hơn 0.01 trên tune (2 ảnh) nhưng không hơn trên train-ck và tốn thêm 3 giả thuyết.
- Đánh đổi: tỉ lệ nhận tăng (0.73 → 0.88) nhưng đúng trên ảnh nhận giảm (0.80 → 0.76) vì lấy max confidence đẩy confidence lên. Ngưỡng từ chối chọn lại ở mục "Chọn lại ngưỡng từ chối" bên dưới.
- `loc_acc` của lô (IoU bbox của giả thuyết được chọn) 0.924 → 0.894: vài ảnh chọn ứng viên 2 tuy đọc đúng nhưng hộp không trùng bbox thật đủ 0.5. Số định vị trong báo cáo vẫn lấy theo top-1 của bộ xếp hạng (E3), không theo giả thuyết.
- **Dừng sớm** `stop_confidence: 0.9`: plate acc không đổi (0.6717 cả hai). Trên toàn tune (198 ảnh) trung bình chạy **3.41** giả thuyết / ảnh thay vì ~6 (85 ảnh dừng ngay ở giả thuyết đầu, 86 ảnh chạy đủ 6, còn lại 2–4). Thời gian sau định vị đo trên 30 ảnh tune đầu, một tiến trình (mẫu này dễ hơn: TB 2.43 giả thuyết, không dừng sớm 5.7 vì vài ảnh chỉ có 1 ứng viên): 1 giả thuyết trung vị 168 ms; 6 giả thuyết 923 ms; 6 + dừng sớm **196 ms** (TB 408 ms). OCR kNN tốn ~117 ms / giả thuyết, là phần chậm nhất sau định vị.

### Cuối kỳ C4d: chọn lại ngưỡng từ chối, 2026-12-22, Bích

Ngưỡng 0.3 chọn khi mỗi ảnh chỉ có 1 giả thuyết. Chọn giả thuyết lấy confidence cao nhất nên đẩy confidence lên; đo lại trên tune (198 ảnh, `batch_read.py --split tune`):

| ngưỡng | tỉ lệ nhận | đúng / nhận | số ảnh đọc đúng bị từ chối |
|---|---|---|---|
| 0.3 | 0.879 | 0.764 | 0 |
| **0.5 (chọn)** | **0.753** | **0.879** | 2 |
| 0.6 | 0.707 | 0.921 | 4 |

Chọn **0.5**: đúng trên ảnh nhận tăng 0.115, chỉ mất 2/133 ảnh đọc đúng. Plate acc 0.672 không đổi vì tính trên mọi ảnh, không theo ngưỡng.

`run_pipeline(quad_method=...)`: nêu một cách nắn cụ thể thì chỉ chạy cách đó trên ứng viên đầu; để None (app: "Tự động") mới chọn giả thuyết. Trước đó, chọn `approxpoly` trong app vẫn trả kết quả của `lines` ở 5/6 ảnh mẫu.

### Cuối kỳ: tối ưu tốc độ, giữ nguyên kết quả, 2026-12-23, Châu Anh

Chỉ đổi cách tính, không đổi thuật toán hay tham số, nên không phải huấn luyện lại model.

| Khâu | Trước | Sau |
|---|---|---|
| OCR kNN | `KNeighborsClassifier.predict_proba` | một tích ma trận float32 lọc 32 mẫu gần nhất, tính lại khoảng cách đúng ở float64 |
| Khớp khuôn 7 ô | vòng lặp mọi scale × dịch, dựng lại khuôn mỗi lần | khuôn dựng sẵn một lần, chấm mọi vị trí bằng tích ma trận |
| Xếp hạng (SVC RBF) | `decision_function` của libsvm | cùng công thức bằng tích ma trận |
| Lọc vùng cạnh (TB ~490 vùng mỗi lượt) | đếm pixel rồi mới xét tỉ lệ, diện tích | xét tỉ lệ, diện tích trước |
| Bilateral | một luồng | 4 dải ngang song song, có hàng chồng mép |
| Hai lượt cạnh, bốn biến thể màu | tuần tự | song song |

**Kết quả không đổi:** 448 ảnh (tune 198 + 250 ảnh train-ck) cho cùng chuỗi, trạng thái, bbox, quad, hộp ký tự và toàn bộ ứng viên; confidence lệch tối đa 1.5e-8. Plate acc tune giữ 0.672. Không chạy test-gk / test-ck.

**Thời gian** (tune, một tiến trình, đo xen kẽ bản cũ / mới, TB ms/ảnh qua 3 vòng):

| Điều kiện | Cũ | Mới | Nhanh hơn |
|---|---|---|---|
| chạy pin (25 / 50 ảnh) | 1809 / 2494 / 1813 | 593 / 578 / 870 | ~3 lần |
| cắm sạc (33 / 66 ảnh) | 1351 / 1436 / 1296 | 470 / 463 / 539 | ~2.8 lần |

Số tuyệt đối phụ thuộc trạng thái máy: cùng bản cũ, đầu phiên 23/12 đo được 708 ms (66 ảnh), lúc sau cắm sạc lại là ~1360 ms. Vì vậy **chưa kết luận đạt mục tiêu 400 / 250 ms**; số để báo cáo phải đo lại khi máy rảnh, kèm bản giữa kỳ đo cùng lúc.

Hai điều cần nhớ:
- `gray_world` phải giữ cách cộng dồn float32 cũ. Ở ảnh sáng tổng này mất chính xác (vd. 140.77 thay vì 140.60); thay bằng `cv2.mean` (đúng hơn) đổi ứng viên ở 180/448 ảnh và plate acc tune 0.672 → 0.667, vì ranker học trên ứng viên theo số cũ. Muốn sửa thì phải huấn luyện lại ranker.
- numpy mặc định mở mọi nhân cho BLAS; với ma trận cỡ này thì chậm đi (xếp hạng: 22 luồng 122 ms, 4 luồng 15 ms). `lpr/fastmath.py` giới hạn 4 luồng.

Cache quad của `eval_plate_ocr.py` giờ tính cả nội dung code định vị / nắn, sửa code là tự tính lại.

### Cuối kỳ C5b: E9 (OCR) và E10 (đầu-cuối) trong `run_all.py`, 2026-12-23, Châu Anh

Chạy trên tune (198 ảnh), E9 + E10 hết khoảng 4,5 phút. Chưa chạy test-gk / test-ck.

**E9**, plate acc [CI 95%], có ràng buộc vị trí, tách bằng khuôn 7 ô:

| OCR | crop gt | crop pred (một giả thuyết) | char acc gt / pred |
|---|---|---|---|
| so mẫu NCC | 0.308 [0.247, 0.374] | 0.242 [0.182, 0.308] | 0.750 / 0.574 |
| **kNN (đang dùng)** | 0.763 [0.702, 0.823] | 0.586 [0.510, 0.651] | 0.922 / 0.767 |
| SVM RBF | 0.778 [0.717, 0.838] | 0.581 [0.510, 0.651] | 0.936 / 0.789 |

Nhầm nhiều nhất của kNN trên crop pred: 皖 → 京 (26 lần), 6 → 5 (6 lần); trên crop gt 皖 → 京 chỉ còn 3 lần, nên lỗi chữ Hán chủ yếu do nắn lệch.

**E10**, cả ba cấu hình đi qua `run_pipeline`:

| Cấu hình | định vị | plate acc [CI 95%] | nhận | đúng / nhận | ms TB |
|---|---|---|---|---|---|
| giữa kỳ + OCR (edge_svm, approxpoly, CCA) | 0.803 | 0.278 [0.217, 0.343] | 0.328 | 0.831 | 119 |
| cuối kỳ, một giả thuyết | 0.924 | 0.586 [0.510, 0.651] | 0.626 | 0.911 | 246 |
| **cuối kỳ (mặc định)** | 0.894 | **0.672 [0.606, 0.737]** | 0.752 | 0.879 | 336 |

- Khớp các bảng trước: chuỗi và confidence của cấu hình mặc định trùng `run_pipeline` trước tối ưu trên cả 198 ảnh; E9 crop pred / kNN trùng chuỗi với E10 một giả thuyết.
- "Định vị" ở cấu hình mặc định là của giả thuyết được chọn, có thể là ứng viên 2, nên thấp hơn top-1. R@1 để báo cáo lấy ở dòng một giả thuyết.
- `giua_ky` dùng định vị, nắn, tách của giữa kỳ nhưng OCR, ngưỡng từ chối và thước chấm (`char_template_mm`) của cuối kỳ, và bỏ bước `clean_binary`. Vì vậy cột `seg_ok` không so trực tiếp với số `ok` đã báo cáo giữa kỳ.
- Nhóm khó trên tune chỉ có 12 ảnh mỗi nhóm; so sánh theo nhóm phải lấy số test-ck (mục Mốc 3).
- Hình `e10_examples.png` hiện rõ biển số thật: che trước khi đưa vào báo cáo hoặc repo công khai.

### Cuối kỳ: sửa lần lượt từng khâu, 2026-12-25, Châu Anh

`python experiments/ablate_steps.py` (tune, n = 198, `results/tables/steps_tune.csv`). Mỗi dòng đổi thêm một khâu so với dòng trên, OCR kNN giữ nguyên. Dòng 1, 4, 5 trùng ba cấu hình của E10.

| cấu hình | đọc đúng | plate acc [CI 95%] |
|---|---|---|
| giữa kỳ + OCR | 55 | 0.278 [0.217, 0.343] |
| + định vị `ranked` | 67 | 0.338 [0.273, 0.404] |
| + nắn `lines` | 87 | 0.439 [0.374, 0.510] |
| + khuôn 7 ô | 116 | 0.586 [0.510, 0.652] |
| + chọn giả thuyết | 133 | 0.672 [0.606, 0.737] |

Mức tăng phụ thuộc thứ tự sửa, không phải đóng góp độc lập của từng khâu. Dùng cho slide cuối kỳ và mục E10 của báo cáo.

### Mốc 3: chạy một lần trên hai tập test, 2026-12-25, Châu Anh

Mã nguồn và config ở `bc8fc97` (tag `v-final-run`), máy Intel Core Ultra 9 185H, cắm sạc. `run_all.py --exp all` và `triage_failures.py` trên test-gk (462 ảnh) và test-ck (1862 ảnh có biển, 150 ảnh không biển), rồi `check_ruler.py --final`; không lượt nào lỗi. Không chỉnh gì theo các số này.

E10, đọc đúng trọn biển [CI 95%], và số ảnh báo nhầm trên 150 ảnh không biển:

| cấu hình | test-gk | test-ck | báo nhầm |
|---|---|---|---|
| giữa kỳ + OCR | 0.251 [0.210, 0.292] | 0.214 [0.195, 0.234] | 0 |
| cuối kỳ, một giả thuyết | 0.552 [0.506, 0.597] | 0.469 [0.447, 0.492] | 2 |
| cuối kỳ đầy đủ | 0.613 [0.567, 0.654] | 0.538 [0.515, 0.562] | 11 |

- Top-1 đúng, `edge_svm` → `ranked`: test-gk 0.751 → 0.913, test-ck 0.672 → 0.900.
- Thời gian trên test-ck, chưa tính OCR: 49.1 → 125.2 ms/ảnh; cuối kỳ có OCR là 210.2 ms. Trên test-gk cả ba cấu hình đều chậm hơn, có thể do tải máy, nên lấy số test-ck.
- Test-ck thấp hơn tune (0.672) và test-gk một phần vì nhiều ảnh khó hơn; riêng `base` là 0.800 (tune 0.847, test-gk 0.769).
- E11 trên test-ck: cả bốn điều kiện đều có CI của chênh lệch không chứa 0, độ mờ vẫn chênh nhiều nhất (0.255 ở nhóm mờ nhất, 0.597 ở nhóm nét nhất).
- Báo nhầm tăng vì khuôn 7 ô luôn cho đủ 7 hộp, chỉ còn ngưỡng tin cậy để chặn, mà chọn giả thuyết lại đẩy độ tin cậy lên.

Kiểm lại từ dự đoán từng ảnh: E10 và R@1 của E3 khớp bảng; phần giữa kỳ trên test-gk trùng dự đoán đã lưu từ giữa kỳ. Bảng đầy đủ ở mục E10, E11 và "Từng khâu và thời gian trên hai tập test" của báo cáo.

### Cuối kỳ C6a: E11 độ nhạy theo điều kiện ảnh, 2026-12-23, Bích

`python experiments/run_all.py --exp sensitivity --split tune`: đọc `predictions/end_to_end.csv` của E10, không chạy lại pipeline, nên ở Mốc 3 chạy ngay sau E10 trên cùng split. Mỗi điều kiện chia tứ phân vị (~50 ảnh / nhóm trên tune). R@1 theo ứng viên đầu của bộ xếp hạng; `ok` = tìm đúng và tách đúng 7/7 (thước E7); plate acc của cấu hình mặc định. Chưa chạy test-gk / test-ck.

**Độ nghiêng tính lại từ quad thật**, không dùng mã `tilt_h` / `tilt_v` như plan ghi: mã 0 và 90 cùng nghĩa là không nghiêng (tune + train-ck: 177 ảnh mã 0 và 562 ảnh mã 90 có góc ngang thật TB 0.5° và 1.4°), nên mã thô gần như không tương quan với góc thật (Spearman 0.06).

Plate acc theo nhóm, từ giá trị thấp đến cao:

| Điều kiện | Nhóm 1 | Nhóm 2 | Nhóm 3 | Nhóm 4 | Nhóm 4 − nhóm 1 [CI 95%] |
|---|---|---|---|---|---|
| Độ rộng biển (nhỏ → lớn) | 0.600 | 0.673 | 0.714 | 0.700 | +0.100 [−0.080, 0.280] |
| Độ nghiêng (thẳng → nghiêng) | 0.760 | 0.694 | 0.653 | 0.580 | −0.180 [−0.360, 0.000] |
| Mã sáng (tối → sáng) | 0.580 | 0.717 | 0.681 | 0.708 | +0.128 [−0.053, 0.315] |
| **Mã mờ (mờ → nét)** | **0.380** | 0.755 | 0.780 | 0.776 | **+0.396 [0.215, 0.577]** |

Nhận xét:
- **Mã mờ là điều kiện duy nhất có khác biệt rõ trên tune.** Nhóm mờ nhất (mã ≤ 17) đọc đúng 0.38, ba nhóm còn lại ~0.77. Vẫn **tìm** được biển ở phần lớn ảnh (cuối kỳ đầy đủ định vị đúng 42/50 = 0.840; R@1 0.900 là của ứng viên đầu, một giả thuyết) nhưng tách hỏng (`ok` 15/50 = 0.300): phần lớn mất ở khâu sau định vị. Chọn giả thuyết có lúc đổi sang ứng viên sai: toàn tune mất 10 ảnh định vị đúng, được 4 (183 → 177). Đọc đúng 19/50 = 15 + 7 (đọc đúng dù không `ok`: 6 lệch thước tách, 1 IoU < 0.5) − 3 (`ok` nhưng đọc sai).
- Độ nghiêng: giảm đều qua 4 nhóm (0.76 → 0.58) nhưng CI chạm 0, trên tune chưa đủ chắc.
- Cỡ biển và độ sáng: chưa thấy khác biệt rõ với ~50 ảnh / nhóm.
- Các điều kiện đi cùng nhau, nên thử thêm hồi quy logistic plate acc theo cả 4 (chuẩn hoá, log mã mờ, CI bootstrap; script tạm, không trong repo): mã mờ 1.20 [0.79, 1.74], độ nghiêng −0.67 [−1.15, −0.33]; cỡ biển và độ sáng có CI chứa 0. Tức mờ và nghiêng vẫn liên quan khi tính chung.
- ⚠ **Mã mờ lẫn với nhóm ảnh khó, chưa kết luận được mờ là nguyên nhân.** Nhóm mờ nhất gồm 22 ảnh base và 28 ảnh nhóm khó (blur, challenge, db, tilt). Tách riêng: ảnh base mờ 0.773 (n = 22), base rõ 0.859 (n = 128); ảnh nhóm khó mờ 0.071 (n = 28), nhóm khó rõ hơn cũng chỉ 0.200 (n = 20). Trong mỗi loại, ảnh mờ đều thấp hơn nhưng chênh nhỏ hơn nhiều so với 0.396; hồi quy ở trên không tính nhóm ảnh.
- So 12 cặp (4 điều kiện × 3 độ đo) mà không hiệu chỉnh; kết luận chính thức lấy từ test-ck (1862 ảnh có biển, ~465 / nhóm), xem mục Mốc 3 ở trên.

## Nắn

2026-11-05. Đo trên tập tune, chỉ ảnh mà top-1 `localize_edge` có IoU ≥ 0.5 với GT (n=128), corner_error theo pixel ảnh gốc so với quad GT.
Phương pháp: `approxpoly` = mặt nạ HSV xanh dương (H 95-135, S ≥ 70, V ≥ 40) trong bbox nới 15%, đóng/mở morph, giới hạn trong quad ứng viên (chống rò nền xanh), contour lớn nhất chứa tâm, convex hull, approxPolyDP với epsilon tăng 1%..15% chu vi tới đúng 4 đỉnh. Lùi về quad minAreaRect khi: không ra 4 đỉnh, không lồi, diện tích <30% hay >300% bbox.

| subset | n | minAreaRect mean / median | approxpoly mean / median | fallback approxpoly | ms (minAR / approx) |
| --- | --- | --- | --- | --- | --- |
| base | 110 | 18.42 / 11.69 | 16.79 / 11.50 | 0.05 | 0.54 / 2.97 |
| blur | 4 | 14.98 / 10.93 | 15.45 / 11.06 | 0.50 | 0.81 / 3.63 |
| challenge | 7 | 29.47 / 23.25 | 21.82 / 15.52 | 0.00 | 0.64 / 3.36 |
| db | 5 | 32.90 / 30.02 | 27.41 / 26.78 | 0.80 | 0.42 / 5.42 |
| tilt | 2 | 33.96 / 33.96 | 28.84 / 28.84 | 0.50 | 2.95 / 8.34 |
| ALL | 128 | 19.72 / 13.37 | 17.62 / 12.20 | 0.09 | 0.59 / 3.19 |

Chọn `rectify.quad_method: approxpoly` (mean 19.7 -> 17.6 px). Mức lợi chỉ có ở trung bình, không có ý nghĩa theo từng ảnh (45 ảnh tốt hơn / 48 kém hơn / 35 hòa; Wilcoxon p = 0.46; CI 95% của chênh lệch trung bình [0.5, 4.0] px); hằng số đã chỉnh và đo trên cùng 128 ảnh tune; 107/128 ảnh có ít nhất một góc thật nằm ngoài quad ứng viên nên trần sai số do bước định vị quyết định, không phải approxpoly. Cải thiện nhỏ: sai số chủ yếu do bbox/quad ứng viên đã lệch (IoU ≥ 0.5 vẫn có thể lệch 10-20 px), mặt nạ chỉ sửa được trong quad ứng viên. Mặt nạ không giới hạn theo quad ứng viên cho mean 25.6 (tệ hơn minAreaRect) vì rò vào nền xanh/xám xanh. Nhóm tilt/db/blur mẫu quá ít (n ≤ 7), fallback cao, chưa kết luận được. Kiểm tra mắt: warp quad GT cho biển thẳng, lấp đầy, không bị lật; tốt hơn hẳn crop bbox ở ảnh nghiêng (ví dụ tilt_0004, challenge_0004).

### Cuối kỳ C2a: quad `lines` (fit 4 cạnh), 2026-12-21, Châu Anh

`rectify.quad_from_candidate(..., "lines")`, mặc định mới `rectify.quad_method: lines` (giữa kỳ: approxpoly). Đo trên **top-1 đúng** của pipeline định vị cuối kỳ (`localize_ranked`), sai số góc = trung bình khoảng cách 4 góc tới góc CCPD (px ảnh gốc). Script đo ở scratchpad (`eval_quad.py`).

Cách làm: vùng cắt = bbox nới 20%, nhân hệ số gray-world của toàn ảnh → mặt nạ "độ xanh" 255−b (Lab) ngưỡng **Otsu trong vùng cắt** ∩ dải H xanh lỏng → close (≈ ¼ chiều cao) lấp ký tự → thành phần chứa tâm → điểm biên gán cho cạnh gần nhất của minAreaRect → `fitLine` Huber trên **đoạn giữa 15–85%** mỗi cạnh (bỏ góc bo / ốc vít) → 4 giao điểm. Kiểm tra: lồi, diện tích 0.5–1.6× hull, góc không lệch quá 0.2× cạnh dài so với minAreaRect; hỏng thì lùi approxpoly → minAreaRect.

Các bước thử (tune, n=183 ảnh top-1 đúng, trung vị px):

| Thử | fit được | trung vị (ALL) | ghi chú |
|---|---|---|---|
| approxpoly (giữa kỳ) | — | 12.9 | |
| minAreaRect ứng viên | — | 12.6 | |
| lines, mặt nạ HSV, fit cả cạnh | 0.95 | 14.4 | góc bo làm đường fit chéo; một số đường vọt ra ngoài |
| + chỉ đoạn giữa cạnh + kiểm tra lệch | 0.70 | 13.2 | |
| + bù lệch viền (hiệu chỉnh trên train-ck) | 0.70 | 11.2 | |
| gray-world tính trên toàn ảnh (thay vì vùng cắt) | 0.59 | tệ hơn | gray-world trên vùng cắt vô tình làm "thích nghi"; tính đúng thì mặt nạ lấn nền xanh |
| **mặt nạ Otsu "độ xanh" trong vùng cắt + hiệu chỉnh lại** | **0.86** | **8.4** | ngưỡng thích nghi tự tách biển khỏi xung quanh |

**Lệch có hệ thống**: góc CCPD tính cả viền trắng, mặt nạ xanh nằm trong viền → quad thấp hơn ~8% mỗi phía theo chiều dọc. `experiments/calibrate_quad.py` đo trung vị độ lệch trong hệ chuẩn hóa của quad, trên **train-ck** (dùng bbox thật làm ứng viên, 972/1200 ảnh fit được): TL (0.007, −0.082), TR (0.028, −0.075), BR (0.037, 0.073), BL (−0.008, 0.102) → `rectify.LINES_OFFSET`. Tune không dùng để hiệu chỉnh.

Kết quả (trung vị px; ≤8 = tỉ lệ ảnh sai số ≤ 8 px):

| Nhóm | tune approxpoly | tune lines | train-ck 600: minAreaRect | approxpoly | **lines** |
|---|---|---|---|---|---|
| base | 12.1 | **6.8** | 12.6 | 12.6 | **7.1** |
| blur | 9.8 | 11.1 | 12.8 | 16.3 | 12.5 |
| challenge | 15.5 | 16.3 | 12.5 | 11.3 | **9.0** |
| db | 26.6 | 28.0 | 21.5 | 22.2 | 23.9 |
| fn | — | — | 41.8 | 34.1 | **26.7** |
| rotate | — | — | 18.0 | 16.6 | **11.5** |
| tilt | 27.0 | **20.3** | 28.8 | 23.4 | **17.0** |
| weather | — | — | 12.2 | 14.1 | **8.4** |
| **ALL** | 12.9 | **8.4** | 14.6 | 14.4 | **9.1** |
| ≤ 8 px | 0.19 | **0.48** | 0.18 | 0.13 | **0.43** |

(train-ck 600 ảnh mẫu random_state 1, 561 top-1 đúng; fit lines được 82%.) db vẫn yếu (biển chói/tối, mặt nạ màu kém) và lines hơi tệ hơn minAreaRect ở db. Chưa đạt mục tiêu 8 px ở ALL nhưng đạt mức tối thiểu ≤ 11. Tác động thật lên tách ký tự đo ở C3d / Mốc 1.

### Đo riêng mặt nạ kênh b của quad `lines`, 2026-12-23, Bích

`python experiments/ablate_quad_mask.py` (tune, ~40 giây, `results/tables/quad_mask_tune.csv`). Cùng code hiện tại, một giả thuyết, chỉ đổi mặt nạ. Dùng để trả lời "E1 được vận dụng ở đâu, lợi bao nhiêu".

| Cách tìm góc | fit được | góc trung vị (px) | plate acc [CI 95%] |
|---|---|---|---|
| approxpoly (giữa kỳ) | — | 12.9 | 0.434 [0.359, 0.505] |
| lines, HSV cố định | 0.590 | 16.3 | 0.354 [0.288, 0.424] |
| **lines, Otsu 255−b** | **0.863** | **8.4** | **0.586** [0.510, 0.652] |
| lines, HSV, tắt bù viền | 0.590 | 15.0 | 0.379 [0.318, 0.444] |
| lines, Otsu 255−b, tắt bù viền | 0.863 | 11.2 | 0.530 [0.460, 0.596] |

Góc và fit tính trên 183 ảnh top-1 đúng. `LINES_OFFSET` hiệu chỉnh cho mặt nạ 255−b, nên có thêm hai dòng tắt bù. Phép so đổi cả kênh lẫn cách đặt ngưỡng, chưa tách riêng hai thứ. Khác các dòng HSV ở bảng C2a (11.2–14.4 px) vì ở đó gray-world tính trên vùng cắt và độ bù hiệu chỉnh riêng.

### Cuối kỳ C3a–C3c: khuôn 7 ô, `segment_template`, chọn kênh nhị phân, 2026-12-21, Bích

Chỉ tune (198 ảnh), crop warp quad **gt** 220×70. Script: `experiments/check_channels.py` (bảng `results/tables/c3c_channels.csv`, hình `results/figures/c3a_template_overlay.png`).

**C3a, đo khuôn.** Profile cột trung bình (Otsu gray, đã bỏ viền/ốc), ngưỡng 0.2: tâm 7 ô = 15.5, 45, 83.5, 111.5, 139.5, 167.5, 196 px; rộng ô 22.5; dải hàng chữ y 14–55. Bước ô 2–6 = 28.1 px (khuôn mm × 0.5 cũ: 28.5), cả khuôn **lệch trái ~4 px** so với `char_template_mm` × 0.5 (tâm cũ 19, 47.5, 87, …, 201). Ghi vào `segment.template` trong config.

**C3b, `segment_template`.** Quét dịch ±10 px, scale vị trí 0.9–1.1 (bước 0.02) quanh tâm biển; điểm = trung bình profile cột có trọng số tam giác (đỉnh ở tâm ô) − trung bình trong 6 khe. Bản đầu dùng trung bình phẳng trong ô: ký tự hẹp hơn ô tạo vùng phẳng và ưu tiên ô nhỏ, test tổng hợp lệch tới 3.7 px; đổi sang tam giác thì khớp ≤ 1.5 px. Trên tune: dịch tìm được p5–p95 = −3…+3 px, scale 0.92–1.04. Co từng ô theo pixel chữ (nới 2 px); ô co theo y thấp hơn 0.7 dải chữ thì giữ dải chữ (soát lưới ký tự val thấy ô bị bóp dẹt theo vệt nhiễu).

**C3c, kênh × bộ tách** (tỉ lệ đúng 7/7 = `count_match` và 7 `position_hits`):

| kênh | CCA | projection | template |
|---|---|---|---|
| Otsu gray | 0.475 | 0.520 | **0.778** |
| adaptive gray | 0.535 | 0.540 | 0.763 |
| Otsu S | 0.106 | 0.116 | 0.495 |
| Otsu 255−b | 0.010 | 0.040 | 0.359 |

Chọn **Otsu gray** (hoà adaptive ở template, điểm khớp khuôn cao nhất, giống giữa kỳ). S và 255−b kém vì nền xanh tách khỏi cả chữ lẫn viền/ốc trắng, nên viền dính vào chữ.

⚠ `position_hits` vẫn chấm theo `char_template_mm` × 0.5 (lệch 4–5 px so với ảnh thật), nên template "trượt" tăng dần sang phải (ô 0: 9, ô 6: 29 / 198) dù hộp nằm đúng chữ (xem hình chồng khuôn). Template luôn ra 7 hộp nên `count_match` = 1 theo định nghĩa; số 7/7 của template không so ngang được với CCA/projection. Thước đo chính của C3 là OCR đầu-cuối bên dưới. Chưa đổi `char_template_mm` vì sẽ đổi số giữa kỳ (cần nhóm quyết). → Đã sửa ở E7 bên dưới (2026-12-22).

### Cuối kỳ E7: sửa thước chấm tách ký tự `char_template_mm`, 2026-12-22, Châu Anh

**Painpoint.** `position_hits` chấm theo khuôn mm giữa kỳ (lấy từ chuẩn biển). Giữa kỳ kiểm 5 biển thấy chữ thật lệch trái ~3 px nhưng chưa sửa; C3a đo lệch 4–5 px. Hệ quả: hộp nằm đúng chữ vẫn bị chấm trượt, càng sang phải càng nặng (template ô 6 chỉ trúng 0.854). Số giữa kỳ đã báo cáo, nên giờ sửa thước và giữ khuôn cũ ở `segment.char_template_mm_gk` để chạy lại số cũ đối chiếu.

**Cách đo** (`experiments/calibrate_char_template.py`). Crop gt **train-ck** 3000 ảnh (không dùng tune, vì `segment.template` đo trên tune) → Otsu gray → bỏ viền / ốc → tỉ lệ pixel chữ theo cột trong dải hàng chữ, trung bình mọi ảnh. Tâm ô = điểm giữa dải cột > 0.4 × đỉnh. Dùng điểm giữa dải chứ không dùng trọng tâm mực, vì `position_hits` so khoảng hộp, còn chữ Hán dồn mực sang trái. Ngưỡng 0.3 / 0.4 / 0.5 cho tâm lệch nhau ≤ 0.5 px. Ô 0 (Hán) ở ngưỡng 0.3 chạm mép trái crop (profile cột 0 = 0.22), tức dải bị cắt cụt và điểm giữa lệch vào trong, nên ô 0 giữ khuôn cũ. Độ rộng ô giữ 45 mm.

| ô | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| tâm giữa kỳ (px) | 19.0 | 47.5 | 87.0 | 115.5 | 144.0 | 172.5 | 201.0 |
| tâm đo train-ck (px) | (14.5, cụt) | 45.0 | 83.5 | 111.5 | 139.5 | 167.5 | 196.0 |
| thước mới (px) | 19.0 | 45.0 | 83.5 | 111.5 | 139.5 | 167.5 | 196.0 |

Khớp với C3a đo độc lập trên tune (15.5, 45, 83.5, 111.5, 139.5, 167.5, 196) trong ≤ 1 px ở ô 1–6.

**Kiểm với 30 biển gán tay** (chỉ kiểm, không dùng để chỉnh): hộp gán tay trúng 0.943 → **0.957**, lệch tâm TB |hộp − khuôn| 3.91 → **2.52 px**. Ô 2–6 lệch còn 0.75–1.45 px (cũ −2.1…−4.3). Ô 1 lệch +2.6 px (cũ +0.1); hộp gán tay và profile train-ck không thống nhất ở ô này, nhưng IoU trục x vẫn ≈ 0.8.

**Trước / sau trên tune** (crop gt, Otsu gray, `results/tables/e7_ruler_tune.csv`), tỉ lệ đúng 7/7 = count_match và 7 position_hits:

| bộ tách | khuôn giữa kỳ | thước E7 |
|---|---|---|
| CCA | 0.475 | 0.520 |
| projection | 0.520 | 0.581 |
| template | 0.778 | **0.874** |

Bảng kênh × bộ tách của C3c đo lại bằng thước E7 (2026-12-23, `check_channels.py`, CCA / projection / template): Otsu gray 0.520 / 0.581 / 0.874, adaptive gray 0.581 / 0.591 / **0.894**, Otsu S 0.106 / 0.136 / 0.535, Otsu 255−b 0.010 / 0.056 / 0.414. Adaptive hơn Otsu gray 4 ảnh ở template, chưa đủ để đổi mặc định.

Template trúng theo ô, giữa kỳ → E7: ô 0 0.955 → 0.955, ô 1 0.949 → 0.955, ô 2 0.980 → 0.960 (giảm), ô 3 0.924 → 0.960, ô 4 0.909 → 0.949, ô 5 0.924 → 0.975, ô 6 0.854 → 0.924. Mốc 1 "tách gt ≥ 0.85" đạt khi chấm bằng thước E7 (0.874). Đây là sửa **thước đo**, không phải bộ tách: cả 3 bộ tách đều tăng. Khi so với số giữa kỳ phải dùng cùng một thước. Plate acc đầu-cuối không đổi vì OCR không dùng `position_hits`.

### Cuối kỳ N2-B, C4a, C4c: dữ liệu ký tự + OCR template/kNN, 2026-12-21, Bích

`scripts/fetch_extra.py` dựng lại `data/ccpd_extra/` (5012 ảnh) từ `CCPD2019.tar.xz` theo `annotations_extra.csv` (một lượt đọc tar ~100 phút). `scripts/build_chars.py`: warp quad gt → Otsu gray → `segment_template` → `ocr.crop_char` trên xám chữ sáng, 16×32; nhãn ô i = ký tự thứ i của chuỗi.

| tập | biển | ký tự | lớp | ghi chú |
|---|---|---|---|---|
| train | 2577 | 36 078 | 58 | 85% train-ck + 1 bản cắt từ quad gt rung σ = 3% rộng biển |
| val | 423 | 2961 | 46 | 15% train-ck theo băm md5 image_id (tách theo ảnh), quad gt |
| tune | 198 | 1386 | 43 | chỉ đo, **không** huấn luyện (giữ Mốc 2 sạch) |

Ô 0 gần như toàn 皖 (train 4814 / 5154); tỉnh khác ≤ 100 mẫu, nhiều tỉnh 1–2 mẫu. Soát lưới 50 ký tự val (`results/figures/chars_sheet.png`): ~45/50 cắt đúng trước khi thêm luật chiều cao tối thiểu.

OCR (`src/lpr/ocr.py`, `experiments/train_ocr.py`, bảng `results/tables/c4_ocr.csv`), crop gt:

| method | ràng buộc vị trí | char acc val | ô 0 (Hán) | ô 1–6 | plate acc val | plate acc tune [CI 95%] |
|---|---|---|---|---|---|---|
| template NCC | không | 0.655 | 0.489 | 0.683 | 0.220 | 0.273 |
| template NCC | có | 0.693 | 0.494 | 0.726 | 0.236 | 0.308 |
| kNN HOG (k=5) | không | 0.869 | 0.875 | 0.868 | 0.660 | 0.753 |
| **kNN HOG (k=5)** | **có** | **0.885** | 0.924 | 0.878 | **0.681** | **0.763** [0.70, 0.82] |

Ràng buộc nhóm vị trí (ô 0 tỉnh, ô 1 chữ cái, ô 2–6 chữ/số) +1–5 điểm. Thử thêm (val, có ràng buộc): k = 1/3/5/9 → 0.864/0.880/0.883/0.883; augment dịch ±1–2 px 0.888; + PCA 60/120 0.886; rung quad 2 bản σ 4% không hơn 1 bản σ 3% (pred tune 0.576 vs 0.586) mà chậm gấp 3. kNN bão hoà ~0.88: nút thắt là ô cắt (chữ vỡ / mờ / ô lệch), không phải bộ phân lớp. **Chưa đạt** char acc val ≥ 0.95 (mục tiêu của C4b HOG+SVM, CA).

Nhầm lẫn val nhiều nhất (`results/tables/c4_confusion_val.csv`): 皖 → 京 (18), 7/2/3 → 1 (9/5/4: ô chỉ còn một nét đứng), 3 → 5 (7), 6 → A (5), 0 → D (5), A → L (4). Tune: 5 → 1, 9 → 0, 皖 → 京 (mỗi cặp 3). Tỉnh hiếm (赣, 闽, 鲁, 陕, 湘, 川) sai hết: 1–2 mẫu huấn luyện.

### Cuối kỳ C3d, C4d: tách + OCR đầu-cuối trên crop pred, ngưỡng từ chối, 2026-12-21, Bích

`experiments/eval_plate_ocr.py`, tune. Định vị = `localize_ranked` (ranker RBF C=1 huấn luyện lại trên máy B bằng `train_ranker.py --models linear rbf`: CV train-ck 0.904, tune R@1 **0.924**, khớp số của CA) → quad `lines` → warp. Bảng `results/tables/c4_plate_tune*.csv`.

| crop | bộ tách | plate acc (ràng buộc) [CI 95%] | char acc | đủ 7 hộp |
|---|---|---|---|---|
| gt | CCA | 0.475 | 0.537 | 0.551 |
| gt | projection | 0.525 | 0.595 | 0.611 |
| gt | **template** | **0.763** [0.70, 0.82] | 0.922 | 1.000 |
| pred | CCA | 0.439 | 0.504 | 0.525 |
| pred | projection | 0.439 | 0.491 | 0.510 |
| pred | **template** | **0.586** [0.51, 0.65] | 0.767 | 1.000 |

Theo nhóm (template, pred): base 0.740, tilt 0.333, challenge 0.083, blur 0.000, db 0.000 (mỗi nhóm khó chỉ 12 ảnh).

◆ **Mốc 2 (plate acc đầu-cuối tune ≥ 0.65): chưa đạt, 0.586.** Phân rã gt → pred: 15 ảnh định vị trượt; 34 ảnh định vị đúng, crop gt đọc đúng mà crop pred sai: sai số góc quad trung vị 21.0 px (ảnh vẫn đọc đúng: 5.9 px). Ba kiểu: quad quá rộng (biển chỉ chiếm 60–80% crop), quad hụt mép trái (mất chữ Hán), đảo cực sai do nền ngoài biển. Đã thử và **bỏ**: quét khuôn rộng hơn (dịch ±16, scale 0.8–1.2: 0.48–0.56); nắn lần 2 bằng hộp bao mặt nạ xanh (pred 0.31–0.50, gt 0.76 → 0.48 vì hộp xanh bỏ viền trắng, lệch khuôn). Giữ: rung quad khi cắt ký tự train (pred 0.561 → 0.586, gt 0.758 → 0.763). Đòn bẩy còn lại: quad (C2), OCR SVM (C4b).

**C4d, ngưỡng từ chối** trên confidence = min xác suất ký tự (template, có ràng buộc):

| ngưỡng | pred: từ chối | pred: plate acc ảnh nhận | pred: plate acc toàn bộ | gt: từ chối | gt: plate acc ảnh nhận |
|---|---|---|---|---|---|
| 0 | 0 | 0.586 | 0.586 | 0 | 0.763 |
| **0.3** | **0.268** | **0.800** | **0.586** | 0.096 | 0.844 |
| 0.5 | 0.374 | 0.911 | 0.571 | 0.177 | 0.908 |
| 0.7 | 0.460 | 0.972 | 0.525 | 0.217 | 0.935 |

Chọn **0.3** (`ocr.reject_threshold`): không mất ảnh đọc đúng nào, ảnh được nhận đúng 80%. Luật vị trí "ô 1 chỉ chữ, không I/O" đã nằm trong bảng ALPHABETS/ADS của CCPD (không có I, O), nên trùng với ràng buộc nhóm vị trí. → 22/12 đổi thành 0.5 khi bật chọn giả thuyết, xem mục "Chọn lại ngưỡng từ chối".

## Nhị phân

2026-11-06, B. Thử nhanh trên 5 ảnh tune (mỗi subset 1 ảnh), crop = warp quad GT 220×70, ảnh xám, sau `ensure_text_white` + `clean_binary` open (2,2). Script: `python experiments/check_binarize.py [--C ..] [--block ..]`, ảnh lưới ở `results/figures/binarize/compare.png`.
Chưa có `segment.py` nên chỉ đếm thô "blob giống ký tự" (CCA, lọc theo `segment.char_height_range`, `char_aspect_range`, `min_area`) so với 7 ký tự thật. Đây là kiểm tra bằng mắt, không phải metric chính thức (đợi E5).

Lỗi phát hiện: bản đầu dùng `adaptiveThreshold(THRESH_BINARY, C>0)` thì với biển xanh chữ trắng, nền phẳng thành trắng và ký tự chỉ còn viền (base_0000 chỉ 3/7). Sửa: Otsu đoán cực tính, chữ sáng thì đảo xám, rồi `THRESH_BINARY_INV`. Thêm test nền phẳng phải đen.

Số blob / 7 (sau khi sửa), adaptive block_size 25:

| ảnh | otsu | adaptive C=3 | C=5 | C=7 (mặc định) |
|---|---|---|---|---|
| base_0000 | 7 | 7 | 7 | 7 |
| tilt_0004 | 6 | 6 | 7 | 7 |
| blur_0004 | 3 | 1 | 3 | 1 |
| db_0004 | 4 | 7 | 7 | 6 |
| challenge_0004 | 5 | 7 | 8 | 9 |

Nhận xét bằng mắt: adaptive giữ nét rời, không dính viền biển tốt hơn Otsu ở ảnh rõ/nghiêng/tối (Otsu dính viền dưới, đứt "0", "8"). Ảnh mờ (blur) adaptive vỡ vụn vì tương phản thấp; Otsu ra khối đặc nhưng các ký tự dính nhau. Blob thừa ở challenge là viền/ốc biển, để `segment` lọc. C=5 có vẻ cân bằng nhất nhưng n=5 quá ít; chưa đổi `default.yaml`, chốt method/C bằng E5 trên cả tập tune.

### Otsu vs adaptive trên cả tập tune, 2026-11-08, B

`python experiments/check_segment_all.py` (chỉ split tune, n=198). Cố định segment `cca`, crop warp quad GT, adaptive block 25 C 7, sau `ensure_text_white` + `clean_binary`. Bảng đầy đủ ở `results/tables/check_segment_all.csv`, ví dụ ở `results/figures/segment/compare_binarize.png`. Cột "số 1" = tỉ lệ vị trí chứa số "1" được tính đúng (trong ngoặc là số lần xuất hiện).

| binarize | subset | n | count | pos0 | pos1_6 | all_correct | số 1 |
|---|---|---|---|---|---|---|---|
| otsu | base | 150 | 0.627 | 0.860 | 0.848 | 0.440 | 0.05 (56) |
| otsu | blur | 12 | 0.167 | 0.417 | 0.389 | 0.083 | 0.00 (1) |
| otsu | challenge | 12 | 0.333 | 0.750 | 0.556 | 0.250 | 1.00 (2) |
| otsu | db | 12 | 0.167 | 0.250 | 0.306 | 0.083 | 0.22 (9) |
| otsu | tilt | 12 | 0.417 | 0.583 | 0.694 | 0.083 | 0.14 (7) |
| **otsu** | **ALL** | 198 | 0.540 | **0.773** | 0.760 | 0.364 | 0.11 (75) |
| adaptive | base | 150 | 0.620 | 0.873 | 0.891 | 0.440 | 0.02 (56) |
| adaptive | blur | 12 | 0.417 | 0.500 | 0.625 | 0.167 | 0.00 (1) |
| adaptive | challenge | 12 | 0.583 | 0.583 | 0.792 | 0.333 | 0.50 (2) |
| adaptive | db | 12 | 0.167 | 0.083 | 0.181 | 0.000 | 0.00 (9) |
| adaptive | tilt | 12 | 0.500 | 0.583 | 0.694 | 0.083 | 0.29 (7) |
| **adaptive** | **ALL** | 198 | **0.571** | 0.768 | **0.814** | **0.369** | 0.05 (75) |

Nhận xét:
- Gần như **hòa**: all_correct 0.369 vs 0.364. Tính theo cặp, adaptive đúng hết mà otsu sai ở 21 biển, ngược lại 20 biển (sign test p = 1.0). Không đủ bằng chứng để đổi `binarize.method` trong config; adaptive chỉ được chọn làm nền cho bước 2 vì nhỉnh hơn.
- Adaptive hơn rõ ở pos1_6 (0.814 vs 0.760) và ở blur/challenge: Otsu dùng một ngưỡng cho cả biển nên biển cháy sáng (base_0124) hoặc mờ (base_0057) dính ký tự Hán với "A", dính "FF" thành khối.
- Adaptive thua ở db (pos0 0.083, all 0.000): biển tối/ngược sáng có tương phản thấp hơn C=7 nên nét chữ vỡ vụn; nhiễu dọc nối vào ký tự thành khối rộng (base_0042) hoặc mép viền dọc thành hộp thừa (base_0011, 8/7).
- Trên 137 biển không có số "1", all_correct của hai cách bằng nhau (0.526). Số "1" (75 lần trên 61 biển) gần như luôn tính sai do metric (đã ghi ở mục Tách ký tự), nên trần all_correct thực tế bị chặn ~0.69.

## Tách ký tự

### CCA (`segment_cca` + `merge_split_boxes`), 2026-11-07, B

Cấu hình: crop warp quad GT 220×70, binarize theo config (otsu) + `ensure_text_white` + `clean_binary` (2,2), segment `cca`, tham số `segment.*` mặc định (height [0.4, 0.9], aspect [0.15, 1.0], min_area 30). Script: `python experiments/check_segment.py`, ảnh ở `results/figures/segment/cca.png`.

Hằng số hình học nội bộ trong `segment.py` (không phải tham số thí nghiệm): bỏ thành phần rộng > 30% biển nếu rỗng (fill < 0.35); bỏ mảnh dẹt (cao < 20% biển, rộng > 2× cao); bỏ thành phần có tâm y ngoài [0.25, 0.75] chiều cao (ốc vít, mép); gộp mảnh chồng ≥ 50% theo x; gộp mảnh hẹp (rộng/cao < aspect min) với mảnh kề nếu khe ≤ 6% chiều cao; merge_split: gộp khi có hộp < 0.75× trung vị, khe ≤ 0.3×, hộp gộp ≤ 1.4×; cắt hộp ≥ 1.7× trung vị.

10 biển tune (2 mỗi subset): count_match 3/10, vị trí đúng 45/70.

| image_id | hộp/7 | pos | ghi chú |
|---|---|---|---|
| base_0000 | 7 | 6/7 | trượt vị trí 6 là số "1" (xem dưới) |
| base_0002 | 7 | 7/7 | |
| tilt_0004 | 6 | 5/7 | "8" dính viền dưới, "1" trượt metric |
| tilt_0006 | 5 | 4/7 | nhòe chuyển động, khối dính |
| blur_0004 | 6 | 5/7 | khối "Y996S" dính, cắt đều không đủ chính xác |
| blur_0006 | 1 | 0/7 | Otsu ra một khối đặc, hỏng từ bước nhị phân |
| db_0004 | 7 | 5/7 | |
| db_0006 | 6 | 5/7 | ký tự Hán mảnh bị mất, "1" mảnh bị loại |
| challenge_0004 | 6 | 4/7 | "N256" dính nhau |
| challenge_0006 | 4 | 4/7 | "6MK" dính, biển mờ |

Cả tập tune (n=198), so với bản đầu xóa mọi thành phần rộng > 30% biển:

| subset | n | count (cũ → mới) | pos0 | pos1_6 | all_correct |
|---|---|---|---|---|---|
| base | 150 | 0.587 → 0.627 | 0.833 → 0.860 | 0.830 → 0.848 | 0.407 → 0.440 |
| blur | 12 | 0.167 → 0.167 | 0.500 → 0.417 | 0.319 → 0.389 | 0.083 → 0.083 |
| challenge | 12 | 0.250 → 0.333 | 0.583 → 0.750 | 0.486 → 0.556 | 0.250 → 0.250 |
| db | 12 | 0.167 → 0.167 | 0.167 → 0.250 | 0.306 → 0.306 | 0.083 → 0.083 |
| tilt | 12 | 0.333 → 0.417 | 0.500 → 0.583 | 0.667 → 0.694 | 0.083 → 0.083 |
| ALL | 198 | 0.500 → 0.540 | 0.737 → 0.773 | 0.737 → 0.760 | 0.338 → 0.364 |

Thay đổi: khối đặc rộng (nhiều ký tự dính) không còn bị xóa như viền mà giữ lại để `merge_split_boxes` cắt. Hằng số chọn trên chính tập tune, chưa đo test.

**Vấn đề với số "1" (đã sửa ở mục "Sửa metric position_hits" bên dưới):** trên 150 biển base, vị trí chứa "1" chỉ đúng 3/56 (5%) so với 889/994 (89%) ở ký tự khác. Nguyên nhân chính không phải CCA mà là metric SPEC 9.3: hộp "1" rộng ~9 px, khuôn rộng 22.5 px nên IoU trục x ≈ 0.4 < 0.5 dù hộp nằm đúng giữa khuôn. Phụ: 11% nét "1" có rộng/cao < 0.15 (trung vị 0.21) nên bị `char_aspect_range` loại. Hướng sửa có thể: đổi position_hits sang "tâm hộp nằm trong khoảng khuôn" hoặc IoU so với hộp hẹp hơn (đổi định nghĩa SPEC 9.3), và/hoặc hạ aspect min xuống ~0.1 (config SHARED).

### Sửa metric position_hits cho số "1" (luật tâm), 2026-11-08

Đổi `position_hits` (SPEC 9.3): trúng nếu (a) IoU-x ≥ 0.5, HOẶC (b) hộp hẹp (0 < rộng ≤ 0.6× rộng khuôn) có tâm trong khuôn [x1, x2). Hằng số `evaluate.char_center_max_width_ratio` = 0.6 trong config. Luật (b) chỉ dành cho hộp hẹp như số "1"; hộp rộng bình thường vẫn phải đạt IoU 0.5 (ngưỡng 1.5× ban đầu nới cả hộp bình thường lệch tâm ~11 px và cho mảnh vỡ trúng). Đồng thời hạ `segment.char_aspect_range[0]` 0.15 → 0.10. Đo trên tune n=198, pipeline: nắn quad GT -> otsu -> cca. Chạy lại: `PYTHONPATH=src python experiments/measure_segment_metric.py [--aspect-min 0.12]`.

| cấu hình | all_correct | count | pos0 | pos1_6 | "1" trúng (base) |
|---|---|---|---|---|---|
| trước (main): IoU, aspect 0.15 | 0.364 | 0.540 | 0.773 | 0.760 | 3/56 |
| luật tâm ratio 0.6, aspect 0.15 | 0.490 | 0.540 | 0.788 | 0.812 | 45/56 |
| luật tâm ratio 0.6, aspect 0.12 | 0.505 | 0.545 | 0.788 | 0.820 | 52/56 |
| luật tâm ratio 0.6, aspect 0.10 (chọn) | 0.515 | 0.556 | 0.788 | 0.820 | 53/56 |

Chọn 0.10 vì all_correct cao hơn 0.12 (0.515 vs 0.505). Hằng số chọn trên chính tập tune, chưa đo test. Lưu ý: pos0/pos1_6 là "có hộp nào trúng khuôn" (không ghép 1-1), nên mảnh vỡ cũng có thể được tính trúng; all_correct được chặn bởi count == 7 nên ít bị ảnh hưởng.

**Cho Bích:** `_merge_narrow_neighbors` trong `segment.py` dùng chung `char_aspect_range[0]` làm ngưỡng "mảnh hẹp", nên hạ aspect min cũng đổi ngưỡng gộp mảnh hẹp. Gợi ý tách thành hằng số riêng (reviewer đo chênh lệch không đáng kể: count 0.545 vs 0.551). Em không sửa `segment.py`.

### Kiểm tra khuôn `char_template_mm`

5 biển base cho đúng 7 hộp (base_0000, 0002, 0009, 0011, 0015). Lệch = tâm hộp − tâm khuôn, 1 px = 2 mm:

| vị trí | khuôn (px) | lệch TB px | min..max px | lệch TB mm | rộng hộp TB px | rộng khuôn px |
|---|---|---|---|---|---|---|
| 0 | 7.8–30.2 | −3.0 | −4.5..0.0 | −6.0 | 26.0 | 22.5 |
| 1 | 36.2–58.8 | −1.4 | −2.0..−0.5 | −2.8 | 22.6 | 22.5 |
| 2 | 75.8–98.2 | −2.6 | −3.5..−2.0 | −5.2 | 24.0 | 22.5 |
| 3 | 104.2–126.8 | −2.7 | −4.0..−1.5 | −5.4 | 22.8 | 22.5 |
| 4 | 132.8–155.2 | −3.3 | −4.5..−2.0 | −6.6 | 23.0 | 22.5 |
| 5 | 161.2–183.8 | −3.4 | −4.0..−2.5 | −6.8 | 23.4 | 22.5 |
| 6 | 189.8–212.2 | −2.9 | −5.0..1.0 | −5.8 | 17.4 | 22.5 |

Trung bình |lệch| 2.8 px, lớn nhất 5.0 px. Khuôn khớp về khoảng cách giữa các ký tự (lệch gần như đều nhau), nhưng toàn bộ ký tự thật lệch trái ~3 px (~6 mm) so với khuôn: có thể do quad GT của CCPD ôm cả viền hoặc lệch nhẹ. Với hộp rộng ~23 px, lệch 3 px vẫn cho IoU x ≈ 0.77 nên chưa làm trượt position_hits. **Chưa sửa config** (SHARED); nếu muốn chỉnh thì trừ ~6 mm ở mọi khoảng, cần đo thêm trên nhiều biển.

### Projection + so sánh cca/projection, crop bbox/quad, 2026-11-08, B

`split_lines`: chiếu ngang, hàng > 3% trắng là chữ, > 85% là viền; nối khe ≤ 5% chiều cao, bỏ dòng < 20%. `segment_projection`: bỏ viền/ốc vít (cùng luật CCA) → profile cột trong từng dòng, cột ≥ 10% chiều cao dòng là cột chữ → nối dải cách nhau < `min_gap` (2), nối dải hẹp với dải kề nếu khe ≤ 6% chiều cao (ký tự Hán vỡ) → bỏ dải < `min_width` (4) → dải ≥ 1.7× trung vị cắt tại cột ít trắng nhất trong ± 0.3× trung vị quanh vị trí cắt dự kiến → co hộp theo y → lọc chiều cao, tỉ lệ, diện tích. CCPD toàn biển 1 dòng nên split_lines chỉ kiểm 2 dòng bằng test giả.

Cùng script `experiments/check_segment_all.py`, tập tune n=198.

**cca vs projection** (cố định adaptive, crop quad):

| segment | subset | n | count | pos0 | pos1_6 | all_correct | số 1 |
|---|---|---|---|---|---|---|---|
| cca | base | 150 | 0.620 | 0.873 | 0.891 | 0.440 | 0.02 |
| cca | blur | 12 | 0.417 | 0.500 | 0.625 | 0.167 | 0.00 |
| cca | challenge | 12 | 0.583 | 0.583 | 0.792 | 0.333 | 0.50 |
| cca | db | 12 | 0.167 | 0.083 | 0.181 | 0.000 | 0.00 |
| cca | tilt | 12 | 0.500 | 0.583 | 0.694 | 0.083 | 0.29 |
| **cca** | **ALL** | 198 | 0.571 | 0.768 | **0.814** | 0.369 | 0.05 |
| projection | base | 150 | 0.620 | 0.907 | 0.879 | 0.440 | 0.04 |
| projection | blur | 12 | 0.417 | 0.333 | 0.611 | 0.167 | 0.00 |
| projection | challenge | 12 | 0.583 | 0.583 | 0.778 | 0.333 | 0.50 |
| projection | db | 12 | 0.250 | 0.167 | 0.208 | 0.000 | 0.00 |
| projection | tilt | 12 | 0.583 | 0.667 | 0.681 | 0.083 | 0.00 |
| **projection** | **ALL** | 198 | **0.581** | **0.793** | 0.804 | 0.369 | 0.04 |

**Hòa**: all_correct bằng nhau 0.369; projection đúng hết mà cca sai 13 biển, ngược lại 13 biển (p = 1.0). Script chọn projection chỉ nhờ count_match nhỉnh hơn (0.581 vs 0.571). Mỗi cách thua theo kiểu riêng (`results/figures/segment/compare_segment.png`):
- CCA thua khi ký tự dính với nhiễu dọc hoặc mép viền dọc: base_0042 "06" + chấm nhiễu thành khối, cắt đều ra 3 hộp (9/7); base_0055, base_0094 mép phải thành hộp thừa (8/7); base_0090 chữ Hán vỡ nhiều mảnh nhỏ bị lọc mất (5/7). Projection không bị vì chấm/vệt mảnh không đủ 10% chiều cao cột, và các mảnh chữ Hán vẫn nằm chung một dải cột.
- Projection thua khi ký tự có cột giữa thưa: "H" (base_0033) chỉ có vạch ngang mảnh ở giữa, cột giữa dưới ngưỡng 10% nên bị cắt thành hai nét đứng hẹp và bị loại (6/7); "J" (base_0072) hộp lệch vì phần móc dưới thưa.

**crop bbox vs quad** (cố định adaptive, projection):

| crop | subset | n | count | pos0 | pos1_6 | all_correct |
|---|---|---|---|---|---|---|
| bbox | base | 150 | 0.540 | 0.580 | 0.624 | 0.173 |
| bbox | blur | 12 | 0.417 | 0.250 | 0.500 | 0.083 |
| bbox | challenge | 12 | 0.333 | 0.333 | 0.569 | 0.167 |
| bbox | db | 12 | 0.000 | 0.000 | 0.014 | 0.000 |
| bbox | tilt | 12 | 0.000 | 0.083 | 0.167 | 0.000 |
| **bbox** | **ALL** | 198 | 0.455 | 0.480 | 0.549 | 0.146 |
| **quad** | **ALL** | 198 | **0.581** | **0.793** | **0.804** | **0.369** |

**Quad thắng rõ**: 50 biển chỉ quad đúng hết, 6 biển chỉ bbox đúng (sign test p < 0.001); thắng ở mọi subset, chênh nhất ở tilt và db (bbox count = 0). Lý do: bbox là hình chữ nhật thẳng ôm biển nghiêng nên lẫn nền và viền, chữ bị xiên và lệch khỏi khuôn cố định (base_0002 bbox: đủ 7 hộp nhưng chỉ 3/7 vị trí). Ca bbox thắng (base_0072, 0155) là do quad GT hơi rộng nên mép viền thành hộp thừa.

Tóm lại trên tune: crop **quad** chắc chắn; binarize và segment **chưa phân thắng thua** (chênh ≤ 1 biển). Không đổi config. Hằng số trong segment.py chọn trên chính tune nên số liệu hơi lạc quan; kết luận cuối dựa vào E5/E6 trên test. Điểm nghẽn lớn nhất hiện tại là metric số "1" (trần all_correct ~0.69), tiếp theo là nhóm db (tối, tương phản thấp).

### Chạy lại sau khi merge #6 (luật tâm, aspect min 0.10), 2026-11-08, Bích

Cùng script, tập tune n=198, metric mới. Bảng trên giữ lại để so trước/sau.

| so sánh | cấu hình | count | pos0 | pos1_6 | all_correct | số "1" trúng | đúng riêng |
|---|---|---|---|---|---|---|---|
| binarize (cca, quad) | otsu | 0.556 | 0.788 | 0.820 | 0.515 | 0.88 | 32 |
| | adaptive | 0.566 | 0.818 | **0.896** | 0.515 | 0.88 | 32 |
| segment (adaptive, quad) | **cca** | **0.566** | 0.818 | 0.896 | **0.515** | 0.88 | 18 |
| | projection | 0.545 | **0.828** | **0.906** | 0.490 | 0.89 | 13 |
| crop (adaptive, cca) | bbox | 0.409 | 0.475 | 0.641 | 0.192 | 0.61 | 11 |
| | **quad** | **0.566** | **0.818** | **0.896** | **0.515** | 0.88 | 75 |

Theo subset (adaptive + cca + quad): base 0.613, blur 0.250, challenge 0.167, db 0.083, tilt 0.333.

Nhận xét:
- Luật tâm sửa đúng chỗ: số "1" trúng 0.05 → 0.88, all_correct 0.369 → 0.515.
- **Quad vẫn thắng rõ** (75 vs 11 biển).
- **Otsu vs adaptive vẫn hòa** (0.515 = 0.515, 32 vs 32 biển). Adaptive hơn ở pos1_6 (0.896 vs 0.820) nhưng không thành all_correct vì sai số hộp.
- **CCA nhỉnh hơn projection** (0.515 vs 0.490, 18 vs 13 biển, sign test p ≈ 0.47): chưa đủ để gọi là thắng. Projection trúng vị trí nhiều hơn (pos1_6 0.906) nhưng hay thừa/thiếu hộp (count 0.545) do cắt "H" thành hai nét.
- Không đổi config. Điểm nghẽn còn lại: nhóm db (all 0.083) và count_match (~0.56, tức gần nửa biển vẫn sai số hộp).

### Issue #14: tách ngưỡng gộp mảnh hẹp + 2 gợi ý phụ, 2026-11-08, Bích

Ba thay đổi trong `segment.py`, đo trên tune n=198, crop quad GT, metric luật tâm:
1. **`NARROW_ASPECT = 0.15`** riêng cho luật gộp mảnh hẹp (cả CCA và projection), không dùng chung `char_aspect_range[0]` (đã hạ xuống 0.10 ở #6).
2. **Số phần cắt tính theo khe:** `round((w + khe) / (trung vị + khe))` thay cho `round(w / trung vị)`, khe = trung vị khe giữa các hộp kề. Áp cho `merge_split_boxes` và `_cut_at_valleys`.
3. **Lọc mảnh dẹt sau khi gộp mảnh chồng dọc** (chỉ CCA): nét ngang chữ Hán được gộp vào ký tự trước, mảnh dẹt đứng một mình mới bị bỏ.

all_correct (trong ngoặc: số biển đúng thêm / mất so với chỉ làm bước 1):

| binarize + segment | trước #14 (dùng chung 0.10) | (1) | (1)+(2) | (1)+(3) | (1)+(2)+(3), **chọn** |
|---|---|---|---|---|---|
| otsu + cca | 0.515 | 0.515 | 0.540 (+5/−0) | 0.515 | **0.540** (+5/−0) |
| otsu + projection | 0.566 | 0.596 | 0.596 | 0.596 | **0.596** |
| adaptive + cca | 0.515 | 0.535 | 0.551 (+3/−0) | 0.551 (+4/−1) | **0.566** (+7/−1) |
| adaptive + projection | 0.490 | 0.530 | 0.530 | 0.530 | **0.530** |

- Bước 1 tự nó đã có lợi: hạ min 0.10 trước đây cũng hạ ngưỡng "mảnh hẹp", nên mảnh chữ Hán rộng/cao 0.10–0.15 không còn được gộp. Projection được lợi nhiều nhất (+0.03 / +0.04).
- Bước 2 và 3 chỉ tác động lên CCA. Projection đã cắt ở thung lũng và không có bước gộp mảnh chồng.
- Không tổ hợp nào giảm all_correct. Chênh nhỏ (p ≈ 0.07 cho adaptive + cca, +7/−1), hằng số chọn trên tune, kết luận cuối vẫn dựa vào test.
- Test mới: cả 3 test đều fail với code cũ và pass với code mới.

## Đánh giá

### E0: xuất predictions trên tập test, 2026-11-08, Bích

`python experiments/run_all.py --exp predict --split test` (462 ảnh, ~1.5 phút). Ghi `results/predictions/localization.csv` (4158 dòng) và `segmentation.csv` (7392 dòng = 462 × 16), cột đúng schema SPEC 10.1 / 10.2.

- localization: method `edge` × denoise {none, gaussian, median, bilateral}, mỗi ảnh tối đa top_k = 5 dòng (rank 1..5). Ảnh không có ứng viên vẫn có 1 dòng `rank = 0`, tọa độ trống, `is_tp = False`. `edge_svm` chưa có vì `hog_svm.py` còn TODO. `ms` = thời gian `localize_edge` cả ảnh, lặp lại ở mọi rank.
- segmentation: crop_source {gt, pred} × crop_method {bbox, quad} × binarize {otsu, adaptive} × segmenter {cca, projection}. Crop pred = top-1 của edge + denoise trong config (bilateral), quad pred theo `rectify.quad_method` (approxpoly). Không có ứng viên thì dòng pred có `n_boxes = 0`, mọi cột đúng/sai = False. `ms` = binarize + segment, không gồm crop.
- Lần chạy đầu dùng metric cũ (IoU-x ≥ 0.5). **Đã chạy lại sau khi merge #6** (luật tâm, aspect min 0.10): file CSV hiện tại là bản mới, số mới ở bảng cuối mục này.

Số tổng hợp để Châu Anh đối chiếu khi triage (KHÔNG dùng để chọn tham số, đây là tập test):

| denoise | P | R | F1 | R@5 | không có ứng viên | ms/ảnh |
|---|---|---|---|---|---|---|
| none | 0.376 | 0.314 | 0.342 | 0.370 | 76 | 26 |
| gaussian | 0.466 | 0.435 | 0.450 | 0.535 | 31 | 26 |
| median | 0.441 | 0.394 | 0.416 | 0.496 | 49 | 31 |
| bilateral | 0.593 | 0.545 | 0.568 | 0.667 | 37 | 109 |

Recall top-1 (bilateral) theo subset: base 0.609, blur 0.357, challenge 0.429, db 0.321, tilt 0.286.

Tách ký tự, **metric cũ** (lần chạy đầu, giữ để so):

| crop_source | crop | binarize | segment | count | pos0 | pos1_6 | all_correct |
|---|---|---|---|---|---|---|---|
| gt | quad | otsu | cca | 0.569 | 0.786 | 0.766 | 0.381 |
| gt | quad | otsu | projection | 0.665 | 0.825 | 0.797 | 0.426 |
| gt | quad | adaptive | cca | 0.539 | 0.790 | 0.793 | 0.364 |
| gt | quad | adaptive | projection | 0.576 | 0.816 | 0.793 | 0.361 |
| gt | bbox | adaptive | cca | 0.450 | 0.504 | 0.616 | 0.173 |
| pred | quad | adaptive | projection | 0.290 | 0.411 | 0.353 | 0.095 |
| pred | bbox | otsu | projection | 0.214 | 0.221 | 0.276 | 0.054 |

(Dòng bbox / pred chỉ ghi tổ hợp có all_correct cao nhất; đủ 16 tổ hợp xem trực tiếp trong CSV.)

Khoảng cách gt → pred (0.43 → ~0.09 all_correct) là phần lỗi do định vị (SPEC 9.5): top-1 chỉ đúng 54.5% ảnh, nên phần lớn lỗi tổng thể nằm ở bước định vị chứ không phải tách ký tự.

**Chạy lại sau khi merge #6** (metric luật tâm, `char_aspect_range` min 0.10), cùng lệnh. Định vị không đổi (bilateral top-1 R = 0.545). Tách ký tự:

| crop_source | crop | binarize | segment | count | pos0 | pos1_6 | all_correct |
|---|---|---|---|---|---|---|---|
| gt | quad | otsu | cca | 0.556 | 0.792 | 0.814 | 0.513 |
| gt | quad | otsu | projection | 0.643 | 0.829 | 0.867 | **0.587** |
| gt | quad | adaptive | cca | 0.528 | 0.820 | 0.875 | 0.470 |
| gt | quad | adaptive | projection | 0.524 | 0.870 | 0.910 | 0.474 |
| gt | bbox | adaptive | cca | 0.457 | 0.558 | 0.662 | 0.249 |
| gt | bbox | otsu | cca | 0.444 | 0.556 | 0.597 | 0.249 |
| pred | quad | otsu | projection | 0.281 | 0.418 | 0.370 | 0.141 |
| pred | quad | adaptive | projection | 0.279 | 0.459 | 0.433 | 0.139 |
| pred | bbox | otsu | cca | 0.216 | 0.212 | 0.306 | 0.069 |

all_correct theo subset (gt + quad + adaptive + cca, cấu hình thắng trên tune): base 0.571, blur 0.071, challenge 0.107, db 0.214, tilt 0.214.

Lưu ý: trên **test**, otsu + projection (0.587) cao hơn adaptive + cca (0.470), ngược với **tune** (adaptive = otsu, cca nhỉnh hơn projection). Không chọn lại cấu hình theo test; ghi vào phần thảo luận rằng chênh lệch giữa các tổ hợp nhỏ và không ổn định giữa hai tập. Khoảng cách gt → pred (0.59 → 0.14) vẫn cho thấy định vị là nguồn lỗi chính.

### E5, E6 trên tập test, 2026-11-08, Bích

`python experiments/run_all.py --exp binarize` và `--exp segmentation`. Cả hai gom số từ `results/predictions/segmentation.csv` (E0); thiếu file hoặc khác split thì tự chạy E0 trước. E0 đã chạy lại với code sau #14 (NARROW_ASPECT, cắt theo khe, lọc mảnh dẹt sau khi gộp). Bảng: `results/tables/e5_binarize.csv`, `e6_segmentation.csv`.

**E5: otsu vs adaptive** (crop gt + quad, segment cca), all_correct:

| subset | n | otsu | adaptive |
|---|---|---|---|
| base | 350 | **0.666** | 0.611 |
| blur | 28 | **0.143** | 0.071 |
| challenge | 28 | 0.143 | **0.214** |
| db | 28 | **0.393** | 0.250 |
| tilt | 28 | **0.286** | 0.214 |
| ALL | 462 | **0.563** | 0.509 |

Adaptive trúng vị trí nhiều hơn (pos0 0.859 vs 0.805, pos1_6 0.875 vs 0.815) nhưng sai số hộp nhiều hơn (count 0.567 vs 0.606), nên all_correct thấp hơn. Trên tune hai cách hòa (0.540 vs 0.566 sau #14). Config giữ `otsu`.

**E6: cca vs projection × gt/pred** (binarize theo config = otsu, crop quad), all_correct:

| subset | cca gt | projection gt | cca pred | projection pred |
|---|---|---|---|---|
| base | 0.666 | **0.749** | 0.171 | 0.191 |
| blur | 0.143 | 0.214 | 0.000 | 0.036 |
| challenge | 0.143 | 0.214 | 0.036 | 0.000 |
| db | **0.393** | 0.250 | 0.071 | 0.036 |
| tilt | 0.286 | 0.286 | 0.036 | 0.036 |
| ALL | 0.563 | **0.625** | 0.139 | 0.151 |

- Với otsu, projection hơn cca ở crop gt (0.625 vs 0.563, count 0.680 vs 0.606). Trên tune với otsu cũng vậy (0.596 vs 0.540), nên lần này hai tập nhất quán. Config `segment.method` vẫn là `cca`; đổi hay không thì nhóm quyết (file SHARED).
- Khoảng cách gt → pred: 0.625 → 0.151 (projection). Lỗi tổng thể chủ yếu do định vị (bilateral top-1 R = 0.545), đúng như SPEC 9.5.
- SPEC 9.4 (P/R/F1 theo hộp gán tay): `char_boxes.csv` chưa có biển nào nên cột `char_*` để trống. Gán xong 30 biển thì chạy lại `--exp segmentation`, không cần chạy lại E0.

### run_all E2/E3/E4/E7 (#11), 2026-11-10

Chạy: `PYTHONPATH=src python experiments/run_all.py --exp filters|localization|rectify|runtime` (mặc định `--split test`, không `--limit`; cần `models/svm.joblib` từ `experiments/train_hog_svm.py` chạy sau khi merge #22). Mỗi bảng có thêm dòng chia theo `subset` và dòng `ALL`. Phụ thuộc #22 (localize_edge đa tỉ lệ) và #21 (hog_svm); số dưới đây là của bản đã gộp cả hai.

Kỷ luật tune/test: E2 và E3 chạy trên tune (198 ảnh) lẫn test (462 ảnh), cột `split` phân biệt. Cột `chosen` đánh dấu giá trị chọn **chỉ theo F1 ALL trên tune** (hòa thì theo thứ tự cố định: `DENOISES` cho E2, `edge` trước `edge_svm` cho E3, không xét tốc độ); E3 đọc denoise đã chọn từ `e2_filters.csv`, E4 và E7 đọc method + denoise từ `e3_localization.csv` / `e2_filters.csv`. Khi đọc, `_chosen` chỉ dùng lại file có sẵn nếu n của dòng ALL tune bằng số record tune của lần chạy hiện tại (kể cả sau `--limit`), không thì chạy lại E2/E3; luôn in file và n nguồn. E2/E3/E4/E7 từ chối `--split qual` và danh sách rỗng bằng thông báo rõ. Số test chỉ để báo cáo.

**E2 bộ lọc** (`tables/e2_filters.csv`, localize_edge, dòng ALL; chọn: bilateral)

| split | denoise | P | R | F1 | R@5 | ms/ảnh |
|---|---|---|---|---|---|---|
| tune | none | 0.598 | 0.571 | 0.584 | 0.657 | 358 |
| tune | gaussian | 0.630 | 0.601 | 0.615 | 0.682 | 355 |
| tune | median | 0.637 | 0.611 | 0.624 | 0.697 | 371 |
| tune | bilateral | 0.775 | 0.747 | 0.761 | 0.828 | 406 |
| test | none | 0.610 | 0.576 | 0.592 | 0.645 | 353 |
| test | gaussian | 0.647 | 0.615 | 0.630 | 0.712 | 355 |
| test | median | 0.616 | 0.584 | 0.600 | 0.699 | 400 |
| test | bilateral | 0.729 | 0.682 | 0.705 | 0.792 | 414 |

Bilateral hơn rõ trên cả hai tập (F1 test 0.705 vs 0.592-0.630). Sau #22 chênh thời gian giữa các bộ lọc gần như biến mất vì ba lượt close đa tỉ lệ + NMS chiếm phần lớn (~300+ ms); máy lúc đo đang tải nặng (nhiều tiến trình khác) nên ms chỉ để so tương đối.

**E3 định vị** (`tables/e3_localization.csv`, denoise = bilateral; chọn: edge_svm). Test:

| method | subset | n | P | R | F1 | R@1 | R@3 | R@5 |
|---|---|---|---|---|---|---|---|---|
| edge | base | 350 | 0.771 | 0.751 | 0.761 | 0.751 | 0.871 | 0.874 |
| edge | blur | 28 | 0.750 | 0.643 | 0.692 | 0.643 | 0.643 | 0.643 |
| edge | challenge | 28 | 0.619 | 0.464 | 0.531 | 0.464 | 0.500 | 0.500 |
| edge | db | 28 | 0.409 | 0.321 | 0.360 | 0.321 | 0.429 | 0.429 |
| edge | tilt | 28 | 0.500 | 0.429 | 0.462 | 0.429 | 0.571 | 0.571 |
| edge | ALL | 462 | 0.729 | 0.682 | 0.705 | 0.682 | 0.790 | 0.792 |
| edge_svm | base | 350 | 0.856 | 0.834 | 0.845 | 0.834 | 0.874 | 0.874 |
| edge_svm | blur | 28 | 0.667 | 0.571 | 0.615 | 0.571 | 0.643 | 0.643 |
| edge_svm | challenge | 28 | 0.667 | 0.500 | 0.571 | 0.500 | 0.500 | 0.500 |
| edge_svm | db | 28 | 0.500 | 0.393 | 0.440 | 0.393 | 0.429 | 0.429 |
| edge_svm | tilt | 28 | 0.583 | 0.500 | 0.538 | 0.500 | 0.571 | 0.571 |
| edge_svm | ALL | 462 | 0.803 | 0.751 | 0.776 | 0.751 | 0.792 | 0.792 |

Tune ALL: edge F1 0.761 (R@5 0.828), edge_svm F1 0.817 (R@5 0.828). SVM không thêm ứng viên, chỉ xếp lại: R@5 hai bên bằng nhau (0.792 test), cải thiện hoàn toàn nằm ở R@1 (0.682 -> 0.751 test, +32 ảnh: base +29, challenge +1, db +2, tilt +2, blur -2). Trần là R@5 ≈ 0.79: khoảng 21% ảnh test không có ứng viên đúng trong top-5 (db 57%, challenge 50%, tilt 43% thiếu), nên muốn tăng tiếp phải sửa sinh ứng viên chứ không phải xếp hạng. Các nhóm ngoài base chỉ 28 ảnh, chênh ±1-2 ảnh (0.036/ảnh) nên đừng đọc chênh lệch nhỏ ở blur/db/tilt. ms edge_svm = localize_edge + chấm SVM (~+14 ms). Top-1 không lọc theo `score_threshold` (giữ Recall@k).

**E4 nắn** (`tables/e4_rectify.csv`, test, binarize Otsu + CCA, định vị = edge_svm + bilateral). `crop_source`: `gt` crop từ bbox/quad thật, `pred` top-1 trên mọi ảnh (các cột chấm trên crop; định vị sai chưa bị loại, xem mục "Góp ý giữa kỳ của thầy"), `pred_tp` chỉ 347 ảnh top-1 đúng IoU ≥ 0.5. corner_error (px ảnh gốc) chỉ tính trên 347 ảnh đó; với crop bbox, quad ngầm là 4 góc bbox pred.

| crop_source | crop | n | corner mean / median | count_match | pos0_acc | pos1_6_acc | all_correct |
|---|---|---|---|---|---|---|---|
| gt | bbox | 462 | - | 0.452 | 0.571 | 0.597 | 0.262 |
| gt | quad | 462 | - | 0.606 | 0.805 | 0.815 | 0.563 |
| pred | bbox | 462 | 25.2 / 19.4 | 0.262 | 0.266 | 0.391 | 0.093 |
| pred | quad | 462 | 16.3 / 13.8 | 0.400 | 0.496 | 0.518 | 0.195 |
| pred_tp | bbox | 347 | 25.2 / 19.4 | 0.346 | 0.329 | 0.498 | 0.124 |
| pred_tp | quad | 347 | 16.3 / 13.8 | 0.513 | 0.625 | 0.641 | 0.259 |

Warp quad thắng crop bbox ở mọi cột trên ALL và trên nhóm base: corner_error 25.2 -> 16.3 px, all_correct (pred_tp) 0.124 -> 0.259, và với crop gt 0.262 -> 0.563 (cô lập hẳn khỏi lỗi định vị). Ngoại lệ là nhóm blur (pred_tp, n = 16): bbox nhỉnh hơn quad ở all_correct (0.125 vs 0.000), count_match (0.125 vs 0.063) và pos1_6_acc (0.240 vs 0.229), dù corner_error của quad vẫn tốt hơn (16.0 vs 22.8 px); chênh 1-2 ảnh (1 ảnh = 0.063) nên chưa kết luận được. Nhóm tilt (n = 14) all_correct hòa ở 0 vì cả hai đều hỏng hết, nhưng quad vẫn hơn rõ ở corner (68.0 vs 28.9 px) và count_match (0.429 vs 0.000), đúng kỳ vọng vì bbox không bù được độ nghiêng. Chênh giữa `gt` và `pred_tp` (all_correct quad 0.563 vs 0.259) cho thấy lỗi định vị dù IoU ≥ 0.5 vẫn làm hỏng nửa số biển ở bước tách ký tự: quad pred lệch ~16 px so với quad thật.

**E7 thời gian** (`tables/e7_runtime.csv`, test n = 462, pipeline edge_svm + bilateral + quad + otsu + cca, một tiến trình, ms/ảnh, dòng ALL)

| bước | n | mean | p95 |
|---|---|---|---|
| preprocess (resize, gray, CLAHE, denoise) | 462 | 183.9 | 400.7 |
| localize_other (Sobel, morph đa tỉ lệ, lọc, NMS; ước lượng) | 462 | 213.3 | 524.3 |
| hog_svm | 462 | 13.9 | 27.7 |
| quad | 432 | 2.6 | 6.6 |
| rectify | 432 | 1.2 | 2.7 |
| binarize | 432 | 0.22 | 0.54 |
| segment | 432 | 1.6 | 3.5 |
| total_edge (không SVM) | 462 | 402.3 | 793.7 |
| total | 462 | 416.3 | 810.0 |

Pipeline đọc denoise/method từ E2/E3 (bilateral, edge_svm) qua `_chosen`, binarize/segment từ config. `localize_other` = t(localize_edge) - t(preprocess gọi riêng), chặn dưới 0, chỉ là ước lượng; khởi động chỉ trên ảnh đầu. Mọi bước sau định vị cộng lại < 8 ms; định vị chiếm ~97% thời gian, trong đó tiền xử lý ~44% (bilateral d = 11 trên ảnh 800 px) và Sobel + morph đa tỉ lệ ~51%; SVM chỉ ~3.3%. 30 ảnh không có ứng viên nên n = 432 ở các bước sau quad. Tilt chậm nhất (total 450 ms), db nhanh nhất (332 ms). **Lưu ý đo:** máy chạy nhiều tiến trình Python khác cùng lúc nên số tuyệt đối cao hơn nhiều so với đo ở E0 (bilateral ~109 ms) và p95 rộng; dùng tỉ lệ giữa các bước, đo lại trên máy rảnh nếu cần số tuyệt đối cho báo cáo.

### E0, E5, E6 chạy lại với phương pháp tốt nhất (edge_svm + bilateral), 2026-11-10, Bích

E0 giờ đọc lựa chọn từ bảng E3 / E2 (trên tune: `edge_svm`, `bilateral`) để crop pred (SPEC 9.5), thay cho `edge` cố định. `localization.csv` có thêm method `edge_svm` × 4 denoise (9466 dòng, trước 4158). Chạy E0 trên test mất ~5.5 phút. Dùng code sau #21, #22, #23 (kernel close đa tỉ lệ, nới bộ lọc, HOG + SVM).

E5 (crop gt) không đổi: otsu 0.563, adaptive 0.509.

E6, all_correct ALL (binarize otsu, crop quad):

| segment | gt | pred (trước: edge, code cũ) | pred (giờ: edge_svm) |
|---|---|---|---|
| cca | 0.563 | 0.139 | **0.195** |
| projection | **0.625** | 0.151 | **0.219** |

Crop pred tăng khoảng 40% tương đối nhờ định vị tốt hơn (top-1 R trên test 0.545 → 0.751). Số cca pred 0.195 khớp với E4 (`pred`, quad). Khoảng cách gt → pred vẫn lớn (0.625 → 0.219 chấm trên crop, 0.216 khi đòi định vị đúng, xem mục "Góp ý giữa kỳ của thầy"): ngoài 25% ảnh định vị sai, quad pred lệch trung bình 16 px (E4) cũng làm hỏng crop. Ngay cả trên ảnh định vị đúng, all_correct chỉ 0.259 (E4 `pred_tp`), so với 0.563 khi crop bằng quad thật.

## Triage lỗi

Phần của A (SPEC 2.3), file `experiments/triage_failures.py`, test `tests/test_triage.py`. Phụ thuộc: `triage_failures.py` import các hàm của `run_all.py` (phần của B) như `_chosen`, `_load_svm`, `segmentation_rows`, `midterm_cfg`, `check_split_config`, `E10_CONFIGS`; đổi tên hoặc đổi chữ ký các hàm này sẽ làm hỏng triage (test_triage bắt lỗi import). SPEC không định nghĩa hàm hay định dạng cho bước này, nên thiết kế tối thiểu: đọc `predictions/{localization,segmentation,segmentation_final}.csv` (E0) và `end_to_end.csv` (E10), mỗi ảnh test gán đúng MỘT bước lỗi chính theo thứ tự pipeline. Chạy (từ #66): `run_all.py --exp predict`, `--exp end_to_end`, rồi `triage_failures.py`, cả ba với `--config config/test_gk.yaml`.

Cấu hình: định vị `edge_svm` + `bilateral` (E3/E2 chọn trên tune), crop `quad`, binarize `otsu`, tách `cca` (cấu hình giữa kỳ; từ #66 script chạy cả projection và pipeline cuối kỳ, xem mục Triage trước và sau cuối kỳ).

Định nghĩa bước lỗi (ưu tiên từ trên xuống):

| bước | điều kiện |
|---|---|
| `loc_no_candidate` | không ứng viên top_k nào IoU ≥ 0.5; nhãn phụ `gt_too_small` (area_ratio < 0.008), `gt_too_large` (> 0.16), `other` |
| `loc_rank` | có ứng viên đúng nhưng không phải top-1 |
| `rectify` | top-1 đúng, không all_correct, sai số góc quad > ngưỡng |
| `segment_count` | top-1 đúng, nắn ổn, số hộp ≠ 7 |
| `segment_position` | đủ 7 hộp nhưng có vị trí không trúng khuôn |
| `ok` | top-1 đúng và all_correct |

Ngưỡng sai số góc = **22.30 px** = phân vị 95 của corner_error trên tune, trong số ảnh top-1 đúng và tách đúng hết (n = 50 / 159; trung vị 10.84 px; nhóm top-1 đúng nhưng tách sai có trung vị 19.84 px). Nghĩa là vượt khoảng sai số mà ảnh tách tốt chịu được. Ngưỡng chọn trên tune, không đụng test. Đơn vị là pixel của ảnh gốc (corner_error tính trên ảnh gốc), nên ngưỡng 22.30 px phụ thuộc kích thước biển trong ảnh; không so trực tiếp với ngưỡng theo tỉ lệ. Ảnh nắn lệch nhưng vẫn tách đúng thì là `ok`, không tính là lỗi. Top-1 sai không bao giờ là `ok`.

Số ảnh test (n = 462), cùng nguồn `results/tables/triage_stage_counts.csv`:

| bước | base (350) | blur (28) | challenge (28) | db (28) | tilt (28) | ALL | % |
|---|---|---|---|---|---|---|---|
| loc_no_candidate | 44 | 10 | 14 | 16 | 12 | 96 | 20.8 |
| loc_rank | 14 | 2 | 0 | 1 | 2 | 19 | 4.1 |
| rectify | 40 | 4 | 4 | 2 | 9 | 59 | 12.8 |
| segment_count | 100 | 11 | 7 | 4 | 1 | 123 | 26.6 |
| segment_position | 67 | 1 | 1 | 2 | 4 | 75 | 16.2 |
| ok | 85 | 0 | 2 | 3 | 0 | 90 | 19.5 |

Đối chiếu: ok = 90 = all_correct 0.195 của E6 (cca, pred); loc_no_candidate + loc_rank = 115 = 462 − 347 (top-1 edge_svm). Với projection: loc không đổi, rectify 63, segment_count 97, segment_position 87, ok 100 (0.216). E6 projection pred ghi 0.219 (= 101 ảnh): chênh 1 ảnh là ảnh top-1 sai (nằm ở `loc_*`) nhưng tách đúng cả 7 ký tự một cách tình cờ; triage không bao giờ gán `ok` cho top-1 sai (xem định nghĩa trên), còn E6 đếm theo all_correct bất kể top-1.

`loc_no_candidate` = 96: 30 ảnh không có ứng viên nào, 66 ảnh có ứng viên nhưng đều IoU < 0.5. Nhãn phụ: `gt_too_small` 12 (base 3, blur 1, challenge 7, db 1), `gt_too_large` 0, `other` 84. Tức bộ lọc area_ratio chỉ giải thích 12/96; phần lớn là ứng viên có mặt nhưng lệch hoặc không có.

Bảng chéo crop gt × crop pred (số ảnh, ALL; cột = bước lỗi của crop pred, hàng = trạng thái tách trên crop gt, `triage_gt_vs_pred.csv`):

| crop gt \ bước pred | loc_no_candidate | loc_rank | rectify | segment_count | segment_position | ok |
|---|---|---|---|---|---|---|
| ok (260) | 34 | 8 | 32 | 64 | 56 | 66 |
| segment_count (182) | 57 | 8 | 21 | 57 | 15 | 24 |
| segment_position (20) | 5 | 3 | 6 | 2 | 4 | 0 |

Đọc bảng: trong 257 ảnh top-1 đúng nhưng vẫn lỗi (rectify + segment), 152 ảnh tách đúng khi crop gt, nghĩa là lỗi do crop pred (nắn / bbox không khít); 105 ảnh tách sai kể cả crop gt, lỗi do bộ tách. 42 ảnh gt-ok bị loc_no_candidate (34) hoặc loc_rank (8) là lỗi thuần của định vị. 24 ảnh có crop gt lỗi (tách sai) nhưng crop pred lại `ok`: crop pred tình cờ cho kết quả tách tốt hơn crop gt (viền cắt khác nên ký tự không dính), tức 24/202 ảnh crop gt lỗi (12%), không phải hiếm.

Quan sát định tính (đọc lưới ở `results/failures/<bước>/`, 12 ảnh mỗi bước chọn theo seed 42):
- `loc_no_candidate`: (1) ứng viên top-1 bao cả biển lẫn phần thân xe/khung (box cao hơn nhiều, IoU thấp dù nhìn bằng mắt là trúng); biển nghiêng bị bbox ngang phạt nặng; (2) biển bị dính vào lưới tản nhiệt / cản nên vùng đóng hình thái không tách ra; (3) ảnh `challenge` nắng gắt, nhợt màu: mặt nạ morph phủ cả nền nhà, biển điểm rất thấp (0.01). 47/96 ảnh có crop pred 0 hộp ký tự.
- `loc_rank`: 18/19 ảnh biển đúng ở hạng 2. Top-1 hay là chữ hãng xe / logo trên đầu xe (cạnh đứng dày, ví dụ "FORLAND") điểm SVM cao hơn biển thật.
- `rectify`: warp thường cắt cụt hoặc làm lệch biển nên crop thiếu ký tự, không phải thừa hộp. Trong 59 ảnh `rectify`, n_boxes_pred = 0 (8 ảnh), 1 (4), 2 (1), 3 (1), 4 (5), 5 (13), 6 (9), 7 (13), 8 (4), 9 (1): chỉ 5/59 ảnh có 8-9 hộp, 41/59 có ≤ 6 hộp (trung bình 4.75). Sai số góc trung bình 34.9 px. Nằm nhiều ở `tilt` (9/28) và `base`.
- `segment_count`: chủ yếu 6 hộp (54/123) do ký tự Hán dính ký tự A (cả crop gt cũng vậy), và 8 hộp (27/123) do mảnh nền / khung biển ở mép; 64/123 ảnh này tách đúng trên crop gt.
- `segment_position`: đủ 7 hộp nhưng lệch khuôn vài pixel, thường ở ký tự Hán (nét rời, dính A), "1" hẹp và chữ cuối chạm viền; crop pred hơi lệch/co làm cả dãy trượt khỏi khuôn.
- Theo subset (meta trung bình, `triage_stage_meta.csv`): ảnh `ok` có tilt_h/tilt_v trung bình cao nhất (86 / 82) so với `loc_no_candidate` (48 / 47), `rectify` (66 / 63); blur trung bình ok 58 so với loc_no_candidate 45. Chiều của tilt/blur theo mã hóa CCPD, chỉ dùng so sánh tương đối.
- `blur` / `challenge` / `tilt` / `db` gần như không có ảnh ok (0–3/28), lỗi rơi chủ yếu ở định vị và nắn, trừ `blur`: định vị 12 (10 + 2) bằng tách ký tự 12 (11 + 1), không phải chủ yếu ở định vị; `base` mất nhiều nhất ở tách ký tự (167/350).

### Đo lại thời gian (máy ít tải), 2026-11-11

Chạy lại E2 và E7 trên máy ít tải (cùng cấu hình; mọi số P/R/F1/count giống hệt lần trước, chỉ ms khác). Số ms ở các mục E2/E7 phía trên (đo lúc máy tải nặng) chỉ còn giá trị so sánh tương đối; dùng số dưới đây làm số tuyệt đối.

E2 ms/ảnh (localize_edge, test n = 462, tune 198):

| denoise | test | tune |
|---|---|---|
| none | 84.7 | 97.4 |
| gaussian | 82.4 | 95.0 |
| median | 93.2 | 107.7 |
| bilateral | 111.1 | 132.5 |

Đảo ngược so với lần đo lúc máy tải: trước đây ghi "chênh thời gian giữa các bộ lọc gần như biến mất" (test 353-414 ms), nay bilateral chậm hơn rõ: +18 ms so với median, +26 ms so với none, +29 ms so với gaussian (test). Chênh cũ nhiều khả năng bị che bởi nhiễu tải máy (không phải do #22 làm mất chênh).

E7 ms/ảnh (test n = 462, dòng ALL, pipeline edge_svm + bilateral + quad + otsu + cca):

| bước | n | mean | p95 |
|---|---|---|---|
| preprocess | 462 | 69.8 | 134.3 |
| localize_other | 462 | 63.5 | 149.3 |
| hog_svm | 462 | 4.8 | 10.8 |
| quad | 432 | 0.97 | 2.2 |
| rectify | 432 | 0.34 | 0.59 |
| binarize | 432 | 0.10 | 0.18 |
| segment | 432 | 0.43 | 0.76 |
| total_edge (không SVM) | 462 | 135.0 | 247.7 |
| total | 462 | 139.8 | 262.2 |

Theo subset (total): base 143.1, blur 128.9, challenge 88.5, db 92.6, tilt 208.4 ms. Tỉ lệ các bước đã dịch so với lần đo tải nặng: preprocess 44% -> 50% của total (bilateral d = 11), Sobel + morph đa tỉ lệ 51% -> 45%, SVM 3.3% -> 3.4%. Mọi bước sau định vị cộng < 2 ms. Vì tỉ lệ cũng đổi theo tải máy nên không dùng tỉ lệ làm kết luận chắc chắn; tổng thời gian ~140 ms/ảnh (~3x nhanh hơn lần đo tải).

### Góp ý giữa kỳ của thầy: chấm toàn quy trình, thước khuôn, E1, E5, 2026-12-23, Bích

Kế hoạch và danh sách từng góp ý: `plan/gop-y-thay.md`. Không chạy phương pháp cuối kỳ nào trên test.

**Chấm toàn quy trình** (`experiments/regrade_midterm.py`, từ `results/predictions_gk/`, dự đoán từng ảnh của lần chạy test 4/12; không chạy lại; thư mục này phải có `localization.csv`, `segmentation.csv` và `triage_per_image.csv` bản giữa kỳ). Đủ 7 hộp trên crop pred khi định vị sai vẫn được tính, đúng như thầy chỉ ra:

| crop, bộ tách (Otsu) | count_match crop → toàn quy trình | all_correct crop → toàn quy trình |
|---|---|---|
| bbox, CCA | 121 → 120 | 43 → 43 |
| bbox, projection | 122 → 120 | 45 → 45 |
| quad, CCA | 185 → 178 | 90 → 90 |
| quad, projection | 195 → 192 | 101 → **100** (0.219 → 0.216; `base_0471`, IoU 0.496) |

Toàn quy trình, projection đúng riêng 28, CCA đúng riêng 18 (sign test p = 0.18): chưa kết luận được, khác với crop gt (47 / 18, p < 0.001). Sai số góc / đường chéo biển, trung vị: bbox 7.6%, quad 5.1% (347 ảnh).

**Thước khuôn và hộp 2D** (`experiments/check_ruler.py`, 30 biển gán tay, cấu hình giữa kỳ; 120/120 dòng trùng lần chạy giữa kỳ). Số biển đạt, khuôn giữa kỳ / hộp 2D: gt CCA 17 / 16, gt projection 19 / 19, pred CCA 6 / 11, pred projection 7 / 14. Crop pred lệch thì hộp đúng ký tự vẫn trượt khuôn, nên thước khuôn chấm thấp khoảng một nửa ở crop pred. Thước E7 cho kết quả tương tự (pred 5 và 6).

**Nhãn gán tay thiên về CCA:** 147/210 hộp trùng tuyệt đối với hộp Otsu + CCA mà `label_chars.py` gợi ý sẵn (14/30 biển trùng cả 7); projection trùng 50/210. F1 của CCA trên bộ này lạc quan.

**E1 theo loại nền** (`experiments/color_regions.py`, tune, tứ giác biển thật). b − H theo cặp ảnh: toàn bộ nền +0.003 [−0.009, 0.015], vành sát biển **+0.045 [0.032, 0.061]**, ứng viên sai của `localize_edge` +0.013 [−0.006, 0.034] (117 ảnh). b chỉ hơn H rõ ở mép biển, đúng chỗ quad `lines` dùng. Pixel S < 40: 11% trong biển, 36% ở vành, 43% ở toàn bộ nền.

**E5.** Tune, thước E7, Otsu so với adaptive (đúng riêng): CCA 26 / 38 (p = 0.17), projection 30 / 32 (p = 0.90), template 7 / 11 (p = 0.48) (`check_channels.py`, không có `clean_binary`; `c3c_channels.csv` đã sinh lại bằng thước E7). Test giữa kỳ với projection: 90 / 43 (p < 0.001), với CCA 90 / 65 (p = 0.054).

**Đoán cực tính** (`experiments/check_polarity.py`, tune): đảo sai 12/198 (gt), 13/198 (pred). Nguyên nhân chính: Otsu tách biển khỏi phần tối ở mép crop. Không bao giờ đảo: gt 151 → 155, pred 116 → 115. Thử tính ngưỡng Otsu trên phần giữa biển (bỏ 8 px ngang, 10 px dọc): gt 157, pred 119 (thêm 6, mất 3); bỏ 12 và 14 px: gt 150, pred 115. Lợi nhỏ và nhạy với lề nên không dùng.

### E3, E4, E6 có dòng cuối kỳ (#64), 2026-12-23, Châu Anh

Chỉ chạy tune (n = 198). Số tune lạc quan: ranker, khuôn template và cách nắn đều đã chọn có dùng tập này.

**E3** (`edge` / `edge_svm` trùng bảng cũ):

| method | P | R@1 | R@3 | R@5 |
|---|---|---|---|---|
| edge | 0.775 | 0.748 | 0.823 | 0.828 |
| edge_svm | 0.833 | 0.803 | 0.828 | 0.828 |
| color (một mình, điểm heuristic) | 0.670 | 0.667 | 0.884 | 0.909 |
| **ranked** (cạnh + màu, xếp hạng lại) | **0.924** | **0.924** | 0.955 | 0.955 |

**E6**, đủ hộp và khớp khuôn, Otsu. pred là toàn quy trình (định vị sai tính là hỏng). Hai cột khuôn = `e2e_all` / `e2e_all_gk`:

| config | bộ tách | crop | khuôn cuối kỳ | khuôn giữa kỳ |
|---|---|---|---|---|
| giua_ky | cca | gt | 0.561 | 0.540 |
| giua_ky | projection | gt | 0.611 | 0.596 |
| cuoi_ky | template | gt | 0.874 | 0.778 |
| giua_ky | cca | pred | **0.101** | **0.253** |
| giua_ky | projection | pred | 0.106 | 0.263 |
| cuoi_ky | cca | pred | 0.359 | 0.374 |
| cuoi_ky | projection | pred | 0.369 | 0.374 |
| cuoi_ky | template | pred | **0.530** | **0.495** |

- **Khi so trước/sau phải báo cả hai khuôn.** Trên crop giữa kỳ (`approxpoly`), đổi khuôn chấm làm cùng một dự đoán đi từ 0.253 xuống 0.101. Chỉ báo khuôn mới thì mức tăng bị thổi phồng (0.101 → 0.530); theo khuôn cũ là 0.253 → 0.495. Độ đo không phụ thuộc khuôn là tỉ lệ đọc đúng trọn biển ở E10.
- **Bẫy đã sửa:** config mặc định giờ là `quad_method: lines`, nên E0/E4 chạy lại sẽ ra dòng "giữa kỳ" với nắn cuối kỳ. Đã ghim `approxpoly`. E7 đã ghim ở #65; E8 ghim ở #68.
- E4: trên `ranked`, sai số góc trung vị bbox 16.7 px, `approxpoly` 12.9 px, `lines` 8.4 px (183 ảnh định vị đúng).
- Đối chiếu: E6 `template` pred khớp E10 `cuoi_ky_1gt` ở cả 198 ảnh (`loc_ok` và `seg_ok`); gt giữa kỳ theo khuôn cũ ra đúng 0.540 / 0.596 đã báo cáo.
- `template` luôn trả 7 hộp nên `count_match` luôn bằng 1, không dùng để so.
- File `predictions/segmentation.csv` tạo trước thay đổi này không dùng lẫn được (có thể nắn bằng `lines`, thiếu `all_correct_gk`): E5, E6, triage gặp file cũ sẽ dừng và báo chạy lại `--exp predict`, không tự ghi đè.
- Triage đọc `all_correct` theo khuôn cuối kỳ: trên tune, cấu hình giữa kỳ chỉ còn 20 ảnh `ok` (khuôn cũ: 50) và ngưỡng sai số góc thành 27.33 px (đã báo cáo: 22.30). Đã xử lý ở #66: chấm bằng cả hai khuôn, bảng giữa kỳ dùng khuôn cũ.

### Bộ nộp cuối kỳ (#72), 2026-12-24, Bích

- PDF giữa kỳ 41 trang (40 trang tính theo quy định). Mã nguồn chương tăng từ khoảng 78 lên 111 nghìn ký tự, thêm 10 bảng, 3 hình (chưa kể bảng mới ở #72), nên **ước lượng khoảng 55 trang** nếu không chuyển gì. Đã chuyển phần tinh chỉnh tham số và phần hộp ký tự gán tay sang phụ lục (khoảng 5 trang). Số trang thật phải biên dịch mới biết; sau Mốc 3 còn thêm bảng E3, E4, E6, E7, triage.
- Bảng E7 giữa kỳ trong `results/tables/e7_runtime.csv` là lần đo lại 04/12 (144.6 ms), báo cáo ghi lần đo 11/11 (139.8 ms). Notebook ghi chú chỗ này.
- **E9 cần `models/ocr_svm.joblib`.** File này không có trong git; thiếu thì `--exp ocr` dừng ngay từ đầu.

### E7 đo trong một lượt chạy, thêm pipeline cuối kỳ (#65), 2026-12-23, Châu Anh

Chỉ chạy tune (n = 198), đây là lần đo thử; số chính thức đo trên test ở Mốc 3. Máy: Intel Core Ultra 9 185H, 22 luồng, Windows 11, cắm sạc, Power mode = Best performance. Mỗi ảnh chạy ba cấu hình liền nhau, xoay thứ tự. Đo hai lượt; lượt 2 chạy ngược thứ tự ảnh. ms/ảnh, mỗi ô là lượt 1 / lượt 2:

| config | bước | trung bình | trung vị | p95 |
|---|---|---|---|---|
| giua_ky | tổng (không có OCR) | 39.3 / 33.8 | 39.4 / 32.5 | 51.0 / 49.9 |
| cuoi_ky_1gt | tổng không OCR | 85.7 / 80.4 | 81.6 / 78.2 | 122.1 / 114.8 |
| cuoi_ky_1gt | tổng có OCR | 100.9 / 93.9 | 98.2 / 91.6 | 138.7 / 131.9 |
| cuoi_ky | tổng không OCR | 92.3 / 87.4 | 88.1 / 85.7 | 131.3 / 128.4 |
| cuoi_ky | tổng có OCR | 141.6 / 133.3 | 132.3 / 122.7 | 218.2 / 223.8 |

- **Cuối kỳ chậm hơn giữa kỳ 2.2–2.4 lần (một giả thuyết) và 2.4–2.6 lần (đầy đủ)**, tính theo trung bình không OCR. Phần tăng chủ yếu ở định vị: `localize` 74–79 ms, so với khoảng 33–38 ms của giữa kỳ (preprocess + localize_other + hog_svm).
- Thử nhiều giả thuyết làm OCR tăng từ 14–15 lên 46–49 ms, vì đọc lại từng giả thuyết.
- **Độ lặp lại:** so với lượt 1, trung bình lượt 2 thấp hơn 5–7% ở cuối kỳ, 14% ở giữa kỳ; từng ảnh có thể lệch hơn nhiều. Báo tỉ lệ và số làm tròn, không so chênh lệch vài ms.
- Tổng các bước khớp tổng đo trực tiếp: `unaccounted` trung bình (dòng ALL) không quá 0.25 ms.
- **Chế độ nguồn quan trọng:** một lượt trước đó ở Best power efficiency bị trôi, giữa kỳ từ 29 ms (33 ảnh đầu) lên 81 ms (33 ảnh cuối), nên đã bỏ. Ở Best performance không còn trôi như vậy. Trước khi đo ở Mốc 3 phải kiểm lại chế độ này.
- Không so các số này với 139.8 ms đã báo cáo ở giữa kỳ: khác tập ảnh (test), khác code (trước đợt tối ưu tốc độ) và khác cách đo.
- E8 nếu phải chạy lại E2/E3 để biết phương pháp đã chọn thì giờ chỉ chạy trên tune (trước đây có thể chạy cả test). Khi đó `e2_filters.csv`, `e3_localization.csv` bị ghi lại chỉ còn dòng tune, mà bảng báo cáo cần dòng test: ở Mốc 3 chạy E2, E3 đủ ảnh trước E8, và sao lưu hai bảng này.

### SVM giữa kỳ: kiểm chứng chéo theo ảnh (#67), 2026-12-24, Châu Anh

`PYTHONPATH=src python experiments/train_hog_svm.py --cv-only` (chỉ tune, 198 ảnh, 792 patch, không ghi đè model). Số là F1 phân loại **patch**, không phải F1 định vị.

| cách chia 5 fold | accuracy | precision | recall | F1 | F1 trung bình qua 20 lần chia (min–max) |
|---|---|---|---|---|---|
| theo patch (cũ) | 0.960 ± 0.006 | 0.922 ± 0.035 | 0.919 ± 0.041 | 0.919 ± 0.013 | 0.926 (0.911–0.935) |
| **theo ảnh** | 0.963 ± 0.020 | 0.912 ± 0.035 | 0.944 ± 0.050 | **0.927 ± 0.041** | 0.925 (0.910–0.936) |

- Cách cũ có rò rỉ về cấu trúc: ở cả 5 fold, 100% ảnh validation có patch khác nằm trong train. Cách mới: 0 ảnh.
- **Nhưng rò rỉ không làm F1 tăng thấy được:** qua 20 lần chia, hai cách chỉ lệch 0.001. F1 0.927 cao hơn 0.919 là do may rủi khi chia, không phải mô hình tốt hơn. Đoán là vì các patch cùng ảnh (biển và nền) trông khác nhau, nên học patch này không giúp đoán patch kia.
- F1 patch cao hơn F1 định vị trên test (0.776) vì hai số đo hai việc khác nhau: mẫu âm ngẫu nhiên dễ, và F1 định vị còn tính cả ảnh không có ứng viên đúng.
- Tập mẫu và model không đổi: X, y, hệ số SVM trùng hẳn bản trước, nên các số E3/E4/E6 không bị ảnh hưởng.

### Triage trước và sau cuối kỳ (#66), 2026-12-24, Châu Anh

Chạy trên tune (198 ảnh): `run_all.py --exp predict`, `--exp end_to_end`, rồi `triage_failures.py`, đều `--split tune`. Quy tắc phân loại không đổi. Một ngưỡng sai số góc 22.30 px cho mọi cấu hình. Số ảnh:

| bước lỗi | CCA (gk) | projection (gk) | cuối kỳ (gk) | CCA (ck) | projection (ck) | cuối kỳ (ck) | cuối kỳ (ck): vẫn đọc đúng biển |
|---|---|---|---|---|---|---|---|
| `loc_no_candidate` | 34 | 34 | 9 | 34 | 34 | 9 | 2 |
| `loc_rank` | 5 | 5 | 12 | 5 | 5 | 12 | 2 |
| `rectify` | 43 | 43 | 11 | 43 | 44 | 13 | 1 |
| `segment_count` | 46 | 41 | 0 | 46 | 41 | 0 | 0 |
| `segment_position` | 20 | 23 | 50 | 50 | 53 | 50 | 26 |
| `ok` | 50 | 52 | 116 | 20 | 21 | 114 | 102 |

(gk), (ck) là khuôn chấm. Chỉ so các cột cùng khuôn.

- Kiểm tra: năm bảng giữa kỳ (CCA, khuôn gk) trùng hẳn code triage cũ; `ok` của cuối kỳ (khuôn ck) khớp cột `seg_ok` của bảng E10, tức định vị đúng và khớp khuôn (114/198 = 0.576).
- `segment_count` = 0 ở cuối kỳ là do `template` luôn ra 7 hộp, không phải vì tách luôn đúng: lỗi chuyển sang `segment_position`.
- `segment_position` không đồng nghĩa với hỏng: 26/50 ảnh vẫn đọc đúng cả biển.
- 65 ảnh đọc sai của cuối kỳ (khuôn ck): 17 sai định vị, 12 `rectify`, 24 `segment_position`, 12 `ok` nhưng OCR sai. Chữ Hán sai ở 16/65 ảnh, và 5 ảnh chỉ sai mỗi chữ này.
- **`loc_rank` tăng 5 → 12:** 10/12 ảnh có biển đúng ở hạng 1, nhưng bước chọn giả thuyết lấy hạng 2 (`loc_rank` của cuối kỳ xét ứng viên của giả thuyết được chọn). Tính chung thì chọn giả thuyết vẫn có lợi (đọc đúng 0.586 → 0.672), nhưng đây là chỗ còn sửa được.
- `ok` → không `ok` (CCA → cuối kỳ): 10 ảnh theo khuôn gk, 2 ảnh theo khuôn ck, đều thành `segment_position`.
- **Ngưỡng chỉ là quy ước:** đổi 22.30 thành 15 / 30 px thì `rectify` (khuôn gk) là 66 / 25 ở CCA và 22 / 8 ở cuối kỳ. Chiều so sánh giữ nguyên, số tuyệt đối thì không.
- Trong 63 ảnh cuối kỳ định vị đúng nhưng chưa `ok` (khuôn ck), 49 ảnh `ok` trên crop gt: 8 `rectify`, 41 `segment_position`. Không quy cho sai số góc: đổi crop còn đổi ảnh nhị phân và nét chạm biên.
- Xem lưới (tối đa 12 ảnh mỗi bước): `rectify` có quad cắt mất ký tự hoặc ôm thêm nền, hay gặp ở biển nghiêng và ảnh tối; `loc_no_candidate` gồm cả ảnh thấy biển nhưng hộp ôm rộng hơn nhãn (IoU < 0.5 dù đọc đúng, `base_0317`, `base_0381`); trong 12 ảnh `ok` nhưng đọc sai có 4 ảnh sai chữ Hán đầu biển (2 ảnh chỉ sai mỗi chữ này: `base_0465`, `challenge_0039`), còn lại là ký tự dễ lẫn (Q/0, B/R) và biển mờ, tối hoặc cháy sáng. `tilt_0006` là `ok` dù sai số góc 57 px, tức khớp khuôn tình cờ.

### E8 ảnh Việt Nam: phần giao, tần suất lùi `minAreaRect` (#68), 2026-12-24, Châu Anh

`run_all.py --exp vn_qualitative` (ảnh VN và CCPD tune, không đụng test). E8 ghim lại nắn `approxpoly` như bản giữa kỳ: chạy lại ra `e8_vn.csv` trùng hẳn bảng cũ ở mọi cột cũ. Số ảnh, từ `e8_vn_groups.csv`:

| nhóm | n | có ứng viên | định vị đúng | đạt sơ bộ, crop gt | đạt sơ bộ, crop pred | giao (định vị đúng và đạt sơ bộ pred) | hộp gt rộng/cao < 1.5 | lùi `minAreaRect` / có ứng viên | lùi / định vị đúng |
|---|---|---|---|---|---|---|---|---|---|
| tất cả | 139 | 109 | 40 | 33 | 22 | **21** | 72 | 102/109 | **37/40** |
| một dòng | 44 | 36 | 28 | 30 | 22 | 21 | 2 | 35/36 | 27/28 |
| hai dòng | 95 | 73 | 12 | 3 | 0 | 0 | 70 | 67/73 | 10/12 |
| ô tô một dòng | 38 | 32 | 25 | 27 | 21 | 20 | 2 | 31/32 | 24/25 |
| ô tô hai dòng | 28 | 24 | 9 | 1 | 0 | 0 | 15 | 23/24 | 8/9 |
| xe máy (đều hai dòng) | 61 | 45 | 2 | 2 | 0 | 0 | 53 | 40/45 | 1/2 |
| biển trắng | 131 | 104 | 40 | 30 | 22 | 21 | 67 | 97/104 | 37/40 |
| *CCPD tune, cùng cấu hình* | 198 | 191 | 159 | | | | | 35/191 | 17/159 |

"Đạt sơ bộ" = 7–10 hộp và số dòng khớp nhãn, tách bằng `projection`; không có nhãn ký tự nên không nói hộp ôm đúng chữ.

- 22 ảnh đạt sơ bộ không nằm hết trong 40 ảnh định vị đúng: `vn_0049` đạt dù IoU = 0 (đếm đủ hộp trên nền). Số nên báo là 21/139.
- Nắn 4 góc bằng màu xanh gần như không hoạt động trên biển trắng: 37/40 ảnh định vị đúng phải lùi, so với 17/159 trên biển xanh CCPD tune. Cả 21 ảnh ở phần giao đều dùng `minAreaRect`.
- Chỉ xét ô tô, biển hai dòng vẫn kém hơn hẳn (định vị đúng 9/28 so với 25/38; đạt sơ bộ trên crop gt 1/28 so với 27/38), nên khác biệt không chỉ do loại xe. Cùng là biển hai dòng, xe máy còn kém ô tô (2/61 so với 9/28).
- 70/95 hộp gt hai dòng có rộng/cao < 1.5 (một dòng 2/44): gợi ý cần nhánh tìm biển gần vuông, chưa chứng minh bộ lọc hình dạng loại các biển này, vì bộ lọc xét hình chữ nhật xoay của ứng viên.
- Crop gt cắt theo hộp chữ nhật, crop pred nắn theo tứ giác, nên hai cột "đạt sơ bộ" không so trực tiếp được.
- Chưa làm (không bắt buộc): chia dòng khi còn giữ tỉ lệ biển rồi mới chuẩn hóa từng dòng.

### Hai phép mở hình thái học (#69), 2026-12-25, Châu Anh

`python report/make_step_figures.py --stats` (tune, n = 198). 2×2: crop gt, Otsu, khuôn giữa kỳ, đủ hộp và khớp khuôn. 3×3: `localize_edge`, có ứng viên IoU ≥ 0.5 trong top-5.

| phép mở | không mở | có mở | cứu / mất | có mở, bù lệch 1 px |
|---|---|---|---|---|
| 2×2, CCA | 94 | 107 | 21 / 8 | 102 |
| 2×2, projection | 103 | 118 | 20 / 5 | 107 |
| 3×3, định vị | 150 | 164 | 17 / 3 | không lệch |

- `clean_binary` làm ảnh lệch 1 px sang phải và xuống dưới (kernel chẵn, OpenCV không lật kernel khi giãn). Cùng chiều với độ lệch của khuôn giữa kỳ nên một phần mức tăng của 2×2 là do lệch, không phải do xóa nhiễu. Không sửa code, để số giữa kỳ vẫn chạy lại được; bộ tách `template` của cuối kỳ không dùng `clean_binary`.

### File rác trong nhóm không biển của test-ck (#71), 2026-12-25, Châu Anh

- `ccpd_np/5830.jpg` của CCPD2019 không phải ảnh mà là metadata macOS (AppleDouble, 4096 byte), nằm trong test-ck với mã `ckte_np_0043`. `read_image` báo lỗi ở file này, nên E10 trên test-ck sẽ dừng giữa chừng. Phát hiện trước Mốc 3, khi chưa chạy gì trên test-ck.
- Thay bằng `5235.jpg`, đúng ảnh mà quy tắc chọn theo băm sẽ lấy nếu pool không có file hỏng. Giữ mã `ckte_np_0043`; 5011 ảnh còn lại không đổi (dựng lại từ pool và so từng byte). `build_extra.py` tự làm bước này.
- Trong 7193 file của pool chỉ còn `ccpd_np/5125.jpg` cùng loại, không được chọn. 462 ảnh test giữa kỳ đều đọc được.
