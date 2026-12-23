# Mỗi tập test một thư mục kết quả (#71)

impact: chạy test_ck không ghi đè kết quả test giữa kỳ ở Mốc 3 · conf 9/10

Nhánh `final/a-results-per-split`, từ `main`. Góp ý 4 của Bích ở #74.

- [x] `load_config` đọc khóa `base`; `config/test_gk.yaml`, `config/test_ck.yaml` kế thừa `default.yaml`, chỉ đổi `paths.results`
- [x] `run_all.py`, `triage_failures.py`: dừng trước khi chạy nếu config không khớp `--split`
- [x] Test, README, SPEC, plan
- [x] Chạy thử E0–E11 + triage trên tune với thư mục riêng, `results/` không đổi
- [x] Gate, PR

## Dùng ở Mốc 3

- `--exp all` chạy cả E2 rồi E3 và ghi mới hai bảng này trong thư mục của từng tập, nên không cần chép bảng nào trước.
  Lựa chọn vẫn chỉ dựa trên dòng tune.
- Chỉ khi chạy lẻ từng thí nghiệm mà bỏ `filters` thì mới cần chép `e2_filters.csv` (dòng tune n = 198) vào `tables/` của tập đó;
  nếu thiếu, E3 tự chạy lại E2 trên cả tập test.
- `check_ruler.py --final` luôn dùng `default.yaml` và ghi vào `results/tables/`; nó chỉ chạy một lần nên không bị hai tập ghi đè.
- Triage nhận `--split test_ck` từ #66; cần E0 và E10 của cùng thư mục.
