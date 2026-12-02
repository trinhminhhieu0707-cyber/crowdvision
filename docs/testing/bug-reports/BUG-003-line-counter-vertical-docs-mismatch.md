# BUG-003: Docstring `LineCounter.update()` và help text CLI thiếu mô tả đường đếm dọc (`line_x`)

- **ID:** BUG-003
- **Phân loại:** Documentation Bug
- **Tiêu đề:** Docstring của `LineCounter.update()` và mô tả `ArgumentParser` trong `scripts/count_line_crossing.py` chỉ mô tả đường ngang (`horizontal` / `downward is IN and upward is OUT`), bỏ sót chế độ đường dọc `line_x` (`rightward is IN and leftward is OUT`).
- **Môi trường:**
  - Module liên quan: `src/counting/line_counter.py` (dòng 60–61), `scripts/count_line_crossing.py` (dòng 16)
  - Test tái hiện tự động: `tests/test_bug_repros.py::test_bug_003_line_counter_and_cli_docs_describe_vertical_line` (`@pytest.mark.xfail(strict=True)`)
- **Bước tái hiện:**
  1. Kiểm tra `LineCounter.update.__doc__`.
  2. Chạy `python scripts/count_line_crossing.py --help` hoặc kiểm tra `description` của `ArgumentParser`.
- **Kết quả mong đợi (Expected):**
  - Docstring và help text CLI mô tả đầy đủ cả đường ngang (`line_y`: downward=IN, upward=OUT) và đường dọc (`line_x`: rightward=IN, leftward=OUT), khớp với `README.md` Phase 4.
- **Kết quả thực tế (Actual):**
  - `LineCounter.update.__doc__`: `"Updates counts from active tracks; downward is IN and upward is OUT."`
  - `scripts/count_line_crossing.py`: `description="Count people crossing a horizontal line in one video."`
- **Severity:** Low
- **Priority:** Low
- **Bằng chứng:**
  - `src/counting/line_counter.py` (dòng 60–61) và `scripts/count_line_crossing.py` (dòng 16).
  - Test `test_bug_003_line_counter_and_cli_docs_describe_vertical_line` trạng thái `XFAIL`.
- **Trạng thái:** Fixed (commit `07406d2`, đã bỏ `xfail`, test `test_bug_003_line_counter_and_cli_docs_describe_vertical_line` pass).

