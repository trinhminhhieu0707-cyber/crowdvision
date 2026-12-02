# BUG-002: `load_zones` kiểm tra trùng tên zone phân biệt hoa/thường, không nhất quán với UI và `configure_zones.py`

- **ID:** BUG-002
- **Phân loại:** Functional Bug (Validation Inconsistency)
- **Tiêu đề:** `load_zones()` kiểm tra trùng tên zone phân biệt hoa/thường (`name in names`), trong khi giao diện Streamlit (`src/ui/zone_monitoring.py`) và CLI `scripts/configure_zones.py` kiểm tra không phân biệt hoa/thường bằng `.casefold()`.
- **Môi trường:**
  - Module liên quan: `src/counting/zone_monitor.py` (dòng 44–50), `src/ui/zone_monitoring.py` (dòng 99), `scripts/configure_zones.py` (dòng 83)
  - Test tái hiện tự động: `tests/test_bug_repros.py::test_bug_002_load_zones_rejects_case_insensitive_duplicate_names` (`@pytest.mark.xfail(strict=True)`)
- **Bước tái hiện:**
  1. Tạo file `zones.json` chứa hai zone có tên `"Zone A"` và `"zone a"`.
  2. Gọi `load_zones(path)` (hoặc chạy `scripts/monitor_zones.py --zones zones.json`).
  3. Sau đó nạp file cấu hình này lên trang **Zone Monitoring** trong Streamlit và lưu lại một trong hai vùng.
- **Kết quả mong đợi (Expected):**
  - Chính sách kiểm tra trùng tên phải nhất quán giữa các lớp: `load_zones()` từ chối `"Zone A"` và `"zone a"` cùng tồn tại bằng `ValueError` (giống UI và `configure_zones.py`).
- **Kết quả thực tế (Actual):**
  - `load_zones()` chấp nhận cả `"Zone A"` và `"zone a"` như hai zone khác nhau (không raise `ValueError`). Trong khi đó, UI và `configure_zones.py` coi đây là tên trùng (`.casefold()`).
- **Severity:** Medium
- **Priority:** Medium
- **Bằng chứng:**
  - `src/counting/zone_monitor.py`: `names: set[str] = set()`, `if not name or name in names:`.
  - `src/ui/zone_monitoring.py`: `zone["name"].casefold() == name.casefold()`.
  - Test `test_bug_002_load_zones_rejects_case_insensitive_duplicate_names` trạng thái `XFAIL`.
- **Trạng thái:** Fixed (commit `2795d3f`, đã bỏ `xfail`, test `test_bug_002_load_zones_rejects_case_insensitive_duplicate_names` và `test_load_zones_allows_distinct_zone_names` pass).

