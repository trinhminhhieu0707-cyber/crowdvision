# ENH-001: Bổ sung cấu hình ngưỡng `near_full_ratio` và alert debounce trên giao diện Streamlit Zone Monitoring

- **ID:** ENH-001
- **Phân loại:** Enhancement (Feature Parity UI vs CLI)
- **Tiêu đề:** Trang **Zone Monitoring** trên Streamlit (`src/ui/zone_monitoring.py`) hiện chưa cho phép người dùng tùy chỉnh `near_full_ratio`, `alert_min_seconds` và `alert_clear_seconds` như CLI `scripts/monitor_zones.py`.
- **Ngữ cảnh:**
  - `scripts/monitor_zones.py` hỗ trợ đầy đủ `--near-full-ratio` (mặc định `0.8`), `--alert-min-seconds` (mặc định `1.0`), và `--alert-clear-seconds` (mặc định `1.0`).
  - `src/ui/zone_monitoring.py` (dòng 143) gọi `process_zone_video(tracker, source, destination, parsed)` với các giá trị mặc định cố định.
- **Đề xuất cải tiến:**
  - Thêm các widget cấu hình (`st.slider` / `st.number_input`) trên giao diện Zone Monitoring để đạt tính đồng nhất chức năng (feature parity) với CLI.
- **Priority:** Low
- **Trạng thái:** Open — Enhancement Backlog (Không phải bug).

