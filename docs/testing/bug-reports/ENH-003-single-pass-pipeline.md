# ENH-003: Gộp pipeline xử lý video một lượt (single-pass)

- **ID:** ENH-003
- **Phân loại:** Enhancement (Architecture / Performance / UX)
- **Tiêu đề:** Pipeline xử lý video một lượt (`YOLO11s -> ByteTrack -> đếm vượt vạch IN/OUT -> giám sát vùng ROI & cảnh báo`) cho điểm giám sát cố định.
- **Phạm vi đã triển khai (theo điều chỉnh):**
  - Tách `ZoneOccupancyTracker` và công khai `draw_zones` / `draw_flow_overlay` (kèm alias tương thích ngược) trong `src/counting/zone_monitor.py` và `src/counting/flow_video.py` (commit `e1be39e`).
  - Tạo module mới `src/pipeline/monitor.py` (`process_monitoring_video`, `MonitorVideoSummary`) đảm bảo mỗi khung hình chỉ gọi `tracker.track(frame)` đúng 1 lần, hỗ trợ vạch ngang/dọc, vùng ROI (`<stem>_zones.csv`, `<stem>_alerts.csv`), `start_second`/`end_second`, và `progress_callback` (commit `ed92c12`).
  - Cập nhật giao diện Streamlit (`src/ui/video_analysis.py`, `src/ui/image_analysis.py`, `src/ui/reports.py`, `src/ui/dashboard.py`, `src/ui/common.py`) theo luồng 4 bước rõ ràng với một nút chạy + thanh tiến trình + đối chiếu ground truth IN/OUT (`module="Video Monitoring"`), đồng thời ẩn CSRNet khỏi UI (commit `0fb910f`).
- **Phần giữ nguyên / chưa gộp:**
  - Các hàm/CLI rời (`process_flow_video`, `process_zone_video`, `process_tracking_video`, `scripts/count_line_crossing.py`, `scripts/monitor_zones.py`) được giữ nguyên hành vi để tương thích ngược.
  - CSRNet không đưa vào pipeline một lượt và được giữ ở nhóm Research & Evaluation (`src/crowd_counting/`, `scripts/analyze_crowd_density.py`, `scripts/evaluate_frame_models.py`, `outputs/`).
- **Priority:** Medium
- **Trạng thái:** **Mitigated / Done** (`e1be39e`, `ed92c12`, `0fb910f`).
