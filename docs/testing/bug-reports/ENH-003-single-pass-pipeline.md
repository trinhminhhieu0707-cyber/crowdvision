# ENH-003: Gộp pipeline xử lý video một lượt (single-pass) và hỗ trợ chạy nhiều chế độ cùng lúc

- **ID:** ENH-003
- **Phân loại:** Enhancement (Architecture / Performance / UX)
- **Tiêu đề:** Trang **Giám sát video** (`src/ui/video_analysis.py`) hiện cho chọn một chế độ mỗi lần (`video_mode`) và mỗi chế độ chạy tracker riêng; chưa gộp một lượt xử lý (single-pass) và chưa hỗ trợ chạy đồng thời nhiều chế độ.
- **Ngữ cảnh:**
  - Trong cấu trúc giao diện 4 mục (`Dashboard`, `Phân tích ảnh`, `Giám sát video`, `Báo cáo & đánh giá`), 5 tác vụ video (`Chỉ phát hiện`, `Theo dõi (ByteTrack)`, `Đếm vượt vạch`, `Giám sát vùng`, `Mật độ CSRNet (lấy mẫu)`) đã được gộp chung vào một trang với ô tải video dùng chung.
  - Tuy nhiên ở tầng xử lý (`src/detection/video_processor.py`, `src/tracking/tracker.py`, `src/counting/flow_video.py`, `src/counting/zone_monitor.py`), mỗi hàm vẫn mở video và chạy YOLO/ByteTrack độc lập từ đầu. Do đó UI chỉ cho chọn một chế độ mỗi lần để tránh chạy trùng lặp tốn thời gian.
- **Đề xuất cải tiến:**
  - Thiết kế pipeline single-pass dùng chung một lượt đọc frame + ByteTrack, sau đó rẽ nhánh cập nhật đồng thời `LineCounter` và `ZoneMonitor` (và tùy chọn lấy mẫu CSRNet) trên cùng lượt chạy.
  - Khi có pipeline single-pass, cho phép người dùng bật nhiều chế độ phân tích video cùng lúc trên trang **Giám sát video**.
- **Priority:** Medium
- **Trạng thái:** Open — Enhancement Backlog (Không phải bug).
