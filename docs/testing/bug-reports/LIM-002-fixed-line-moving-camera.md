# LIM-002: Vạch đếm cố định theo tọa độ ảnh sai ý nghĩa với camera di chuyển / video cắt cảnh

- **ID:** LIM-002 *(trước đây mã tạm là BUG-001; phân loại lại thành Design Limitation)*
- **Phân loại:** Design / Scope Limitation *(giả định thiết kế camera cố định được ghi nhận rõ trong `README.md` và `phase7b_linecrosser_review.md`)*
- **Tiêu đề:** Vạch đếm trong `LineCounter` / `process_flow_video` neo cố định theo tọa độ pixel ảnh nên kết quả IN/OUT sai ý nghĩa thực tế khi camera di chuyển hoặc có cắt cảnh.
- **Môi trường:**
  - Module liên quan: `src/counting/line_counter.py`, `src/counting/flow_video.py`, `scripts/count_line_crossing.py`
  - Dữ liệu mẫu: `datasets/videos/linecrosser.mp4` (39.6 giây, 990 frames, 25 FPS)
  - Cấu hình đã chạy: YOLO11s + ByteTrack, `--line-x 480`
- **Bước tái hiện:**
  1. Chạy lệnh:
     ```powershell
     python scripts/count_line_crossing.py --input datasets/videos/linecrosser.mp4 --line-x 480 --output outputs/videos/linecrosser_flow_full.mp4 --device cpu
     ```
  2. Quan sát video kết quả `outputs/videos/linecrosser_flow_full.mp4` và báo cáo rà soát thủ công `outputs/reports/phase7b_linecrosser_review.md`.
- **Kết quả mong đợi (Expected):**
  - Bộ đếm IN/OUT phản ánh số lượt người thực sự bước qua một ranh giới vật lý cố định (cửa ra vào, cổng, vạch kẻ sàn) trong không gian thực.
- **Kết quả thực tế (Actual):**
  - Tổng hợp hiển thị `IN=7, OUT=2, TOTAL=9`. Do `linecrosser.mp4` quay từ camera di chuyển (dashcam) và có nhiều lần cắt cảnh đột ngột:
    - Người đứng yên trên vỉa hè vẫn "trượt" ngang qua tọa độ `x=480` trên khung hình khi xe/camera rẽ hoặc chuyển động, dẫn đến bị đếm IN/OUT giả.
    - Các lần cắt cảnh làm Track ID đứt gãy liên tục, không thể phân biệt ID switch với người mới xuất hiện ở cảnh mới.
- **Severity:** High *(nếu áp dụng sai ngữ cảnh cho camera không cố định)*
- **Priority:** Medium *(đã có workaround qua `--start-second` / `--end-second` và cảnh báo rõ trong README)*
- **Bằng chứng:**
  - `outputs/reports/phase7b_linecrosser_review.md` (mục *Observations* và *Important interpretation*).
  - `outputs/videos/linecrosser_flow_full.mp4`.
- **Trạng thái:** Open — Accepted Design Limitation.

