# BUG-006: Video kết quả không phát được trực tiếp trong trình duyệt (`st.video` hiện khung đen `0:00`)

- **ID:** BUG-006
- **Phân loại:** Functional / Browser Compatibility Bug
- **Mức độ (Severity):** **High**
- **Trạng thái:** **Fixed** (`c573244`, test xác nhận `6d84f8b`)
- **Môi trường:** Windows 10/11, Python 3.12.9, Streamlit (`st.video`), Chrome / Edge, OpenCV `VideoWriter` (`mp4v`)

## Các bước tái hiện
1. Chạy `process_monitoring_video` (hoặc `open_writer`) tạo tệp MP4 trên clip tổng hợp.
2. Kiểm tra codec thực của tệp đầu ra bằng `ffmpeg -i`:
   `Stream #0:0[0x1](und): Video: mpeg4 (Simple Profile) (mp4v / 0x7634706D), yuv420p, 128x96 ...`
3. Đưa tệp MP4 này vào `st.video(...)` trên giao diện Streamlit và mở bằng Chrome/Edge.

## Kết quả mong đợi (Expected) vs. Thực tế (Actual)
- **Expected:** Trình duyệt phát được video kết quả kèm thanh tua/thời lượng, đồng thời cho phép tải video gốc.
- **Actual:** `st.video` hiển thị khung đen `0:00` trên Chrome/Edge do codec `mp4v` (`MPEG-4 Part 2`) không được trình phát HTML5 của trình duyệt hỗ trợ rộng rãi.

## Nguyên nhân gốc (Root Cause)
- `src/video_io.py` (`open_writer`) ghi MP4 bằng FourCC `mp4v`. Để giữ nguyên hành vi CLI/core không đổi, cần bước chuyển mã riêng ở tầng hiển thị UI.

## Bằng chứng
- Ảnh chụp trước khi sửa: [docs/testing/bug-reports/evidence/bug-006-before.png](./evidence/bug-006-before.png) *(ảnh sẽ được bổ sung)*.

## Giải pháp đã áp dụng (`c573244`)
- Thêm `imageio-ffmpeg>=0.5,<1` vào `requirements.txt`.
- Tạo [src/video_transcode.py](../../../src/video_transcode.py) với hàm `ensure_browser_playable(path)` chuyển mã sang H.264 (`libx264`, `-pix_fmt yuv420p`, `-movflags +faststart`) và fallback an toàn về đường dẫn gốc nếu thiếu `ffmpeg` hoặc chuyển mã lỗi.
- Tích hợp vào [src/ui/video_analysis.py](../../../src/ui/video_analysis.py): hiển thị bản H.264 qua `st.video(...)`, hiển thị cảnh báo thân thiện nếu fallback, và luôn giữ nút tải file gốc (`Tải video gốc`).
- Xác nhận bằng unit test & `AppTest` trong [tests/test_video_transcode.py](../../../tests/test_video_transcode.py) và [tests/test_ui_app.py](../../../tests/test_ui_app.py) (`6d84f8b`).
