# Test Plan — CrowdVision

## 1. Mục tiêu (Objectives)
Đảm bảo hệ thống CrowdVision hoạt động đúng đắn, ổn định và có thể kiểm chứng định lượng trên các nhánh xử lý cốt lõi:
- Xác minh logic phát hiện người (YOLO11s + tiled inference), theo vết đối tượng (ByteTrack), đếm vượt vạch (`LineCounter`), giám sát vùng sức chứa (`zone_monitor`) và ước lượng mật độ đám đông (`CSRNet`).
- Đảm bảo hệ thống xử lý đầu vào lỗi (file thiếu, ảnh/video hỏng, cấu hình JSON sai, tham số CLI ngoài biên) với thông báo lỗi rõ ràng, không crash âm thầm.
- Thiết lập cơ chế regression guard cho các chỉ số đánh giá mô hình trên tập ShanghaiTech Part A test (182 ảnh) và kiểm thử khói (smoke test) giao diện Streamlit.

## 2. Phạm vi kiểm thử (Scope)

### Trong phạm vi (In Scope)
- **Core modules (`src/`):**
  - `src/video_io.py` (`open_video`, `open_writer`, `VideoInfo`)
  - `src/detection/` (`PersonDetector`, `detect_tiled`, `_merge_detections`, `draw_detections`, `process_video`)
  - `src/tracking/` (`PersonTracker`, `reset`, `draw_tracks`, `process_tracking_video`)
  - `src/counting/` (`LineCounter`, `CrossingCounts`, `process_flow_video`, `load_zones`, `assign_tracks`, `process_zone_video`)
  - `src/crowd_counting/` (`CSRNet`, `CSRNetCounter`, `density_heatmap`, `overlay_density`, `find_dense_regions`, `analyze_video_density`)
- **CLI scripts (`scripts/`):** `detect_image.py`, `detect_video.py`, `track_video.py`, `count_line_crossing.py`, `monitor_zones.py`, `analyze_crowd_density.py`, `evaluate_frame_models.py`.
- **Single-pass Pipeline (`src/pipeline/monitor.py`):** `process_monitoring_video`, `MonitorVideoSummary` (ghép `PersonTracker`, `LineCounter`, `ZoneOccupancyTracker`, `progress_callback`, `<stem>_zones.csv` & `<stem>_alerts.csv`).
- **Streamlit UI (`app.py`, `src/ui/`):** Khởi động ứng dụng ở mục `Giám sát` (mặc định) và chuyển sang `Báo cáo`, expander `Nâng cao` ở sidebar (IoU tối đa `0.70`), stepper 4 bước (`① Video ② Khu vực ③ Chạy ④ Kết quả`), bố cục 2 cột bước ② (điều khiển trái + xem trước phải sticky), vùng khởi tạo rỗng theo phiên/video và nút `Xóa tất cả vùng`, hàm thuần `src/ui/zone_helpers.py` (vẽ hình chữ nhật 2 điểm, chuẩn hóa `0..1`, CRUD vùng `casefold()`), fallback nhập tay tọa độ chuẩn hóa, chuyển mã H.264 (`BUG-006`) + tải video gốc + đối chiếu số thật VÀO/RA (`module="Video Monitoring"`).
- **Model Evaluation & Regression:** Kiểm tra tính toán MAE/RMSE/bias và ngưỡng regression trên `outputs/csrnet/metrics.json` và `outputs/frame_evaluation_tiled/frame_metrics.json`.

### Ngoài phạm vi (Out of Scope)
- Huấn luyện lại hoặc tinh chỉnh trọng số mô hình (YOLO11s, CSRNet) trên tập dữ liệu mới.
- Kiểm thử tương tác click tọa độ chuột trên component bên thứ ba `streamlit-image-coordinates` (nằm ngoài phạm vi tự động hóa trong repo; `AppTest` không giả lập được sự kiện JS trên custom component nên chỉ kiểm thử logic `draw_roi_preview`, `load_zones_from_dict` và luồng fallback JSON; không cài Playwright trong repo mà đề xuất như hướng mở rộng E2E nếu cần sau này).
- Kiểm thử hiệu năng tải lớn (load/stress testing) với luồng RTSP nhiều camera đồng thời.
- `scripts/configure_zones.py` phần cửa sổ OpenCV GUI (`cv2.imshow` / `cv2.setMouseCallback`) cần thao tác tương tác màn hình thủ công.

## 3. Chiến lược kiểm thử (Test Strategy)

| Cấp độ / Loại kiểm thử | Mục tiêu & Cách tiếp cận | Công cụ / Kỹ thuật |
|---|---|---|
| **Unit Testing** | Kiểm tra từng hàm/lớp độc lập (`LineCounter`, `assign_tracks`, `load_zones`, `_merge_detections`, `CSRNet`, `metric_summary`). Dùng fake/stub cho YOLO và CSRNet để chạy nhanh, không cần GPU hay tải weights. | `pytest`, `monkeypatch` (fake/stub classes), Boundary Value, Equivalence Partitioning, State Transition, Error Guessing |
| **Property-Based Testing** | Kiểm chứng bất biến toán học trên dữ liệu ngẫu nhiên (số đếm không âm, `total = IN + OUT`, mỗi `Track ID` thuộc tối đa 1 zone/frame). | `hypothesis` |
| **Integration Testing** | Kiểm tra luồng đọc video -> tracking/detection -> ghi video/CSV/alert bằng video MP4 tổng hợp ngắn (`cv2.VideoWriter` trong `tmp_path`) và CLI subprocess/main với stub model. | `pytest` (`@pytest.mark.integration`), `tmp_path` |
| **UI Testing** | Khởi chạy Streamlit bằng headless test harness (`AppTest`), điều hướng 2 mục (`Giám sát`, `Báo cáo`), kiểm tra expander `Nâng cao` (`IoU <= 0.70`), stepper 4 bước, bố cục 2 cột, vùng rỗng theo phiên/video + `Xóa tất cả vùng`, hàm thuần `zone_helpers.py`, fallback nhập tọa độ, chuyển mã H.264 + tải video gốc, và đối chiếu số thật VÀO/RA trên `Báo cáo`. | `streamlit.testing.v1.AppTest` |
| **Model Evaluation & Regression** | Xác minh công thức MAE/RMSE/bias bằng đáp án tính tay và đặt ngưỡng kiểm soát suy giảm chất lượng trên báo cáo ShanghaiTech Part A test đã lưu. | `pytest`, `outputs/csrnet/metrics.json`, `outputs/frame_evaluation_tiled/frame_metrics.json` |
| **Slow / Real-Model Tests** | Các test cần tải trọng số YOLO/CSRNet thật hoặc dữ liệu lớn (nếu có) phải gắn `@pytest.mark.slow` và mặc định bỏ qua trong CI (`-m "not slow"`). | `pytest` marker `slow` |

## 4. Môi trường kiểm thử (Test Environment)
- **Hệ điều hành:** Windows 11 (môi trường phát triển cục bộ) và Ubuntu Linux (GitHub Actions CI).
- **Python:** 3.11 và 3.12 (hiện tại cục bộ dùng Python 3.12.9 trong `.venv`).
- **Thư viện chính:** `requirements.txt` (`ultralytics`, `opencv-python`, `numpy`, `torch`, `scipy`, `streamlit`, `streamlit-image-coordinates`).
- **Thư viện kiểm thử:** `requirements-dev.txt` (`pytest`, `pytest-cov`, `hypothesis`, `ruff`).
- **Phần cứng:** CPU-only cho toàn bộ unit/integration/UI test nhanh; không yêu cầu GPU trong CI.

## 5. Tiêu chí vào / ra (Entry & Exit Criteria)

### Entry Criteria
- Mã nguồn cài đặt đầy đủ phụ thuộc từ `requirements.txt` và `requirements-dev.txt`.
- Cấu hình `pytest.ini` hợp lệ (`pythonpath = .`, `--strict-markers`, khai báo `slow`, `integration`).
- Có fixture dùng chung trong `tests/conftest.py` để không phụ thuộc trọng số mạng ngoài trong test nhanh.

### Exit Criteria
- 100% test nhanh (`pytest -m "not slow"`) pass trên local và CI (0 failed).
- Toàn bộ lỗi nghiêm trọng mới phát hiện đều có Bug Report và trạng thái xử lý rõ ràng; các giới hạn đã biết của mô hình/camera được ghi nhận minh bạch.
- Có báo cáo kết quả chạy thật (`test-report.md`) kèm số liệu coverage thật từ `pytest-cov`.
- Tài liệu `test-cases.md`, `test-cases.csv`, `traceability-matrix.md` đồng bộ với code test thực tế.

## 6. Rủi ro & Biện pháp giảm thiểu (Risks & Mitigations)

| Rủi ro | Ảnh hưởng | Biện pháp giảm thiểu |
|---|---|---|
| **Mô hình AI không xác định / nặng trên CPU** | Test chạy chậm, dễ flaky hoặc phụ thuộc tải weights qua mạng. | Dùng `FakeDetector`, `FakeTracker`, fake/stub `YOLO`/`CSRNetCounter` cho unit & integration test; đánh dấu `@pytest.mark.slow` nếu chạy model thật. |
| **Camera di chuyển hoặc cắt cảnh đột ngột** | Đường đếm cố định theo tọa độ pixel cho kết quả IN/OUT sai ý nghĩa vật lý. | Ghi nhận thành `LIM-002` (Design Limitation), khuyến cáo sử dụng camera cố định hoặc cắt đoạn clip liên tục (`--start-second`, `--end-second`). |
| **Đám đông mật độ dày / che khuất nặng** | YOLO11s đếm thiếu nghiêm trọng (bias âm lớn). | Ghi nhận `LIM-001` (Known Model Limitation) kèm bằng chứng định lượng trên ShanghaiTech Part A; sử dụng nhánh CSRNet độc lập cho đám đông dày. |
| **Khác biệt OpenCV/FFmpeg giữa Windows và Linux** | Cảnh báo stderr (`moov atom not found`) khi đọc file hỏng; codec MP4. | Dùng `capfd` + docstring ghi chú rõ hành vi OpenCV; kiểm tra trên cả Windows local và Ubuntu CI. |
| **Widget bên thứ ba (`streamlit-image-coordinates`)** | `AppTest` không mô phỏng được sự kiện click tọa độ trực tiếp lên canvas JS. | Kiểm thử logic `draw_roi_preview`, `load_zones_from_dict` và fallback JSON; ghi rõ giới hạn và đề xuất Playwright cho E2E tương tác chuột. |

## 7. Nguồn của kết quả mong đợi (Test Oracle)
- Kết quả mong đợi trong các test case và bài test tự động được đối chiếu từ ba nguồn theo thứ tự ưu tiên:
  1. Đặc tả hành vi theo từng Phase trong `README.md` (ví dụ: chiều IN/OUT của `line_y`/`line_x`, quy tắc footpoint, zone đầu tiên thắng khi chồng lấn, ngưỡng `near_full` mặc định 80%).
  2. Docstring và mô tả tham số trong mã nguồn (`src/`, `scripts/`).
  3. Logic kiểm tra hợp lệ (validation) hiện có trong code.
- **Lưu ý trung thực (Characterization Testing):** Với những chi tiết chưa được đặc tả riêng trong `README.md` mà chỉ tồn tại dưới dạng cài đặt trong code (ví dụ: thứ tự chạy `_forget_idle_tracks()` ở cuối `LineCounter.update()` hay thông báo lỗi cụ thể của từng hàm), bài test đóng vai trò mô tả hành vi hiện tại (*characterization test*) để chống hồi quy ngoài ý muốn và có thể cần cập nhật lại nếu đặc tả nghiệp vụ chính thức thay đổi.

## 8. Chưa phủ (Uncovered Scope)
- **Kiểm tra giao diện trực quan (Visual / Contrast / Dark-Light Mode):** Không tự động hóa được bằng `streamlit.testing.v1.AppTest` (ví dụ phát hiện lỗi `BUG-005` chữ trắng trên nền sáng ở chế độ tối đòi hỏi kiểm tra bằng mắt hoặc công cụ trình duyệt thật).
- **Kiểm thử thủ công / exploratory trên giao diện:** Chưa thực hiện phiên kiểm thử khám phá (exploratory testing) có ghi nhận kết quả cho các luồng tương tác trình duyệt thực tế (ngoài bộ chụp demo `docs/media/make_demo.py`).
- **Phạm vi sản phẩm & đám đông dày (`LIM-001`, `LIM-002`):** Ứng dụng Streamlit nhắm đến **camera cố định, đám đông mật độ thưa đến vừa** (cổng trường, lối vào); **đám đông dày không được hỗ trợ trong giao diện chính (`LIM-001`)**. Module CSRNet (`src/crowd_counting/`) vẫn được giữ nguyên làm công cụ nghiên cứu/đánh giá và kiểm thử lõi.
- **Kiểm thử tự động với model thật ngoài `@pytest.mark.slow`:** Toàn bộ 143 test chạy nhanh đều dùng `FakeDetector`, `FakeTracker` hoặc checkpoint `CSRNet` tổng hợp; độ chính xác của mô hình thật trên dữ liệu thực tế chỉ được kiểm chứng qua đánh giá ShanghaiTech Part A (`outputs/`) và 1 test `@pytest.mark.slow` mặc định skip khi thiếu dataset.
- **Phát lại video trong trình duyệt thật (`BUG-006`):** `AppTest` kiểm tra được việc UI gọi chuyển mã/fallback không crash và giữ nút tải, nhưng không tự động hóa được việc giải mã/phát lại luồng H.264 bên trong thẻ `<video>` của trình duyệt thật.
- **Hiệu chuẩn ngưỡng Confidence / IoU trên nhiều ảnh (`ENH-002`):** Số liệu độ nhạy hiện mới ghi nhận trên 1 ảnh (`CrossWalk_(5465840138).jpg`); việc hiệu chuẩn bộ ngưỡng mặc định trên nhiều ảnh đa dạng chưa được tự động hóa.
- **Bố cục sticky và responsive trên trình duyệt thật:** CSS `position: sticky`, `max-height: 75vh` và xếp chồng trên màn hình hẹp (`@media (max-width: 900px)`) không thể kiểm chứng trực quan qua `AppTest`; chỉ kiểm tra được bằng mắt trên trình duyệt thật (Chrome/Edge).
- **Thao tác click chuột vẽ polygon/hình chữ nhật ROI trên ảnh:** Chưa kiểm tra được thao tác bấm chuột thật trên ảnh (widget JS `streamlit-image-coordinates`, gồm 2 lần bấm tạo hình chữ nhật hay bấm nhiều đỉnh đa giác) bằng `AppTest`; phần logic chuyển 2 điểm thành hình chữ nhật và kiểm tra hợp lệ được phủ bằng unit test hàm thuần (`tests/test_ui_zone_helpers.py`), còn luồng UI được kiểm tra qua phương án dự phòng nhập tay tọa độ chuẩn hóa. Tương tự với cửa sổ OpenCV GUI của `scripts/configure_zones.py`.

