# Portfolio & CV Summary — CrowdVision QA / Test Automation

Tài liệu này tổng hợp các gạch đầu dòng (CV bullets) sử dụng **100% số liệu thật đã đo trong repo**, cùng bộ câu hỏi phỏng vấn thực tế cho vị trí **QA Engineer (AI/CV)** và **Python Test Automation Engineer**.

---

## 1. Các phiên bản CV Bullets

### Phiên bản 1 — Ngắn gọn (Fresher / Junior QA & Python Automation)

**Tiếng Việt:**
- Xây dựng hệ thống kiểm thử tự động cho ứng dụng AI/CV phân tích đám đông (**CrowdVision** — YOLO11s, ByteTrack, CSRNet, Streamlit) với **135 automated tests** trên **18 tệp test** (`pytest`, `1` test `@pytest.mark.slow` skip khi thiếu dataset), nâng coverage toàn `src/` từ **47%** lên **93%** (đo với model giả lập/mock và dữ liệu tổng hợp).
- Soạn thảo bộ tài liệu QA chuẩn gồm **Test Plan**, **60 Test Cases** đồng bộ tự động giữa Markdown và CSV (`utf-8-sig`), **Traceability Matrix**, và **Test Report**.
- Tái hiện và xác minh sửa thành công **3 bug** bằng `@pytest.mark.xfail(strict=True)` trước khi vá code (`BUG-002`, `BUG-003`, `BUG-004`), đồng thời phân loại rõ **2 giới hạn thiết kế/mô hình** (`LIM-001`, `LIM-002`) và **1 đề xuất cải tiến** (`ENH-001`).

**English:**
- Built an automated `pytest` suite (**135 passing tests** across **18 test files**, **1** `@pytest.mark.slow` skipped without local dataset) for **CrowdVision** (YOLO11s, ByteTrack, CSRNet, Streamlit), increasing `src/` code coverage from **47% to 93%** using mocked/stubbed models and synthetic OpenCV media.
- Authored complete QA documentation: **Test Plan**, **60 Test Cases** auto-synced between Markdown and Excel-ready CSV (`utf-8-sig`), **Traceability Matrix**, and **Test Report**.
- Reproduced **3 defects** with strict `xfail` tests prior to fixes (`BUG-002`, `BUG-003`, `BUG-004`), verified fixes in isolated commits, and documented **2 system/model limitations** (`LIM-001`, `LIM-002`) and **1 UI parity enhancement** (`ENH-001`).

---

### Phiên bản 2 — Trọng tâm QA cho sản phẩm AI / Computer Vision

**Tiếng Việt:**
- Thiết kế chiến lược kiểm thử đa tầng cho sản phẩm CV (**CrowdVision**): unit test cho logic đếm vượt vạch (`LineCounter`), giám sát vùng sức chứa & alert debounce (`zone_monitor`), tiling NMS theo IoS (`detect_tiled`), và kiểm thử bất biến bằng **Hypothesis** (property-based testing).
- Thiết lập **report integrity guard** và kiểm chứng công thức MAE/RMSE/bias trên bộ đánh giá **182 ảnh ShanghaiTech Part A test**, đối chiếu định lượng **CSRNet** (`MAE 66.94, RMSE 107.15, bias -19.68`) với **YOLO11s tiled 320px** (`MAE 408.49, bias -408.49`) để tách biệt lỗi code (`BUG-*`) với giới hạn bản chất mô hình (`LIM-001`).
- Tự động hóa kiểm thử giao diện **Streamlit** (`AppTest`) cho toàn bộ 8 trang với model mock, nâng coverage `src/ui/` từ **0% lên 85%** (ghi nhận minh bạch giới hạn widget JS `streamlit-image-coordinates`).

**English:**
- Designed multi-layer QA strategy for an AI/CV crowd-analytics app (**CrowdVision**): unit/boundary/state-transition tests for line crossing, zone occupancy & alert hysteresis, IoS-based tiled detection merging, and **Hypothesis** property-based invariant checks.
- Implemented **report integrity guards** and hand-verified MAE/RMSE/bias calculations across **182 ShanghaiTech Part A test images**, documenting why **CSRNet** (`MAE 66.94, RMSE 107.15`) complements **YOLO11s** (`MAE 408.49, bias -408.49`) rather than treating dense-crowd undercounting as a code bug (`LIM-001`).
- Automated headless **Streamlit UI** testing via `AppTest` across all 8 pages using mocked models, raising `src/ui/` coverage from **0% to 85%** while documenting third-party JS canvas (`streamlit-image-coordinates`) boundaries.

---

### Phiên bản 3 — Tối ưu Impact & Metrics (ATS / DevOps-minded QA)

**Tiếng Việt:**
- Mở rộng bộ kiểm thử Python từ **35 lên 135 tests** (`93%` coverage trên `src/`, **93%–100%** trên các module core counting/detection/tracking/CSRNet) mà không cần GPU hay tải trọng số mạng nhờ kiến trúc `Protocol` (`Detector`, `Tracker`) và fixture tổng hợp trong `conftest.py`.
- Chuẩn hóa vòng đời xử lý lỗi (**xfail reproduction → isolated fix commit → regression test**): phát hiện và khóa hồi quy 3 lỗi về validation tên zone (`casefold`), sai lệch tài liệu CLI/docstring, và tổng mật độ âm ở CSRNet.
- Cấu hình **GitHub Actions CI** (`ubuntu-latest`, Python `3.11` & `3.12`, PyTorch CPU wheel, cache `pip`, upload `coverage.xml` artifact) và `pre-commit` với `ruff` (`ruff.toml`). *(Workflow CI đã sẵn sàng trong repo, chờ chạy xác nhận trên GitHub Actions sau khi push).*

**English:**
- Scaled automated Python test suite from **35 to 135 passing tests** (**93%** overall `src/` coverage; **93%–100%** on core counting/detection/tracking/CSRNet modules) with zero GPU/network-weight dependencies via `Protocol`-based stubs and synthetic MP4 fixtures.
- Enforced defect-to-regression workflow (**strict `xfail` reproduction → single-bug fix commit → passing regression check**), resolving case-sensitivity inconsistency (`BUG-002`), vertical-line documentation gap (`BUG-003`), and unclamped negative density counts (`BUG-004`).
- Configured **GitHub Actions CI** (`ubuntu-latest`, Python `3.11`/`3.12`, CPU-only PyTorch, `pip` cache, `coverage.xml` artifact upload) and `ruff` `pre-commit` hooks *(CI workflow ready in repo, pending live GitHub Actions verification upon initial push)*.

---

## 2. Câu hỏi phỏng vấn dự đoán & Gợi ý trả lời

### 1. Vì sao bạn dùng fake/mock/stub cho YOLO và CSRNet trong bộ test, và con số coverage 93% có ý nghĩa gì?
- **Gợi ý trả lời:** Trong CI không có GPU, việc tải weights YOLO11s/CSRNet từ mạng và chạy inference trên video thật rất chậm và không tất định. Nhờ `src/` đã tách `Detector` và `Tracker` theo `Protocol`, tôi dùng `FakeDetector`, `FakeTracker` và checkpoint `CSRNet` nhỏ tạo trong `tmp_path` để kiểm thử toàn bộ logic nghiệp vụ (`LineCounter`, `zone_monitor`, `detect_tiled`, `video_io`, CLI, UI) chỉ trong ~33–46 giây.
- **Lưu ý trung thực cần nêu:** Coverage **93%** phản ánh độ phủ code Python khi chạy với **model giả lập/mock** và dữ liệu tổng hợp; nó chứng minh logic pipeline, validation, xử lý lỗi và điều phối UI hoạt động đúng, **không** thay thế cho đánh giá độ chính xác của mô hình AI trên tập dữ liệu thực tế. Các test chạy model thật nên tách riêng bằng `@pytest.mark.slow`.

### 2. Tại sao YOLO11s (kể cả cắt ô 320px) lại đếm thiếu nặng trên ShanghaiTech Part A (`MAE 408.49`, `bias -408.49`)? Đây có phải lỗi code không?
- **Gợi ý trả lời:** Không phải lỗi code, mà là **Known Model Limitation (`LIM-001`)**. Ảnh ShanghaiTech Part A là đám đông rất dày (trung bình hàng trăm đến >1.200 người/ảnh), kích thước mỗi người chỉ vài pixel và bị che khuất nặng. Mô hình object detection dựa trên bounding-box + NMS bị mất đặc trưng và loại bỏ các hộp chồng lấp, dẫn đến bias âm lớn (ở nhóm `>=1000` người, YOLO bias là `-1263.47`, trong khi CSRNet đạt MAE `201.96`). Do đó CrowdVision tách riêng CSRNet (`MAE 66.94`, `RMSE 107.15`) cho bài toán mật độ cao thay vì cố "sửa code" YOLO.

### 3. Bạn phân biệt `BUG-*`, `LIM-*`, và `ENH-*` dựa trên tiêu chí nào?
- **Gợi ý trả lời:**
  - `BUG-*` là khi code vi phạm đặc tả, sai logic tính toán hoặc bất nhất giữa các tầng (`BUG-002`: `load_zones` phân biệt hoa/thường trong khi UI/`configure_zones` dùng `casefold()`; `BUG-003`: docstring/CLI thiếu `line_x`; `BUG-004`: `predict_rgb` không kẹp `>= 0` như `analysis.py`/`video.py`).
  - `LIM-*` là giới hạn bản chất của thuật toán hoặc giả định thiết kế đã được ghi nhận (`LIM-001`: giới hạn detector trên đám đông dày; `LIM-002`: vạch cố định pixel trên camera di chuyển `linecrosser.mp4`).
  - `ENH-*` là yêu cầu nâng cấp tính năng hoặc đồng bộ UX khi hành vi hiện tại vẫn đúng đặc tả (`ENH-001`: UI Zone Monitoring chưa mở slider `near_full_ratio` và alert debounce như CLI).

### 4. Bạn đã chọn ngưỡng cho regression test như thế nào và giới hạn của nó là gì?
- **Gợi ý trả lời:** Trên 182 ảnh ShanghaiTech Part A test, baseline đo được của CSRNet là `MAE = 66.94`, `RMSE = 107.15`; của YOLO tiled là `MAE = 408.49`, `bias = -408.49`. Tôi đặt ngưỡng guard là `CSRNet MAE <= 70.0`, `RMSE <= 110.0`, `YOLO MAE <= 420.0`, `bias < 0`, kèm kiểm tra chéo số CSRNet giữa `outputs/csrnet/metrics.json` và `outputs/frame_evaluation_tiled/frame_metrics.json` khớp trong sai số `1e-3`.
- **Giới hạn:** Cần nói rõ đây là **report integrity guard** kiểm tra các tệp kết quả đã lưu không bị ghi đè sai hay lệch giữa 2 lần báo cáo, **không** phải chạy lại model trên toàn tập ảnh trong CI. Ngoài ra tôi viết thêm unit test tính toán `metric_summary`, `density_groups`, `ground_truth_count` bằng đáp án tính tay và một test `@pytest.mark.slow` cho môi trường có dataset cục bộ.

### 5. Hãy kể một bug bạn tự tìm thấy trong dự án và quy trình tái hiện — sửa — xác minh.
- **Gợi ý trả lời:** Ví dụ `BUG-002` hoặc `BUG-004`:
  - Với `BUG-002`, khi đọc chéo `src/counting/zone_monitor.py` và `src/ui/zone_monitoring.py`, tôi phát hiện `load_zones()` dùng `name in names` (cho phép `"Zone A"` và `"zone a"` cùng tồn tại), trong khi UI dùng `.casefold()` báo trùng. Tôi viết test tái hiện gắn `@pytest.mark.xfail(strict=True)`, chạy xác nhận `XFAIL`, sau đó mới sửa `load_zones` sang `name.casefold()` (commit `2795d3f`), bỏ `xfail`, thêm case kiểm tra 2 tên khác nhau vẫn hợp lệ và chạy lại toàn bộ suite.
  - Với `BUG-004`, tôi tạo một checkpoint `CSRNet` nhỏ với `weight = 0` và `output_layer.bias = -1.0` để tái hiện `count = -64.0 < 0` bằng `xfail(strict=True)`, rồi sửa kẹp `max(0.0, float(density.sum()))` (commit `b8f7509`).

### 6. Bạn áp dụng kỹ thuật thiết kế test case nào cho `LineCounter` và `zone_monitor`?
- **Gợi ý trả lời:** Kết hợp 4 kỹ thuật:
  - **Boundary Value:** `crossing_margin = 0` khi người đứng đúng trên vạch (`coordinate == line`), ngưỡng `near_full` đúng bằng `80%` / `90%`, điểm footpoint nằm đúng trên cạnh polygon (`cv2.pointPolygonTest >= 0`), biên `max_idle_frames` (vắng đúng `N` frame vẫn giữ, `N+1` mới quên vì `_forget_idle_tracks()` chạy ở cuối `update()`).
  - **State Transition:** chu kỳ `normal -> over_capacity blip -> normal` (không bắn alert), quá tải kéo dài + flicker (bắn 1 lần), `clear_streak` đủ lâu để re-arm alert.
  - **Error Guessing:** JSON sai cấu trúc, `capacity = 0` / `True` (bool là subclass của `int` trong Python!), polygon 3 điểm thẳng hàng diện tích 0, video 0 frame.
  - **Property-Based (`hypothesis`):** chứng minh bất biến `total == entered + exited`, `net == entered - exited`, và các zone đôi một rời nhau (`isdisjoint`). Thú vị là Hypothesis từng bắt được trường hợp chiến lược sinh ngẫu nhiên tạo 2 box trùng `track_id` trong cùng 1 frame — giúp tôi làm rõ tiền điều kiện `unique_by=track_id` của tracker output.

### 7. Kiểm thử giao diện Streamlit bằng `AppTest` làm được gì và phần nào chưa phủ?
- **Gợi ý trả lời:** `streamlit.testing.v1.AppTest` cho phép kiểm thử headless không cần bật browser: kiểm tra khởi động `app.py`, chuyển qua 8 trang sidebar, bấm card trên Dashboard, xác minh trạng thái rỗng/có dữ liệu và nút download JSON/CSV ở `Evaluation & Reports`, mô phỏng ảnh hỏng (`decode_image`) và lỗi model (`RuntimeError`) qua mock để đảm bảo UI báo `st.error` thân thiện mà không crash (`85%` coverage cho `src/ui/`).
- **Giới hạn rõ ràng:** `AppTest` **không** giả lập được thao tác click chuột lên custom JS component `streamlit-image-coordinates` ở trang Zone Monitoring. Phần này được kiểm thử gián tiếp ở mức hàm vẽ `draw_roi_preview`, `load_zones_from_dict` và luồng fallback JSON editor, đồng thời ghi nhận trong `test-plan.md` là đề xuất mở rộng với Playwright nếu cần E2E trình duyệt thật.

### 8. Khi chạy OpenCV trên Windows gặp nhiễu `moov atom not found` và lỗi `PermissionError` với `tmp_path`, bạn xử lý thế nào?
- **Gợi ý trả lời:**
  - Lỗi `PermissionError` ở Windows Temp khi chạy `pytest` được xử lý sạch trong `pytest.ini` bằng `--basetemp=.pytest_tmp` (đồng thời ignore `.pytest_tmp/` trong `.gitignore`).
  - Thông báo `[mov,mp4,...] moov atom not found` do thư viện C FFmpeg bên trong OpenCV ghi thẳng ra stderr khi test cố tình mở file MP4 hỏng. Tôi dùng `capfd` (có tác dụng trên Linux/CI) và ghi rõ trong docstring của `test_open_video_rejects_non_video_file` để đội dev/QA biết đây là stderr kỳ vọng của negative test, tránh sửa sai hành vi kiểm tra file hỏng.

### 9. Bạn thiết kế GitHub Actions CI cho dự án PyTorch/OpenCV như thế nào để chạy nhanh và ổn định?
- **Gợi ý trả lời:** Dùng `ubuntu-latest` với ma trận Python `3.11` và `3.12`, cache `pip`, cài `libgl1` và `libglib2.0-0` cho OpenCV, cài `torch` & `torchvision` bản CPU từ `download.pytorch.org/whl/cpu` trước khi cài `requirements-dev.txt` (tránh tải gói CUDA nặng hàng GB), sau đó chạy `pytest -m "not slow" --cov=src --cov-report=term-missing --cov-report=xml` và upload `coverage.xml` làm artifact.
- **Lưu ý trung thực:** Workflow `.github/workflows/ci.yml` đã cấu hình hoàn chỉnh và lệnh `pytest` tương ứng đã pass `135/135` (1 slow deselected) trên máy local, tuy nhiên **chưa** xác nhận chạy thực tế trên GitHub Actions runner do repo chưa được push lên remote.

### 10. Làm sao để tài liệu Test Case (`test-cases.md`, `test-cases.csv`) không bị lỗi thời khi code test thay đổi?
- **Gợi ý trả lời:** Thay vì sửa tay song song 2 file Markdown và CSV (rất dễ lệch), tôi viết script `docs/testing/generate_test_cases.py` làm nguồn dữ liệu duy nhất để sinh đồng thời cả `test-cases.md` (hiển thị đẹp trên GitHub) và `test-cases.csv` (mã hóa `utf-8-sig` để mở tiếng Việt chuẩn trên Excel), kết hợp `traceability-matrix.md` ánh xạ 1-1 tới tên hàm `pytest` thật trong `tests/`.
