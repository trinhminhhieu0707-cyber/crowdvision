# Test Report — CrowdVision (Cập nhật sau ENH-003 Pipeline Một Lượt)

- **Ngày thực thi:** 2026-12-04
- **Môi trường:** Windows 10/11 (`Windows-10-10.0.19045-SP0`, `Intel64 Family 6 Model 165 Stepping 2, GenuineIntel`), Python 3.12.9 (`.venv`), `pytest 8.4.2`, `pytest-cov 6.3.0`, `hypothesis 6.170.27`, `streamlit` (`AppTest`)
- **Phạm vi chạy thật:** Toàn bộ bộ test non-slow (`-m "not slow"`) trên **22** tệp test (`tests/test_*.py`, bao gồm **4** test pipeline một lượt trong `tests/test_single_pass_monitor.py`, **2** test chuyển mã H.264 trong `tests/test_video_transcode.py`, **4** unit test hàm thuần vùng trong `tests/test_ui_zone_helpers.py`, và **6** test giao diện trong `tests/test_ui_app.py` với model fake/stub); toàn bộ test lõi CSRNet được giữ nguyên; test `@pytest.mark.slow` mặc định deselected do không có tập ShanghaiTech cục bộ.

---

## 1. Tóm tắt kết quả thực thi

Lệnh đã chạy:

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not slow" --cov=src --cov-report=term-missing
```

- **Tổng số test thu thập được:** 144 (`1` deselected do `-m "not slow"`, `143` selected)
- **Pass:** **143**
- **XFail:** **0**
- **Fail:** **0**
- **Deselected / Skip:** **1** (`test_evaluate_real_models_on_shanghaitech_subset_slow`)
- **Thời gian chạy:** `53.68s`

---

## 2. Kết quả Code Coverage theo module (`src/`)

```text
Name                               Stmts   Miss  Cover   Missing
----------------------------------------------------------------
src\__init__.py                        0      0   100%
src\counting\__init__.py               3      0   100%
src\counting\flow_video.py            69      0   100%
src\counting\line_counter.py          71      0   100%
src\counting\zone_monitor.py         150      0   100%
src\crowd_counting\__init__.py         4      0   100%
src\crowd_counting\analysis.py        80      0   100%
src\crowd_counting\csrnet.py          74      5    93%   60, 65-70
src\crowd_counting\video.py           68      2    97%   23, 35
src\detection\__init__.py              3      0   100%
src\detection\detector.py            104      2    98%   91, 135
src\detection\video_processor.py      43      0   100%
src\pipeline\__init__.py               2      0   100%
src\pipeline\monitor.py               82      0   100%
src\tracking\__init__.py               2      0   100%
src\tracking\tracker.py              101      0   100%
src\ui\__init__.py                     0      0   100%
src\ui\common.py                      91      6    93%   16-17, 45, 52-53, 70
src\ui\paths.py                        4      0   100%
src\ui\reports.py                     44      9    80%   57-72
src\ui\video_analysis.py             287     52    82%   54, 126-129, 134-173, 203, 205-208, 223-227, 232-233, 251, 307, 447-448, 532-533, 540
src\ui\zone_helpers.py                77      0   100%
src\video_io.py                       43      3    93%   39, 42, 59
src\video_transcode.py                21      0   100%
----------------------------------------------------------------
TOTAL                               1423     79    94%
```

| Nhóm module | Trước (`BUG-006` + `ENH-002`) | Sau (`feature/ui-redesign`) |
|---|---|---|
| `src/pipeline/` | **100%** *(84 stmts, 0 missed)* | **100%** *(84 stmts, 0 missed)* |
| `src/video_transcode.py` | **100%** *(21 stmts, 0 missed)* | **100%** *(21 stmts, 0 missed)* |
| `src/ui/zone_helpers.py` | — | **100%** *(77 stmts, 0 missed)* |
| `src/ui/` | **88%** *(440 stmts, 54 missed)* | **87%** *(503 stmts, 67 missed)* |
| **Tổng toàn `src/`** | **95%** *(1,360 stmts, 66 missed)* | **94%** *(1,423 stmts, 79 missed)* |

---

## 3. Đo thời gian chạy thực tế: Một lượt vs Chạy từng chế độ riêng

- **Máy đo:** `Windows-10-10.0.19045-SP0` · `Intel64 Family 6 Model 165 Stepping 2, GenuineIntel` · Python `3.12.9` · CPU (`yolo11s.pt`, sau warm-up predictor).
- **Video kiểm thử:** 45 khung hình (`640×360`, `15.0 FPS`), bật cả vạch `line_y=180` và 1 vùng `Gate`.

| Cách chạy | Thời gian thực thi | Ghi chú |
|---|---|---|
| `process_flow_video` (riêng) | `4.73s` | Chỉ đếm vượt vạch |
| `process_zone_video` (riêng) | `4.55s` | Chỉ giám sát vùng ROI |
| **Tổng 2 lượt chạy riêng (`flow + zone`)** | **`9.28s`** | Chạy YOLO + ByteTrack 2 lần |
| **`process_monitoring_video` (một lượt)** | **`4.49s`** | Chạy YOLO + ByteTrack **1 lần**, xuất đủ IN/OUT + vùng + alerts (**nhanh hơn 2.07×**) |

---

## 4. Trạng thái Bug, Known Limitations & Enhancements

| Mã | Loại | Tóm tắt | Mức độ | Trạng thái |
|---|---|---|---|---|
| [BUG-002](./bug-reports/BUG-002-zone-name-case-sensitivity.md) | Functional Bug | `load_zones` kiểm tra trùng tên không phân biệt hoa/thường thống nhất với UI/`configure_zones`. | Medium | **Fixed (`2795d3f`)** |
| [BUG-003](./bug-reports/BUG-003-line-counter-vertical-docs-mismatch.md) | Documentation Bug | Docstring `LineCounter.update()` và `--help` của `count_line_crossing.py` mô tả cả `line_x`. | Low | **Fixed (`07406d2`)** |
| [BUG-004](./bug-reports/BUG-004-csrnet-unclamped-negative-count.md) | Functional Bug | `CSRNetCounter.predict_rgb()` kẹp tổng mật độ `>= 0.0` thống nhất với `analysis.py` và `video.py`. | Low | **Fixed (`b8f7509`)** |
| [BUG-005](./bug-reports/BUG-005-low-contrast-dark-mode.md) | UI / Accessibility Bug | Bổ sung `.streamlit/config.toml` và nền phẳng tối cho chế độ tối Streamlit. | Medium | **Fixed (`e30ba29`)** |
| [BUG-006](./bug-reports/BUG-006-video-not-playable-in-browser.md) | Browser Compatibility Bug | Chuyển mã video UI sang H.264 (`yuv420p + faststart`) bằng `imageio-ffmpeg` và giữ nút tải file gốc. | High | **Fixed (`c573244`)** |
| [LIM-001](./bug-reports/LIM-001-yolo-dense-crowd-underestimation.md) | Known Model Limitation | YOLO11s (tiled 320px) đếm thiếu nặng trên ShanghaiTech Part A test: MAE `408.49`, bias `-408.49`; giao diện ứng dụng không hỗ trợ đám đông dày. | Medium | Open (Documented / Scope Boundary) |
| [LIM-002](./bug-reports/LIM-002-fixed-line-moving-camera.md) | Design / Scope Limitation | Vạch đếm cố định theo tọa độ pixel (`line_x`/`line_y`) sai ý nghĩa khi camera di chuyển hoặc video cắt cảnh. | High | Open (Accepted Design Limitation) |
| [ENH-001](./bug-reports/ENH-001-ui-zone-thresholds.md) | Enhancement | Giao diện Zone Monitoring chưa cho tùy chỉnh `alert_min_seconds` / `alert_clear_seconds` như CLI (đã hỗ trợ `near_full_ratio` trên UI). | Low (Priority) | Open (Backlog) |
| [ENH-002](./bug-reports/ENH-002-yolo-parameter-sensitivity.md) | Enhancement / Usability | Đưa tham số vào `Nâng cao`, thêm help text tiếng Việt, giới hạn IoU `<= 0.70` (đã ghi nhận tổ hợp 74 ô: `Confidence=0.05, IoU=0.9`); còn mở phần hiệu chuẩn trên nhiều ảnh. | Low | **Mitigated (`7d3a0e0`)** |
| [ENH-003](./bug-reports/ENH-003-single-pass-pipeline.md) | Enhancement | Đã triển khai pipeline một lượt `process_monitoring_video` và tích hợp vào trang `Giám sát`. | Medium (Priority) | **Mitigated / Done (`e1be39e`, `ed92c12`, `0fb910f`)** |
| [ENH-005](./bug-reports/ENH-005-ui-redesign-rect-zones.md) | Enhancement / UX Redesign | Rút gọn giao diện còn 2 mục (`Giám sát`, `Báo cáo`), stepper 4 bước và vẽ vùng hình chữ nhật 2 lần bấm. | Medium (Priority) | **Done (`fd6e87a`, `7d3a0e0`, `7192ea7`)** |

---

## 5. Giới hạn & Rủi ro còn lại
1. **Phạm vi triển khai thực tế:** Ứng dụng nhắm đến **camera cố định, đám đông mật độ thưa đến vừa**; **đám đông dày không được hỗ trợ trên giao diện (`LIM-001`)**.
2. **Tương tác canvas `streamlit-image-coordinates`:** Nằm ngoài khả năng giả lập sự kiện chuột JS của `AppTest` (đã ghi rõ trong [test-plan.md](./test-plan.md)); đã kiểm thử logic `draw_roi_preview`, `load_zones_from_dict` và fallback JSON editor.
3. **Test `@pytest.mark.slow`:** Chưa chạy trên tập ShanghaiTech thật vì không có dataset cục bộ.
