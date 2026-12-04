# Test Report — CrowdVision (Cập nhật sau gộp giao diện 4 mục)

- **Ngày thực thi:** 2026-12-04
- **Môi trường:** Windows 11, Python 3.12.9 (`.venv`), `pytest 8.4.2`, `pytest-cov 6.3.0`, `hypothesis 6.170.27`, `streamlit` (`AppTest`)
- **Phạm vi chạy thật:** Toàn bộ bộ test non-slow (`-m "not slow"`) trên **19** tệp test (`tests/test_*.py`, bao gồm **9** test giao diện & unit UI trong `tests/test_ui_app.py` với model fake/stub); test `@pytest.mark.slow` mặc định bỏ qua do không có tập ShanghaiTech cục bộ.

---

## 1. Tóm tắt kết quả thực thi

Lệnh đã chạy:

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not slow" --cov=src --cov-report=term-missing
```

- **Tổng số test thu thập được:** 137 (`1` deselected do `-m "not slow"`, `136` selected)
- **Pass:** **136** *(bao gồm 9 test UI & compatibility unit tests trong `tests/test_ui_app.py` và 4 test xác nhận bản sửa `BUG-002`, `BUG-003`, `BUG-004`)*
- **XFail:** **0**
- **Fail:** **0**
- **Deselected / Skip:** **1** (`test_evaluate_real_models_on_shanghaitech_subset_slow`)
- **Thời gian chạy:** `69.52s`

---

## 2. Kết quả Code Coverage theo module (`src/`)

### Tổng hợp toàn dự án (`pytest -m "not slow" --cov=src --cov-report=term-missing`)

```text
Name                               Stmts   Miss  Cover   Missing
----------------------------------------------------------------
src\__init__.py                        0      0   100%
src\counting\__init__.py               3      0   100%
src\counting\flow_video.py            68      0   100%
src\counting\line_counter.py          71      0   100%
src\counting\zone_monitor.py         141      0   100%
src\crowd_counting\__init__.py         4      0   100%
src\crowd_counting\analysis.py        80      0   100%
src\crowd_counting\csrnet.py          74      5    93%   60, 65-70
src\crowd_counting\video.py           68      1    99%   23
src\detection\__init__.py              3      0   100%
src\detection\detector.py            104      2    98%   91, 135
src\detection\video_processor.py      43      0   100%
src\tracking\__init__.py               2      0   100%
src\tracking\tracker.py              101      0   100%
src\ui\__init__.py                     0      0   100%
src\ui\common.py                      95      5    95%   16-17, 27, 31, 58
src\ui\dashboard.py                   25      0   100%
src\ui\image_analysis.py             144      2    99%   186, 203
src\ui\paths.py                        4      0   100%
src\ui\reports.py                     41      0   100%
src\ui\video_analysis.py             284     60    79%   76-77, 123-124, 146-148, 209-210, 242-244, 272-275, 279-293, 299-300, 302-303, 305-321, 325-328, 330-336, 378-379, 400-401, 444-445
src\video_io.py                       43      3    93%   39, 42, 59
----------------------------------------------------------------
TOTAL                               1398     78    94%
```

### Coverage `src/ui/*` trước và sau gộp giao diện 4 mục (`tests/test_ui_app.py`)

| Module UI | Trước gộp UI (8 trang) | Sau gộp UI (4 mục) |
|---|---|---|
| `src\ui\common.py` | **95%** | **95%** |
| `src\ui\dashboard.py` | **100%** | **100%** |
| `src\ui\image_analysis.py` | **100%** | **99%** |
| `src\ui\paths.py` | **100%** | **100%** |
| `src\ui\reports.py` | **100%** | **100%** |
| `src\ui\video_analysis.py` | **94%** | **79%** |
| **Tổng `src/ui/`** | **85%** *(574 stmts)* | **89%** *(593 stmts, 67 missed)* |
| **Tổng toàn `src/`** | **93%** *(1,379 stmts)* | **94%** *(1,398 stmts, 78 missed)* |

---

## 3. Trạng thái Bug, Known Limitations & Enhancements

| Mã | Loại | Tóm tắt | Mức độ | Trạng thái |
|---|---|---|---|---|
| [BUG-002](./bug-reports/BUG-002-zone-name-case-sensitivity.md) | Functional Bug | `load_zones` kiểm tra trùng tên không phân biệt hoa/thường thống nhất với UI/`configure_zones`. | Medium | **Fixed (`2795d3f`)** |
| [BUG-003](./bug-reports/BUG-003-line-counter-vertical-docs-mismatch.md) | Documentation Bug | Docstring `LineCounter.update()` và `--help` của `count_line_crossing.py` mô tả cả `line_x`. | Low | **Fixed (`07406d2`)** |
| [BUG-004](./bug-reports/BUG-004-csrnet-unclamped-negative-count.md) | Functional Bug | `CSRNetCounter.predict_rgb()` kẹp tổng mật độ `>= 0.0` thống nhất với `analysis.py` và `video.py`. | Low | **Fixed (`b8f7509`)** |
| [BUG-005](./bug-reports/BUG-005-low-contrast-dark-mode.md) | UI / Accessibility Bug | Bổ sung `.streamlit/config.toml` và nền phẳng tối cho chế độ tối Streamlit. | Medium | **Fixed (`e30ba29`)** |
| [LIM-001](./bug-reports/LIM-001-yolo-dense-crowd-underestimation.md) | Known Model Limitation | YOLO11s (tiled 320px) đếm thiếu nặng trên ShanghaiTech Part A test: MAE `408.49`, bias `-408.49` (so với CSRNet MAE `66.94`, bias `-19.68`). | Medium | Open (Documented / Mitigated by Architecture) |
| [LIM-002](./bug-reports/LIM-002-fixed-line-moving-camera.md) | Design / Scope Limitation | Vạch đếm cố định theo tọa độ pixel (`line_x`/`line_y`) sai ý nghĩa khi camera di chuyển hoặc video cắt cảnh. | High | Open (Accepted Design Limitation) |
| [ENH-001](./bug-reports/ENH-001-ui-zone-thresholds.md) | Enhancement | Giao diện Zone Monitoring chưa cho tùy chỉnh `near_full_ratio` và alert debounce như CLI. | Low (Priority) | Open (Backlog) |
| [ENH-003](./bug-reports/ENH-003-single-pass-pipeline.md) | Enhancement | Trang Giám sát video hiện chạy một chế độ mỗi lần (`video_mode`); chưa gộp pipeline single-pass và chạy nhiều chế độ cùng lúc. | Medium (Priority) | Open (Backlog) |

---

## 4. Giới hạn & Rủi ro còn lại
1. **Tương tác canvas `streamlit-image-coordinates`:** Nằm ngoài khả năng giả lập sự kiện chuột JS của `AppTest` (đã ghi rõ trong [test-plan.md](./test-plan.md)); đã kiểm thử logic `draw_roi_preview`, `load_zones_from_dict` và fallback JSON editor.
2. **Test `@pytest.mark.slow`:** Chưa chạy trên tập ShanghaiTech thật vì không có dataset cục bộ.
3. **Ngưỡng `COMPAT_RATIO_THRESHOLD = 1.5` & `COMPAT_MIN_ABS_DIFF = 10`:** Là ngưỡng heuristic chưa hiệu chuẩn thực nghiệm, chỉ dùng để cảnh báo trung lập khi YOLO và CSRNet lệch lớn.
