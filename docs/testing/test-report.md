# Test Report — CrowdVision (Cập nhật sau sửa Bug & Bước 4)

- **Ngày thực thi:** 2026-12-03
- **Môi trường:** Windows 11, Python 3.12.9 (`.venv`), `pytest 8.4.2`, `pytest-cov 6.3.0`, `hypothesis 6.170.27`, `streamlit 1.65.0`
- **Phạm vi chạy thật:** Toàn bộ bộ test non-slow (`-m "not slow"`) trên **19** tệp test (`tests/test_*.py`, bao gồm **8** test giao diện Streamlit `AppTest` với model fake/stub); test `@pytest.mark.slow` mặc định bỏ qua do không có tập ShanghaiTech cục bộ.

---

## 1. Tóm tắt kết quả thực thi

Lệnh đã chạy:

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not slow" --cov=src --cov-report=term-missing
```

- **Tổng số test thu thập được:** 136 (`1` deselected do `-m "not slow"`, `135` selected)
- **Pass:** **135** *(bao gồm 8 test UI mới ở Bước 4 và 4 test xác nhận bản sửa `BUG-002`, `BUG-003`, `BUG-004`)*
- **XFail:** **0** *(3 bug đã được sửa và xác nhận pass)*
- **Fail:** **0**
- **Skip / Deselected:** **1** (`test_evaluate_real_models_on_shanghaitech_subset_slow`)
- **Thời gian chạy:** `77.13s`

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
src\ui\crowd_density.py               61     16    74%   26-38, 46-50, 73-74
src\ui\dashboard.py                   26      0   100%
src\ui\image_analysis.py              46      0   100%
src\ui\model_comparison.py            43      2    95%   44-45
src\ui\paths.py                        4      0   100%
src\ui\reports.py                     41      0   100%
src\ui\tracking.py                     71     10    86%   23-25, 53-54, 76-77, 87-89
src\ui\video_analysis.py              34      2    94%   35-36
src\ui\zone_monitoring.py            153     50    67%   31-33, 38, 62-65, 69-81, 89-90, 92-93, 95-111, 115-118, 120-126, 164-165, 185-186
src\video_io.py                       43      3    93%   39, 42, 59
----------------------------------------------------------------
TOTAL                               1379     96    93%
```

### Coverage `src/ui/*` trước và sau Bước 4 (`tests/test_ui_app.py`: 8 passed in 30.32s)

| Module UI | Trước Bước 4 | Sau Bước 4 |
|---|---|---|
| `src\ui\common.py` | 0% | **95%** |
| `src\ui\crowd_density.py` | 0% | **74%** |
| `src\ui\dashboard.py` | 0% | **100%** |
| `src\ui\image_analysis.py` | 0% | **100%** |
| `src\ui\model_comparison.py` | 0% | **95%** |
| `src\ui\paths.py` | 0% | **100%** |
| `src\ui\reports.py` | 0% | **100%** |
| `src\ui\tracking.py` | 0% | **86%** |
| `src\ui\video_analysis.py` | 0% | **94%** |
| `src\ui\zone_monitoring.py` | 0% | **67%** |
| **Tổng `src/ui/` (574 stmts)** | **0%** | **85%** |
| **Tổng toàn `src/` (1379 stmts)** | **58%** *(sau Bước 3)* | **93%** |

---

## 3. Trạng thái Bug, Known Limitations & Enhancements

| Mã | Loại | Tóm tắt | Mức độ | Trạng thái |
|---|---|---|---|---|
| [BUG-002](./bug-reports/BUG-002-zone-name-case-sensitivity.md) | Functional Bug | `load_zones` kiểm tra trùng tên không phân biệt hoa/thường thống nhất với UI/`configure_zones`. | Medium | **Fixed (`2795d3f`)** |
| [BUG-003](./bug-reports/BUG-003-line-counter-vertical-docs-mismatch.md) | Documentation Bug | Docstring `LineCounter.update()` và `--help` của `count_line_crossing.py` mô tả cả `line_x`. | Low | **Fixed (`07406d2`)** |
| [BUG-004](./bug-reports/BUG-004-csrnet-unclamped-negative-count.md) | Functional Bug | `CSRNetCounter.predict_rgb()` kẹp tổng mật độ `>= 0.0` thống nhất với `analysis.py` và `video.py`. | Low | **Fixed (`b8f7509`)** |
| [LIM-001](./bug-reports/LIM-001-yolo-dense-crowd-underestimation.md) | Known Model Limitation | YOLO11s (tiled 320px) đếm thiếu nặng trên ShanghaiTech Part A test: MAE `408.49`, bias `-408.49` (so với CSRNet MAE `66.94`, bias `-19.68`). | Medium | Open (Documented / Mitigated by Architecture) |
| [LIM-002](./bug-reports/LIM-002-fixed-line-moving-camera.md) | Design / Scope Limitation | Vạch đếm cố định theo tọa độ pixel (`line_x`/`line_y`) sai ý nghĩa khi camera di chuyển hoặc video cắt cảnh. | High | Open (Accepted Design Limitation) |
| [ENH-001](./bug-reports/ENH-001-ui-zone-thresholds.md) | Enhancement | Giao diện Zone Monitoring chưa cho tùy chỉnh `near_full_ratio` và alert debounce như CLI. | Low (Priority) | Open (Backlog) |

---

## 4. Giới hạn & Rủi ro còn lại
1. **Tương tác canvas `streamlit-image-coordinates`:** Nằm ngoài khả năng giả lập sự kiện chuột JS của `AppTest` (đã ghi rõ trong [test-plan.md](./test-plan.md)); đã kiểm thử logic `draw_roi_preview`, `load_zones_from_dict` và fallback JSON editor.
2. **Test `@pytest.mark.slow`:** Chưa chạy trên tập ShanghaiTech thật vì không có dataset cục bộ.
3. **CI/CD:** Chưa thiết lập workflow tự động (triển khai ở Bước 5).
