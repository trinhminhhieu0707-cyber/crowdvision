# Test Report — CrowdVision (Cập nhật sau Bước 3)

- **Ngày thực thi:** 2026-12-02
- **Môi trường:** Windows 11, Python 3.12.9 (`.venv`), `pytest 8.4.2`, `pytest-cov 6.3.0`, `hypothesis 6.170.27`
- **Phạm vi chạy thật:** Toàn bộ bộ test non-slow (`-m "not slow"`) trên 16 tệp test trong `tests/`, sử dụng fake/stub cho YOLO/ByteTrack và checkpoint PyTorch tổng hợp cục bộ; test `@pytest.mark.slow` mặc định được bỏ qua vì không có tập ShanghaiTech cục bộ. Phần UI Streamlit (`src/ui/`) chưa thực thi (dự kiến Bước 4).

---

## 1. Tóm tắt kết quả thực thi

Lệnh đã chạy:

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not slow" --cov=src --cov-report=term-missing
```

- **Tổng số test thu thập được:** 127 (`1` deselected do `-m "not slow"`, `126` selected)
- **Pass:** **123** *(tăng +88 test pass so với baseline 35)*
- **XFail (tái hiện bug đã mở):** **3** (`BUG-002`, `BUG-003`, `BUG-004` — chạy với `strict=True`)
- **Fail:** **0**
- **Skip / Deselected:** **1** (`test_evaluate_real_models_on_shanghaitech_subset_slow`)
- **Thời gian chạy:** `25.33s`

### Lệnh kiểm tra riêng test đánh giá & bug tái hiện (`-v -rsx`)
```text
tests/test_evaluation_metrics.py::test_metric_summary_matches_hand_calculated_values PASSED
tests/test_evaluation_metrics.py::test_density_groups_bins_and_computes_per_model_errors PASSED
tests/test_evaluation_metrics.py::test_ground_truth_count_reads_shanghaitech_mat_and_rejects_bad_format PASSED
tests/test_evaluation_metrics.py::test_report_integrity_guard_saved_evaluation_thresholds PASSED
tests/test_evaluation_metrics.py::test_report_integrity_guard_cross_checks_csrnet_metrics PASSED
tests/test_evaluation_metrics.py::test_evaluate_real_models_on_shanghaitech_subset_slow SKIPPED
tests/test_bug_repros.py::test_bug_002_load_zones_rejects_case_insensitive_duplicate_names XFAIL
tests/test_bug_repros.py::test_bug_003_line_counter_and_cli_docs_describe_vertical_line XFAIL
tests/test_bug_repros.py::test_bug_004_csrnet_counter_clamps_negative_density_count XFAIL
=================== 5 passed, 1 skipped, 3 xfailed in 2.30s ===================
```

---

## 2. So sánh Code Coverage trước và sau Bước 3 (`src/`)

| Module | Trước (35 tests) | Sau Bước 3 (126 selected) | Chênh lệch | Ghi chú dòng chưa phủ |
|---|---|---|---|---|
| `src\counting\flow_video.py` | 90% | **100%** | +10% | Đã phủ toàn bộ |
| `src\counting\line_counter.py` | 94% | **100%** | +6% | Đã phủ toàn bộ |
| `src\counting\zone_monitor.py` | 89% | **100%** | +11% | Đã phủ toàn bộ |
| `src\crowd_counting\analysis.py` | 95% | **100%** | +5% | Đã phủ toàn bộ |
| `src\crowd_counting\csrnet.py` | 30% | **93%** | +63% | Còn dòng `60, 65-70` (branch CUDA device index & fallback PyTorch `weights_only`) |
| `src\crowd_counting\video.py` | 97% | **97%** | 0% | Còn dòng `23, 35` (nhánh 0 frame và 1 điểm trong `_save_count_trend`) |
| `src\detection\detector.py` | 74% | **98%** | +24% | Còn dòng `91, 135` (`detect_tiled` bad image & `_merge_detections` len<=1) |
| `src\detection\video_processor.py` | 100% | **100%** | 0% | Đã phủ toàn bộ |
| `src\tracking\tracker.py` | 53% | **100%** | +47% | Đã phủ toàn bộ |
| `src\video_io.py` | 93% | **93%** | 0% | Còn nhánh lỗi OS/codec nội bộ OpenCV (`39, 42, 59`) |
| `src\ui\*` | 0% | **0%** | 0% | *Chưa thực thi — dự kiến Bước 4 (`AppTest`)* |
| **TOTAL (`src/`)** | **47%** | **58%** | **+11%** | Toàn bộ non-UI core đã đạt `93%–100%` |

---

## 3. Danh sách Bug, Known Limitations & Enhancements

| Mã | Loại | Tóm tắt | Mức độ | Trạng thái |
|---|---|---|---|---|
| [LIM-001](./bug-reports/LIM-001-yolo-dense-crowd-underestimation.md) | Known Model Limitation | YOLO11s (tiled 320px) đếm thiếu nặng trên ShanghaiTech Part A test: MAE `408.49`, bias `-408.49` (so với CSRNet MAE `66.94`, bias `-19.68`). | Medium | Documented / Mitigated by Architecture |
| [LIM-002](./bug-reports/LIM-002-fixed-line-moving-camera.md) | Design / Scope Limitation | Vạch đếm cố định theo tọa độ pixel (`line_x`/`line_y`) sai ý nghĩa khi camera di chuyển hoặc video cắt cảnh (`phase7b_linecrosser_review.md`). | High | Open (Accepted Design Limitation) |
| [BUG-002](./bug-reports/BUG-002-zone-name-case-sensitivity.md) | Functional Bug | `load_zones` kiểm tra trùng tên phân biệt hoa/thường, bất nhất với `.casefold()` ở UI và `configure_zones.py`. | Medium | Open (`XFAIL` tái hiện) |
| [BUG-003](./bug-reports/BUG-003-line-counter-vertical-docs-mismatch.md) | Documentation Bug | Docstring `LineCounter.update()` và description `count_line_crossing.py` thiếu mô tả `line_x` (đường dọc). | Low | Open (`XFAIL` tái hiện) |
| [BUG-004](./bug-reports/BUG-004-csrnet-unclamped-negative-count.md) | Functional Bug | `CSRNetCounter.predict_rgb()` trả về `count` âm khi density map có giá trị âm (không nhất quán với `analysis.py`). | Low | Open (`XFAIL` tái hiện) |
| [ENH-001](./bug-reports/ENH-001-ui-zone-thresholds.md) | Enhancement | Giao diện Zone Monitoring chưa cho tùy chỉnh `near_full_ratio` và alert debounce như CLI. | Low (Priority) | Open (Backlog) |

---

## 4. Phần chưa thực thi & Rủi ro còn lại
1. **Giao diện Streamlit (`app.py`, `src/ui/*`):** Chưa có test tự động (`TC-UI-01`..`TC-UI-03`), dự kiến triển khai ở Bước 4 bằng `streamlit.testing.v1.AppTest`.
2. **Test `@pytest.mark.slow`:** Chưa chạy trên tập ảnh ShanghaiTech Part A thật do không lưu dataset trong repo; đã có guard integrity cho các file kết quả đánh giá đã lưu.
3. **CI/CD:** Chưa cấu hình GitHub Actions (dự kiến Bước 5).
