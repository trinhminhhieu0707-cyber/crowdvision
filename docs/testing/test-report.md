# Test Report — CrowdVision (Baseline sau Bước 1–2)

- **Ngày thực thi:** 2026-12-02
- **Môi trường:** Windows 11, Python 3.12.9 (`.venv`), `pytest 8.4.2`, `pytest-cov 6.3.0`
- **Phạm vi chạy thật:** Toàn bộ bộ test tự động hiện có (`tests/` — 11 tệp, 35 hàm test, dùng fake/stub, chưa bao gồm các test dự kiến viết ở Bước 3 và Bước 4).

---

## 1. Tóm tắt kết quả thực thi

Lệnh đã chạy:

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=src --cov-report=term-missing
```

- **Tổng số test thu thập được:** 35
- **Pass:** 35 (`100%`)
- **Fail:** 0
- **Skip:** 0
- **Thời gian chạy:** `1.09s`
- **Ghi chú stderr:** FFmpeg/OpenCV in thông báo `[mov,mp4,m4a,3gp,3g2,mj2 @ ...] moov atom not found` trên Windows khi `test_open_video_rejects_non_video_file` thử mở tệp MP4 hỏng giả lập.

### Tình trạng các phần chưa thực thi ở thời điểm báo cáo
- **Test mở rộng (Bước 3):** Chưa thực thi (23 test case trong `test-cases.md` ở trạng thái `Chưa chạy`: `line_x`, `zones.json` edge cases, `CSRNetCounter`, `analysis.py`, CLI scripts, metric regression, `hypothesis` property-based tests).
- **Test giao diện Streamlit (Bước 4):** Chưa thực thi (3 test case UI `TC-UI-01`..`TC-UI-03` ở trạng thái `Chưa chạy`).

---

## 2. Kết quả Code Coverage thật theo module (`src/`)

Số liệu trích xuất nguyên văn từ lần chạy `pytest --cov=src --cov-report=term-missing`:

```text
Name                               Stmts   Miss  Cover   Missing
----------------------------------------------------------------
src\__init__.py                        0      0   100%
src\counting\__init__.py               3      0   100%
src\counting\flow_video.py            68      7    90%   45, 49, 51, 55, 101-103
src\counting\line_counter.py          71      4    94%   36, 39, 41, 105
src\counting\zone_monitor.py         141     16    89%   42, 50, 53-63, 101, 103, 106
src\crowd_counting\__init__.py         4      0   100%
src\crowd_counting\analysis.py        80      4    95%   20, 36, 55, 67
src\crowd_counting\csrnet.py          74     52    30%   14-23, 30-38, 41, 55-77, 82-90, 93-95
src\crowd_counting\video.py           68      2    97%   23, 35
src\detection\__init__.py              3      0   100%
src\detection\detector.py            104     27    74%   37-49, 52-70, 91, 111-115, 135
src\detection\video_processor.py      43      0   100%
src\tracking\__init__.py               2      0   100%
src\tracking\tracker.py              101     47    53%   55-76, 80, 99, 130-134, 146-175, 222-225
src\ui\__init__.py                     0      0   100%
src\ui\common.py                      95     95     0%   1-134
src\ui\crowd_density.py               61     61     0%   1-81
src\ui\dashboard.py                   26     26     0%   1-62
src\ui\image_analysis.py              46     46     0%   1-64
src\ui\model_comparison.py            43     43     0%   1-53
src\ui\paths.py                        4      4     0%   1-5
src\ui\reports.py                     41     41     0%   1-76
src\ui\tracking.py                    71     71     0%   1-90
src\ui\video_analysis.py              34     34     0%   1-44
src\ui\zone_monitoring.py            153    153     0%   1-190
src\video_io.py                       43      3    93%   39, 42, 59
----------------------------------------------------------------
TOTAL                               1379    736    47%
```

### Nhận xét nhanh về độ bao phủ hiện tại
- **Nhóm core counting & video I/O** đạt mức khá cao (`89% – 100%`), phần còn thiếu chủ yếu là các nhánh validation đầu vào và đường dọc `line_x`.
- **`src/crowd_counting/csrnet.py` (`30%`) và `src/tracking/tracker.py` (`53%`)** mới có độ phủ thấp vì chưa có test cho luồng nạp checkpoint/weights giả lập, validate tham số khởi tạo và `process_tracking_video`.
- **`src/ui/*` (`0%`)** kéo tổng coverage xuống `47%` do chưa có bộ kiểm thử `AppTest` (sẽ triển khai ở Bước 4).

---

## 3. Danh sách Bug / Hạn chế đang mở

| Mã | Loại | Tóm tắt | Mức độ | Trạng thái |
|---|---|---|---|---|
| [BUG-001](./bug-reports/BUG-001-fixed-line-moving-camera.md) | Design / Scope Limitation | Vạch đếm cố định theo tọa độ pixel (`line_x`/`line_y`) sai ý nghĩa khi camera di chuyển hoặc video có cắt cảnh (`phase7b_linecrosser_review.md`). | High | Open (Accepted Limitation) |
| [LIM-001](./bug-reports/LIM-001-yolo-dense-crowd-underestimation.md) | Known Model Limitation | YOLO11s (tiled 320px) đếm thiếu nặng trên ShanghaiTech Part A test: MAE `408.49`, bias `-408.49` (so với CSRNet MAE `66.94`, bias `-19.68`). | Medium | Documented / Mitigated by Architecture |

---

## 4. Rủi ro còn lại tại thời điểm hiện tại
1. **Chưa có kiểm thử tự động cho tầng giao diện (`src/ui/`) và 8 CLI scripts (`scripts/`):** Mọi thay đổi ở UI hoặc tham số dòng lệnh hiện chỉ phát hiện lỗi khi chạy tay.
2. **Chưa có kiểm thử hồi quy metrics và kiểm thử bất biến (`hypothesis`):** Rủi ro sửa logic tính toán hoặc thay đổi pipeline làm lệch chỉ số đánh giá mà không có cảnh báo tự động.
3. **Chưa có CI pipeline:** Chưa tự động chạy test trên môi trường Linux (Python 3.11 / 3.12) mỗi khi commit/PR.
