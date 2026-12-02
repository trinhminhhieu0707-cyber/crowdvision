# BUG-004: `CSRNetCounter.predict_rgb()` trả về tổng đếm âm khi density map có giá trị âm

- **ID:** BUG-004
- **Phân loại:** Functional Bug (Output Boundary / Consistency)
- **Tiêu đề:** `CSRNetCounter.predict_rgb()` trả về `float(density.sum())` thô không kẹp ngưỡng không âm (`>= 0.0`), trong khi `analysis.py` và `video.py` đều kẹp các giá trị mật độ âm về `0.0`.
- **Môi trường:**
  - Module liên quan: `src/crowd_counting/csrnet.py` (dòng 40–41, 89–90), `src/crowd_counting/analysis.py` (dòng 26, 38, 58), `src/crowd_counting/video.py` (dòng 23)
  - Test tái hiện tự động: `tests/test_bug_repros.py::test_bug_004_csrnet_counter_clamps_negative_density_count` (`@pytest.mark.xfail(strict=True)`)
- **Bước tái hiện:**
  1. Tạo checkpoint `CSRNet` với trọng số `0` và `output_layer.bias = -1.0`.
  2. Khởi tạo `CSRNetCounter(checkpoint, device="cpu")` và gọi `predict_rgb(np.zeros((64, 64, 3), dtype=np.uint8))`.
- **Kết quả mong đợi (Expected):**
  - Số người ước lượng (`CrowdPrediction.count`) không âm (`>= 0.0`) và nhất quán với tổng các vùng mật độ dương trong `find_dense_regions()` / `_save_count_trend()`.
- **Kết quả thực tế (Actual):**
  - `prediction.count` trả về giá trị âm (`-64.0` với đầu vào `64x64`), vì `CSRNet.output_layer` không có ReLU và `predict_rgb()` dùng trực tiếp `float(density.sum())`.
- **Severity:** Low *(trên checkpoint đã huấn luyện tốt phần lớn pixel >= 0, nhưng có thể lệch nhẹ ở vùng nền hoặc cho số âm trên ảnh trống/checkpoint chưa chuẩn)*
- **Priority:** Low
- **Bằng chứng:**
  - `src/crowd_counting/csrnet.py`: `return CrowdPrediction(float(density.sum()), density, rgb.copy())`.
  - Test `test_bug_004_csrnet_counter_clamps_negative_density_count` trạng thái `XFAIL`.
- **Trạng thái:** Fixed (commit `b8f7509`, đã bỏ `xfail`, test `test_bug_004_csrnet_counter_clamps_negative_density_count` pass).

