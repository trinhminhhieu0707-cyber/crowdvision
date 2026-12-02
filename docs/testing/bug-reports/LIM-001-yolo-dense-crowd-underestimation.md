# LIM-001: YOLO11s đếm thiếu nghiêm trọng trên ảnh đám đông mật độ dày

- **ID:** LIM-001
- **Phân loại:** Known Model Limitation *(giới hạn bản chất của mô hình Object Detection, không phải lỗi code Python)*
- **Tiêu đề:** Mô hình YOLO11s (kể cả khi bật chế độ cắt ô `detect_tiled` 320×320) có sai số đếm thiếu rất lớn (bias âm) trên ảnh đám đông dày đặc.
- **Môi trường:**
  - Module liên quan: `src/detection/detector.py`, `scripts/evaluate_frame_models.py`
  - Tập dữ liệu đánh giá: ShanghaiTech `part_A` `test` (182 ảnh, ground truth là số điểm đầu người trong `GT_*.mat`)
  - Tham số YOLO: `yolo11s.pt`, `confidence=0.25`, `iou=0.45`, `image_size=640`, `tile_size=320`, `tile_overlap=0.25`
  - Tham số CSRNet: `models/csrnet/PartAmodel_best.pth.tar`
- **Bước tái hiện:**
  1. Chạy đánh giá đối chiếu bằng `scripts/evaluate_frame_models.py` trên tập ShanghaiTech Part A test với `--yolo-tile-size 320 --yolo-tile-overlap 0.25 --confidence 0.25`.
  2. Đọc số liệu tổng hợp tại `outputs/frame_evaluation_tiled/frame_metrics.json` và ảnh đối chiếu tại `outputs/frame_evaluation_tiled/comparison_examples/`.
- **Kết quả mong đợi (Expected):**
  - Sai số đếm người trên khung hình nằm ở mức chấp nhận được cho bài toán ước lượng mật độ đám đông.
- **Kết quả thực tế (Actual):**
  - Trên 182 ảnh ShanghaiTech Part A test, YOLO11s (tiled 320) đạt:
    - **MAE:** `408.49` | **RMSE:** `542.54` | **Signed Bias:** `-408.49` (đếm thiếu trung bình ~408.5 người/ảnh).
  - Sai số tăng vọt theo mật độ đám đông:
    - Nhóm `<200` người (43 ảnh, GT TB = `144.65`): YOLO MAE = `114.86`, bias = `-114.86`.
    - Nhóm `200-499` người (93 ảnh, GT TB = `323.66`): YOLO MAE = `299.69`, bias = `-299.69`.
    - Nhóm `500-999` người (27 ảnh, GT TB = `678.56`): YOLO MAE = `649.26`, bias = `-649.26`.
    - Nhóm `>=1000` người (19 ảnh, GT TB = `1280.47`): YOLO MAE = `1263.47`, bias = `-1263.47`.
  - Trong khi đó, trên cùng 182 ảnh, **CSRNet** đạt **MAE:** `66.94`, **RMSE:** `107.15`, **Bias:** `-19.68`.
- **Nguyên nhân kỹ thuật:**
  - Ảnh đám đông mật độ cao có kích thước người rất nhỏ (chỉ vài pixel ở vùng xa) và chồng lấp/che khuất lẫn nhau (heavy occlusion). Mô hình COCO YOLO11s dựa trên bounding-box bị mất đặc trưng và bị NMS loại bỏ các hộp chồng chéo, dẫn tới đếm thiếu có hệ thống (negative bias).
- **Severity:** Medium *(có tác động lớn nếu dùng sai mô hình cho đám đông dày, nhưng đã được xử lý về mặt kiến trúc)*
- **Priority:** Low *(không sửa trong code YOLO; sử dụng CSRNet cho kịch bản crowd density)*
- **Bằng chứng:**
  - `outputs/frame_evaluation_tiled/frame_metrics.json`
  - `outputs/frame_evaluation_tiled/metrics_by_density.csv`
  - `outputs/frame_evaluation_tiled/comparison_examples/IMG_117_comparison.jpg`, `IMG_150_comparison.jpg`, `IMG_165_comparison.jpg`, `IMG_36_comparison.jpg`, `IMG_8_comparison.jpg`, `IMG_90_comparison.jpg`
  - `outputs/csrnet/metrics.json`
- **Trạng thái:** Documented — Mitigated by Architecture (giữ YOLO + ByteTrack cho mật độ thấp/trung bình cần tracking; dùng CSRNet độc lập cho đám đông dày).

