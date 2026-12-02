# Bug Reports & Known Limitations

Thư mục này phân loại tách biệt hai nhóm vấn đề đã được xác minh bằng chứng trong dự án:

1. **Code / Design Defects (`BUG-*`):** Lỗi phần mềm hoặc giới hạn trong giả định thiết kế khiến kết quả đầu ra sai lệch so với bài toán nghiệp vụ thực tế (ví dụ: vạch đếm cố định theo tọa độ ảnh trên video camera di chuyển).
2. **Known Model Limitations (`LIM-*`):** Giới hạn bản chất của kiến trúc mô hình AI (ví dụ: Object Detector như YOLO11s suy giảm mạnh khi người quá nhỏ và bị che khuất trong đám đông dày), không phải lỗi lập trình trong code Python. Việc tách riêng `LIM-*` giúp tránh cố gắng "vá code" sai chỗ, đồng thời lý giải vì sao kiến trúc CrowdVision tách biệt hai nhánh YOLO và CSRNet.

## Danh mục hiện có

| Mã | Loại | Tiêu đề | Mức độ (Severity) | Trạng thái | Tệp chi tiết |
|---|---|---|---|---|---|
| `BUG-001` | Design / Scope Limitation | Vạch đếm vượt ranh giới cố định theo pixel sai ý nghĩa trên camera di chuyển hoặc video cắt cảnh | High | Open (Accepted Limitation) | [BUG-001-fixed-line-moving-camera.md](./BUG-001-fixed-line-moving-camera.md) |
| `LIM-001` | Known Model Limitation | YOLO11s (kể cả tiled 320px) đếm thiếu nặng trên ảnh đám đông mật độ dày (ShanghaiTech Part A) | Medium (đã có CSRNet thay thế) | Documented / Mitigated by Architecture | [LIM-001-yolo-dense-crowd-underestimation.md](./LIM-001-yolo-dense-crowd-underestimation.md) |
