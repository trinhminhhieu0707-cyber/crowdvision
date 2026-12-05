# Bug Reports, Known Limitations & Enhancements

Thư mục này phân loại tách biệt ba nhóm vấn đề đã được xác minh bằng chứng trong dự án:

1. **Code Defects (`BUG-*`):** Lỗi lập trình hoặc bất nhất hành vi/tài liệu trong mã nguồn (`src/`, `scripts/`), kèm bài test tái hiện `@pytest.mark.xfail(strict=True)` trong `tests/test_bug_repros.py`.
2. **Known Limitations (`LIM-*`):** Giới hạn bản chất của mô hình AI hoặc giả định thiết kế của hệ thống, không phải lỗi lập trình Python. Việc tách riêng `LIM-*` giúp tránh cố gắng "vá code" sai chỗ và thể hiện rõ ranh giới sử dụng an toàn của hệ thống.
3. **Enhancements (`ENH-*`):** Đề xuất cải tiến tính năng hoặc đồng bộ UX giữa UI và CLI, không tính là lỗi.

## Danh mục hiện có

| Mã | Loại | Tiêu đề | Mức độ (Severity) | Trạng thái | Tệp chi tiết |
|---|---|---|---|---|---|
| `LIM-001` | Known Model Limitation | YOLO11s (kể cả tiled 320px) đếm thiếu nặng trên ảnh đám đông mật độ dày (ShanghaiTech Part A) | Medium (đã có CSRNet thay thế) | Documented / Mitigated by Architecture | [LIM-001-yolo-dense-crowd-underestimation.md](./LIM-001-yolo-dense-crowd-underestimation.md) |
| `LIM-002` | Design / Scope Limitation | Vạch đếm vượt ranh giới cố định theo pixel sai ý nghĩa trên camera di chuyển hoặc video cắt cảnh | High (nếu dùng sai ngữ cảnh) | Open (Accepted Design Limitation) | [LIM-002-fixed-line-moving-camera.md](./LIM-002-fixed-line-moving-camera.md) |
| `BUG-002` | Functional Bug | `load_zones` kiểm tra trùng tên zone phân biệt hoa/thường, bất nhất với UI và `configure_zones.py` | Medium | Fixed (`2795d3f`) | [BUG-002-zone-name-case-sensitivity.md](./BUG-002-zone-name-case-sensitivity.md) |
| `BUG-003` | Documentation Bug | Docstring `LineCounter.update()` và help text CLI thiếu mô tả đường đếm dọc (`line_x`) | Low | Fixed (`07406d2`) | [BUG-003-line-counter-vertical-docs-mismatch.md](./BUG-003-line-counter-vertical-docs-mismatch.md) |
| `BUG-004` | Functional Bug | `CSRNetCounter.predict_rgb()` trả về tổng đếm âm khi density map có giá trị âm | Low | Fixed (`b8f7509`) | [BUG-004-csrnet-unclamped-negative-count.md](./BUG-004-csrnet-unclamped-negative-count.md) |
| `BUG-005` | UI / Accessibility Bug | Chữ trắng trên nền sáng gần như không đọc được khi hệ thống bật Dark Mode (thiếu `.streamlit/config.toml`) | Medium | Fixed (`e30ba29`) | [BUG-005-low-contrast-dark-mode.md](./BUG-005-low-contrast-dark-mode.md) |
| `BUG-006` | Browser Compatibility Bug | Video kết quả ghi bằng `mp4v` không phát được trong trình duyệt (`st.video` khung đen `0:00`) | High | Fixed (`c573244`) | [BUG-006-video-not-playable-in-browser.md](./BUG-006-video-not-playable-in-browser.md) |
| `ENH-001` | Enhancement | Giao diện Streamlit Zone Monitoring chưa cho chỉnh `near_full_ratio` và alert debounce như CLI | Low (Priority) | Open (Backlog) | [ENH-001-ui-zone-thresholds.md](./ENH-001-ui-zone-thresholds.md) |
| `ENH-002` | Enhancement / Usability | Độ nhạy tham số Confidence/IoU của YOLO trên UI và đề xuất đưa vào mục Nâng cao, giới hạn IoU `<= 0.7` | Low | Mitigated (`7d3a0e0`) | [ENH-002-yolo-parameter-sensitivity.md](./ENH-002-yolo-parameter-sensitivity.md) |
| `ENH-003` | Enhancement | Gộp pipeline xử lý video một lượt (single-pass) cho giám sát cố định trên trang Giám sát video | Medium (Priority) | Mitigated / Done (`ed92c12`) | [ENH-003-single-pass-pipeline.md](./ENH-003-single-pass-pipeline.md) |
| `ENH-005` | Enhancement / UX Redesign | Rút gọn giao diện còn 2 mục, stepper 4 bước và vẽ vùng hình chữ nhật 2 lần bấm | Medium (Priority) | Done (`7d3a0e0`) | [ENH-005-ui-redesign-rect-zones.md](./ENH-005-ui-redesign-rect-zones.md) |
