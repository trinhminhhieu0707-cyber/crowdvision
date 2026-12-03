# BUG-005: Lỗi tương phản thấp / chữ trắng trên nền sáng khi chạy ở Dark Mode

- **ID:** BUG-005
- **Phân loại:** UI / Accessibility Bug (Theme & Contrast)
- **Tiêu đề:** `app.py` ép nền vùng chính sang màu sáng bằng CSS trong khi thiếu `.streamlit/config.toml`, khiến chữ trắng của chế độ tối hệ thống gần như không đọc được trên nền sáng.
- **Môi trường:**
  - Module liên quan: `app.py` (khối `<style>`), `src/ui/dashboard.py` (style inline card/banner), `.streamlit/config.toml` (trước khi sửa chưa tồn tại)
  - Trình duyệt / Hệ điều hành: Máy người dùng bật Dark Mode (`http://localhost:8501`)
- **Bước tái hiện:**
  1. Bật chế độ tối (Dark Mode) của trình duyệt / hệ điều hành.
  2. Chạy `streamlit run app.py` trước commit `e30ba29`.
  3. Mở trang **Tracking & Line Crossing** (hoặc các trang nội dung chính).
- **Kết quả mong đợi (Expected):**
  - Toàn bộ chữ, nhãn radio, tiêu đề và khung nội dung có độ tương phản tối thiểu `>= 4.5:1` (WCAG AA) và hiển thị nhất quán trên nền tối hoặc sáng đã cấu hình.
- **Kết quả thực tế (Actual):**
  - Streamlit áp dụng màu chữ sáng (trắng) theo Dark Mode hệ thống, trong khi CSS cứng của `app.py` ép `[data-testid="stAppViewContainer"]` sang nền sáng (`#f7f9ff` → `#f3f6fb`), làm tiêu đề `"Tracking & Line Crossing"`, nhãn radio `"Tracking IDs"` / `"Line Crossing IN/OUT"` và nhãn upload bị tiệp màu trắng trên nền trắng, gần như không đọc được.
- **Severity:** Medium
- **Priority:** High
- **Bằng chứng:**
  - Ảnh chụp trước khi sửa: [bug-005-before.png](./bug-005-before.png)
  - Ảnh chụp sau khi sửa: [screenshot-dashboard.png](../../media/screenshot-dashboard.png), [screenshot-yolo-detection.png](../../media/screenshot-yolo-detection.png), [screenshot-crowd-density.png](../../media/screenshot-crowd-density.png)
- **Nguyên nhân gốc (Root Cause):**
  - Dự án thiếu tệp cấu hình `.streamlit/config.toml` cố định `[theme]`, đồng thời `app.py` và `src/ui/dashboard.py` dùng CSS ép màu nền sáng và gradient mà không đồng bộ màu chữ với theme tối mặc định của máy.
- **Cách khắc phục & Kiểm chứng:**
  - Thêm `.streamlit/config.toml` với `[theme] base="dark"` và `enableStaticServing = true`, thay CSS `app.py` và `src/ui/dashboard.py` sang bảng màu tối phẳng "bầu trời đêm" (không dùng gradient), độ tương phản các cặp màu chính đạt `8.31:1 – 17.17:1` (`>= 4.5:1`).
- **Trạng thái:** Fixed (commit `e30ba29`).
