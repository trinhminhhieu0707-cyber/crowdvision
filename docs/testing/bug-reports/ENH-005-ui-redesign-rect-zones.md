# ENH-005: Rút gọn giao diện Streamlit còn 2 mục và hỗ trợ vẽ vùng hình chữ nhật 2 lần bấm

- **ID:** ENH-005
- **Phân loại:** Enhancement / UX Redesign
- **Mức độ (Severity):** Low (Priority: Medium)
- **Trạng thái:** **Done** (`fd6e87a`, `7d3a0e0`, `7192ea7`, `521ab48`, `eabb85e`)
- **Nội dung đã triển khai:**
  - Rút gọn sidebar còn 2 mục: **Giám sát** (mặc định) và **Báo cáo**; bỏ trang Dashboard và Phân tích ảnh khỏi UI (giữ nguyên toàn bộ code/test lõi và nghiên cứu CSRNet).
  - Đưa Confidence, IoU (`max = 0.70`), Image size, Thiết bị vào expander **Nâng cao** kèm help text tiếng Việt.
  - Tổ chức trang **Giám sát** theo stepper 4 bước `① Video → ② Khu vực → ③ Chạy → ④ Kết quả`.
  - Bố cục 2 cột ở bước ② (`1/3` điều khiển trái + `2/3` khung xem trước sticky `position: sticky; top: 1rem; max-height: 75vh` bên phải, màn hình hẹp tự xếp chồng xem trước lên trên).
  - Hỗ trợ vẽ vùng **Hình chữ nhật (2 lần bấm)** làm mặc định bên cạnh **Đa giác**, danh sách vùng dạng thẻ có nút **Sửa / Xóa** và **Xóa tất cả vùng**; bỏ hoàn toàn nhập/xuất JSON khỏi UI, vùng chỉ lưu trong `st.session_state` và khởi tạo rỗng mỗi phiên/khi đổi video.
  - Tách logic hình học/validation thành hàm thuần trong `src/ui/zone_helpers.py` (`100%` coverage) kèm test `tests/test_ui_zone_helpers.py`.
