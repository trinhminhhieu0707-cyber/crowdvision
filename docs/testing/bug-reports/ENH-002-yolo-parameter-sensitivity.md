# ENH-002: Độ nhạy tham số Confidence / IoU của YOLO trên giao diện và đề xuất cải thiện UX

- **ID:** ENH-002
- **Phân loại:** Enhancement / Usability (không phải lỗi code)
- **Mức độ (Severity):** Low
- **Trạng thái:** **Mitigated** (`7d3a0e0`) — *đã đưa tham số vào expander "Nâng cao", thêm help text tiếng Việt và giới hạn IoU tối đa `0.70`; phần hiệu chuẩn mặc định trên nhiều ảnh và xác định lại tổ hợp 74 ô vẫn mở.*
- **Môi trường thử nghiệm:** Trang Image Analysis (YOLO11s, CPU), ảnh `CrossWalk_(5465840138).jpg`, số người đếm bằng mắt: **24**

---

## Số liệu đo thực tế

### 1. Thay đổi Confidence (giữ `IoU = 0.45`)

| Confidence | Số phát hiện |
|---:|---:|
| `0.05` | 24 |
| `0.15` | 20 |
| `0.25` | 17 |
| `0.35` | 17 |
| `0.5` | 13 |
| `0.7` | 8 |
| `0.9` | 1 |

### 2. Thay đổi IoU (giữ `Confidence = 0.35`)

| IoU | Số phát hiện |
|---:|---:|
| `0.1` | 14 |
| `0.3` | 17 |
| `0.45` | 17 |
| `0.7` | 19 |
| `0.9` | 23 |

### 3. Tổ hợp tạo ra 74 ô
- **Cặp tham số `(Confidence, IoU)` tạo ra `74` ô:** *chưa xác định chính xác, cần chạy lại để ghi nhận*.

---

## Quan sát & Giới hạn
- **Quan sát:**
  - Số đếm **đơn điệu giảm** theo Confidence và **đơn điệu tăng** theo IoU.
  - Confidence nhạy hơn IoU (`1–24` so với `14–23`).
  - IoU quá thấp làm mất người đứng sát nhau; IoU quá cao tạo nhiều ô trùng cho một người nên "số người" thực chất là số ô.
  - Tổ hợp Confidence thấp + IoU cao cho kết quả cực đoan (`74`).
- **Giới hạn:** Mới thử trên một ảnh; số người thật tự đếm bằng mắt.

## Đề xuất cải thiện
1. Thêm help text giải thích ý nghĩa cho thanh trượt Confidence và IoU.
2. Giới hạn IoU tối đa `0.7` trên giao diện.
3. Đưa các tham số kỹ thuật (Confidence, IoU, Image size, Thiết bị, Weights) vào mục `"Nâng cao"`.
4. Đổi nhãn hiển thị thành số phát hiện ước lượng.
5. Hiệu chuẩn giá trị mặc định trên nhiều ảnh trước khi đổi mặc định hiện tại.

## Bằng chứng
- [docs/testing/bug-reports/evidence/enh-002-conf-0.9.png](./evidence/enh-002-conf-0.9.png)
- [docs/testing/bug-reports/evidence/enh-002-iou-0.9.png](./evidence/enh-002-iou-0.9.png)

