# Demo Media & Automated Screenshot Generator

Thư mục này chứa ảnh chụp thật và ảnh động minh họa giao diện Streamlit của CrowdVision, được tạo tự động bằng Playwright từ [make_demo.py](./make_demo.py).

## Yêu cầu trước khi chạy
1. Đặt ảnh đầu vào tại `datasets/images/crowd.jpg` (tệp này nằm trong `.gitignore`, không commit).
2. *(Tùy chọn)* Đặt checkpoint CSRNet tại `models/csrnet/PartAmodel_best.pth.tar` nếu muốn chụp thêm trang **Crowd Density**; nếu thiếu checkpoint này, script sẽ tự bỏ qua trang Crowd Density.
3. Cài đặt phụ thuộc riêng cho demo (tách biệt với `requirements.txt` chính):
   ```powershell
   pip install -r docs/media/requirements-demo.txt
   python -m playwright install chromium
   ```

## Cách chạy tạo `demo.gif` và `screenshot-*.png`
```powershell
python docs/media/make_demo.py
```

Script tự khởi chạy `streamlit run app.py` trên một cổng riêng, chụp từng trang ở độ phân giải `1280x720` vào thư mục tạm ngoài repo, ghép thành `docs/media/demo.gif` (chiều rộng `900px`, `2s/khung`, `< 5 MB`), lưu các ảnh tĩnh `docs/media/screenshot-*.png`, và tự tắt server Streamlit khi kết thúc.
