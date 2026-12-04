from __future__ import annotations

import streamlit as st


def _open_page(page: str) -> None:
    st.session_state["navigation_page"] = page


def _feature_card(column, eyebrow: str, title: str, description: str, page: str, key: str, color: str) -> None:
    with column:
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="border-radius:12px;padding:15px 16px 12px;background:rgba(12,18,36,0.85);border:1px solid #1c2442;min-height:126px">
                  <div style="font-size:11px;letter-spacing:1.3px;text-transform:uppercase;color:#e0a15a;font-weight:750">{eyebrow}</div>
                  <div style="font-size:21px;font-weight:750;color:#f3ece0;margin-top:8px">{title}</div>
                  <div style="font-size:13px;color:#c6d0e4;line-height:1.45;margin-top:6px">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button("Mở chức năng", key=key, on_click=_open_page, args=(page,), width="stretch")


def page_dashboard() -> None:
    st.markdown(
        """
        <div style="padding:30px 34px;border-radius:18px;background:#0c1224;border:1px solid #1c2442;color:#e9edf7;margin-bottom:20px">
          <div style="font-size:12px;letter-spacing:2px;text-transform:uppercase;color:#8ab4ff;font-weight:700">AI people counting & crowd analysis</div>
          <div style="font-size:38px;font-weight:800;line-height:1.15;margin-top:10px;color:#f3ece0;font-family:'Cormorant Garamond',Georgia,serif">CrowdVision</div>
          <div style="font-size:16px;color:#c6d0e4;max-width:760px;margin-top:10px">Phân tích con người bằng hai hướng AI độc lập: YOLO + ByteTrack cho detection/tracking, CSRNet cho mật độ đám đông.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    reports = st.session_state.get("run_reports", [])
    st.metric("Lượt phân tích phiên này", str(len(reports)))

    st.markdown("### Chọn chức năng")
    st.caption("Mở từ các thẻ bên dưới hoặc chuyển trang bằng menu ở thanh bên.")
    features = [
        (
            "IMAGE ANALYSIS",
            "Phân tích ảnh",
            "Đếm từng người bằng YOLO, ước lượng mật độ CSRNet, hoặc bật cả hai để đối chiếu và so với số thật.",
            "Phân tích ảnh",
            "#2563eb",
        ),
        (
            "VIDEO MONITORING",
            "Giám sát video",
            "Phát hiện, theo dõi ByteTrack, đếm vượt vạch, giám sát vùng ROI hoặc lấy mẫu mật độ CSRNet theo từng chế độ.",
            "Giám sát video",
            "#0891b2",
        ),
        (
            "REPORTS",
            "Báo cáo & đánh giá",
            "Xem tổng hợp và tải xuống báo cáo từ các lượt phân tích ảnh và video trong phiên làm việc.",
            "Báo cáo & đánh giá",
            "#475569",
        ),
    ]
    columns = st.columns(3)
    for column, (eyebrow, title, description, page, color) in zip(columns, features):
        key = "open_" + page.lower().replace(" ", "_").replace("&", "and")
        _feature_card(column, eyebrow, title, description, page, key, color)

    if not reports:
        st.markdown("### Hai nhóm AI")
        left, right = st.columns(2)
        left.info("**People Counting:** YOLO phát hiện người; ByteTrack giữ ID và hỗ trợ line crossing.")
        right.info("**Crowd Density:** CSRNet ước lượng count và phân bố mật độ; không tạo box hay tracking ID.")

