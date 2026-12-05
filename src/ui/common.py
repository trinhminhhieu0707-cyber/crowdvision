from __future__ import annotations

import json
import logging
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
except ModuleNotFoundError:
    streamlit_image_coordinates = None

from src.counting import load_zones
from src.ui.paths import OUTPUTS, ROOT, ZONE_CONFIG  # noqa: F401

LOG = logging.getLogger("crowdvision.app")


def save_upload(upload, directory: Path, filename: str = "input") -> Path:
    suffix = Path(upload.name).suffix.lower() or ".mp4"
    destination = directory / f"{filename}{suffix}"
    destination.write_bytes(upload.getvalue())
    return destination


def first_video_frame(upload) -> tuple[np.ndarray, int, int, float, int]:
    with tempfile.TemporaryDirectory(prefix="crowdvision_preview_") as temporary:
        path = save_upload(upload, Path(temporary))
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError("Không mở được video. Hãy chọn một tệp video hợp lệ.")
        try:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, frame = capture.read()
            if not ok or width <= 0 or height <= 0:
                raise ValueError("Video không có khung hình hợp lệ.")
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width, height, fps, frame_count
        finally:
            capture.release()


def present_error(error: Exception) -> None:
    LOG.exception("CrowdVision operation failed", exc_info=error)
    st.error(f"Không xử lý được đầu vào: {error}")


def draw_roi_preview(
    image_rgb: np.ndarray,
    zones: list[dict],
    pending: list[list[float]],
    *,
    line_orientation: str | None = None,
    line_pos: int | None = None,
) -> np.ndarray:
    """Render counting line, configured ROI polygons (color, label, vertex count), and pending clicks."""
    image = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
    height, width = image.shape[:2]

    if line_orientation is not None and line_pos is not None:
        if line_orientation == "Dọc":
            cv2.line(image, (int(line_pos), 0), (int(line_pos), height - 1), (0, 0, 255), 3)
        else:
            cv2.line(image, (0, int(line_pos)), (width - 1, int(line_pos)), (0, 0, 255), 3)

    colors = [(0, 220, 255), (255, 170, 0), (255, 80, 180), (80, 230, 80), (200, 100, 255)]
    for index, zone in enumerate(zones):
        polygon = np.asarray(
            [(round(x * (width - 1)), round(y * (height - 1))) for x, y in zone["polygon"]],
            np.int32,
        )
        color = colors[index % len(colors)]
        cv2.polylines(image, [polygon], True, color, 2, cv2.LINE_AA)
        x, y = int(polygon[:, 0].min()), int(polygon[:, 1].min())
        label = f"{zone['name']} ({len(zone['polygon'])}d)"
        cv2.putText(image, label, (x, max(24, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)

    if pending:
        points = np.asarray(
            [(round(x * (width - 1)), round(y * (height - 1))) for x, y in pending],
            np.int32,
        )
        for x, y in points:
            cv2.circle(image, (int(x), int(y)), 5, (0, 255, 0), -1)
        if len(points) > 2:
            cv2.polylines(image, [points], True, (0, 255, 0), 2, cv2.LINE_AA)
        elif len(points) == 2:
            cv2.polylines(image, [points], False, (0, 255, 0), 2, cv2.LINE_AA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def configure_sidebar() -> tuple[str, float, float, int, str, str]:
    st.sidebar.title("CrowdVision")
    st.session_state.setdefault("navigation_page", "Giám sát")
    page = st.sidebar.radio(
        "Mục chức năng",
        ["Giám sát", "Báo cáo"],
        key="navigation_page",
    )
    st.sidebar.divider()
    weights = str(ROOT / "yolo11s.pt")
    with st.sidebar.expander("Nâng cao", expanded=False):
        confidence = st.slider(
            "Ngưỡng tin cậy (Confidence)",
            0.05,
            0.95,
            0.35,
            0.05,
            key="adv_confidence",
            help="Ngưỡng điểm tin cậy tối thiểu để giữ một phát hiện người. Tăng nếu có nhiều ô nhiễu; giảm nếu bỏ sót người.",
        )
        iou = st.slider(
            "Ngưỡng IoU (NMS)",
            0.10,
            0.70,
            0.45,
            0.05,
            key="adv_iou",
            help="Ngưỡng chồng lấn để gộp các khung trùng nhau (giới hạn tối đa 0.70 nhằm tránh tạo nhiều ô trùng cho một người).",
        )
        image_size = st.select_slider(
            "Kích thước ảnh suy luận",
            options=[320, 480, 640, 800, 960],
            value=640,
            key="adv_image_size",
            help="Kích thước cạnh đầu vào cho YOLO11s. Giá trị lớn hơn nhận người nhỏ tốt hơn nhưng chạy chậm hơn.",
        )
        devices = ["CPU"] + (["GPU 0"] if torch.cuda.is_available() else [])
        selected_device = st.selectbox(
            "Thiết bị xử lý",
            devices,
            key="adv_device",
            help="Chọn CPU hoặc GPU CUDA (nếu có) để chạy YOLO11s + ByteTrack.",
        )
        st.caption("Trọng số mặc định: yolo11s.pt")
    device = "cpu" if selected_device == "CPU" else "0"
    st.sidebar.caption("Phạm vi: camera cố định, mật độ thưa đến vừa (YOLO11s + ByteTrack).")
    return page, confidence, iou, image_size, device, weights


def record_run_report(module: str, input_name: str, metrics: dict) -> None:
    reports = st.session_state.setdefault("run_reports", [])
    reports.insert(
        0,
        {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "module": module,
            "input": input_name,
            "metrics": metrics,
        },
    )


def load_zones_from_dict(config: dict):
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(config, handle)
    try:
        return load_zones(temporary)
    finally:
        temporary.unlink(missing_ok=True)
