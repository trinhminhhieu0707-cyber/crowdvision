from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.counting import process_zone_video
from src.counting.flow_video import process_flow_video
from src.crowd_counting.video import analyze_video_density
from src.detection import process_video
from src.tracking import PersonTracker, process_tracking_video
from src.ui.common import (
    ROOT,
    ZONE_CONFIG,
    draw_roi_preview,
    first_video_frame,
    get_csrnet,
    get_detector,
    load_zones_from_dict,
    present_error,
    record_run_report,
    save_upload,
    streamlit_image_coordinates,
)

VIDEO_MODES = [
    "Chỉ phát hiện",
    "Theo dõi (ByteTrack)",
    "Đếm vượt vạch",
    "Giám sát vùng",
    "Mật độ CSRNet (lấy mẫu)",
]


def _render_detection_mode(
    upload,
    signature: tuple[object, ...],
    device: str,
    weights: str,
    confidence: float,
    iou: float,
    image_size: int,
) -> None:
    if st.button("Phát hiện người trong video", type="primary", key="run_video_detection"):
        try:
            with st.spinner("Đang xử lý video. Thời gian phụ thuộc độ dài video và thiết bị..."):
                detector = get_detector(weights, confidence, iou, image_size, device)
                with tempfile.TemporaryDirectory(prefix="crowdvision_detection_") as temporary:
                    folder = Path(temporary)
                    source = save_upload(upload, folder)
                    destination = folder / "people_detected.mp4"
                    summary = process_video(detector, source, destination)
                    result = {
                        "signature": signature,
                        "mode": "Chỉ phát hiện",
                        "video": destination.read_bytes(),
                        "frames": summary.processed_frames,
                        "fps": summary.average_processing_fps,
                        "source_fps": summary.source_fps,
                    }
                    st.session_state["video_result"] = result
                    record_run_report(
                        "Video Detection / YOLO",
                        upload.name,
                        {
                            "frames": result["frames"],
                            "processing_fps": round(result["fps"], 2),
                            "source_fps": round(result["source_fps"], 2),
                        },
                    )
        except (ValueError, OSError, RuntimeError) as error:
            present_error(error)

    result = st.session_state.get("video_result")
    if result and result.get("signature") == signature:
        st.video(result["video"])
        a, b, c = st.columns(3)
        a.metric("Frames", result["frames"])
        b.metric("Processing FPS", f"{result['fps']:.1f}")
        c.metric("Source FPS", f"{result['source_fps']:.1f}")
        st.download_button("Tải video kết quả", result["video"], "people_detected.mp4", "video/mp4")


def _render_tracking_mode(
    upload,
    signature: tuple[object, ...],
    device: str,
    weights: str,
    confidence: float,
    iou: float,
    image_size: int,
) -> None:
    if st.button("Chạy tracking", type="primary", key="run_video_tracking"):
        try:
            tracker = PersonTracker(weights, confidence, iou, image_size, device)
            with st.spinner("Đang tracking video..."):
                with tempfile.TemporaryDirectory(prefix="crowdvision_tracking_") as temporary:
                    folder = Path(temporary)
                    source = save_upload(upload, folder)
                    destination = folder / "tracking_result.mp4"
                    summary = process_tracking_video(tracker, source, destination)
                    result = {
                        "signature": signature,
                        "mode": "Theo dõi (ByteTrack)",
                        "video": destination.read_bytes(),
                        "frames": summary.processed_frames,
                        "fps": summary.average_processing_fps,
                    }
                    st.session_state["video_result"] = result
                    record_run_report(
                        "Tracking",
                        upload.name,
                        {
                            "frames": result["frames"],
                            "processing_fps": round(result["fps"], 2),
                        },
                    )
        except (ValueError, OSError, RuntimeError) as error:
            present_error(error)

    result = st.session_state.get("video_result")
    if result and result.get("signature") == signature:
        st.video(result["video"])
        a, b = st.columns(2)
        a.metric("Frames", result["frames"])
        b.metric("Processing FPS", f"{result['fps']:.1f}")
        st.download_button("Tải video kết quả", result["video"], "tracking_result.mp4", "video/mp4")


def _render_line_crossing_mode(
    upload,
    signature: tuple[object, ...],
    device: str,
    weights: str,
    confidence: float,
    iou: float,
    image_size: int,
) -> None:
    try:
        preview, width, height, _fps, _frames = first_video_frame(upload)
    except (ValueError, OSError) as error:
        st.error(str(error))
        return

    orientation = st.radio("Hướng đường đếm", ["Dọc", "Ngang"], horizontal=True, key="line_orientation")
    line_x, line_y = None, None
    preview_bgr = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
    if orientation == "Dọc":
        line_x = st.slider("Vị trí line theo X", 0, width - 1, width // 2, key="line_x_slider")
        cv2.line(preview_bgr, (line_x, 0), (line_x, height - 1), (0, 0, 255), 3)
    else:
        line_y = st.slider("Vị trí line theo Y", 0, height - 1, height // 2, key="line_y_slider")
        cv2.line(preview_bgr, (0, line_y), (width - 1, line_y), (0, 0, 255), 3)
    st.image(cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB), caption="Xem trước vị trí line", width="stretch")

    compare_truth = st.checkbox("Tôi có ground truth IN/OUT để đối chiếu", key="line_compare_truth")
    if compare_truth:
        truth_in_col, truth_out_col = st.columns(2)
        truth_in = int(truth_in_col.number_input("Ground truth IN", min_value=0, step=1, key="line_truth_in"))
        truth_out = int(truth_out_col.number_input("Ground truth OUT", min_value=0, step=1, key="line_truth_out"))
    else:
        truth_in = truth_out = None

    if st.button("Chạy đếm vượt vạch", type="primary", key="run_line_crossing"):
        try:
            tracker = PersonTracker(weights, confidence, iou, image_size, device)
            with st.spinner("Đang tracking và đếm lượt vượt vạch..."):
                with tempfile.TemporaryDirectory(prefix="crowdvision_flow_") as temporary:
                    folder = Path(temporary)
                    source = save_upload(upload, folder)
                    destination = folder / "line_crossing_result.mp4"
                    summary = process_flow_video(tracker, source, destination, line_y=line_y, line_x=line_x)
                    result = {
                        "signature": signature,
                        "mode": "Đếm vượt vạch",
                        "video": destination.read_bytes(),
                        "frames": summary.processed_frames,
                        "fps": summary.average_processing_fps,
                        "in": summary.counts.entered,
                        "out": summary.counts.exited,
                        "total": summary.counts.total,
                    }
                    st.session_state["video_result"] = result
                    metrics: dict[str, object] = {
                        "frames": result["frames"],
                        "processing_fps": round(result["fps"], 2),
                        "IN": result["in"],
                        "OUT": result["out"],
                        "total_crossings": result["total"],
                        "line_orientation": orientation,
                        "line_position_px": line_x if line_x is not None else line_y,
                    }
                    if truth_in is not None and truth_out is not None:
                        metrics.update(
                            {
                                "ground_truth_IN": truth_in,
                                "ground_truth_OUT": truth_out,
                                "IN_absolute_error": abs(result["in"] - truth_in),
                                "OUT_absolute_error": abs(result["out"] - truth_out),
                                "total_absolute_error": abs(result["total"] - truth_in - truth_out),
                            }
                        )
                    record_run_report("Line Crossing", upload.name, metrics)
        except (ValueError, OSError, RuntimeError) as error:
            present_error(error)

    result = st.session_state.get("video_result")
    if result and result.get("signature") == signature:
        st.video(result["video"])
        cols = st.columns(3)
        cols[0].metric("IN", result["in"])
        cols[1].metric("OUT", result["out"])
        cols[2].metric("TOTAL lượt crossing", result["total"])
        st.download_button("Tải video kết quả", result["video"], "line_crossing_result.mp4", "video/mp4")


def _render_zone_monitoring_mode(
    upload,
    signature: tuple[object, ...],
    device: str,
    weights: str,
    confidence: float,
    iou: float,
    image_size: int,
) -> None:
    st.caption("Mỗi Track ID chỉ thuộc tối đa một ROI trong mỗi frame. Occupancy theo vùng không phải tổng người qua video.")
    config_path = ZONE_CONFIG
    if "zone_config" not in st.session_state:
        path = config_path if config_path.is_file() else ROOT / "configs" / "zones.example.json"
        st.session_state["zone_config"] = json.loads(path.read_text(encoding="utf-8"))
    config = st.session_state["zone_config"]
    zones = config.get("zones", [])

    try:
        preview, width, height, _fps, frame_count = first_video_frame(upload)
        st.caption(f"Video: {width}×{height} | {frame_count} frames")
    except (ValueError, OSError) as error:
        st.error(str(error))
        return

    zone_options = [str(zone["name"]) for zone in zones] if zones else []
    selected = st.selectbox("Vùng đang chỉnh sửa", ["+ Thêm vùng mới", *zone_options], key="zone_editor_select")
    existing = next((zone for zone in zones if zone["name"] == selected), None)
    if st.session_state.get("active_zone_editor") != selected:
        st.session_state["active_zone_editor"] = selected
        st.session_state["roi_pending_points"] = [list(point) for point in existing["polygon"]] if existing else []
        st.session_state["roi_draft_name"] = existing["name"] if existing else ""
        st.session_state["roi_draft_capacity"] = int(existing["capacity"]) if existing else 10

    name_col, capacity_col = st.columns(2)
    name_col.text_input("Tên vùng", key="roi_draft_name")
    capacity_col.number_input("Sức chứa tối đa", min_value=1, step=1, key="roi_draft_capacity")

    image = draw_roi_preview(preview, zones, st.session_state["roi_pending_points"])
    preview_width = min(width, 900)
    preview_height = max(1, round(height * preview_width / width))
    clickable_image = cv2.resize(image, (preview_width, preview_height))
    if streamlit_image_coordinates is None:
        st.warning(
            "Thiếu gói streamlit-image-coordinates. Cài bằng `pip install -r requirements.txt` để bấm chọn đỉnh; "
            "bạn vẫn có thể sửa JSON ROI bên dưới."
        )
        config_text = st.text_area("ROI configuration JSON", json.dumps(config, indent=2), height=240, key="zone_json_fallback")
        if st.button("Áp dụng JSON ROI"):
            try:
                edited_config = json.loads(config_text)
                load_zones_from_dict(edited_config)
                st.session_state["zone_config"] = edited_config
                st.success("Đã áp dụng cấu hình ROI.")
                st.rerun()
            except (ValueError, TypeError, KeyError) as error:
                st.error(f"Cấu hình ROI chưa hợp lệ: {error}")
    else:
        click = streamlit_image_coordinates(
            clickable_image,
            width=preview_width,
            key=f"roi_canvas_{upload.name}_{upload.size}",
            cursor="crosshair",
        )
        if click and click.get("unix_time") != st.session_state.get("roi_last_click"):
            x = float(click["x"]) / max(preview_width - 1, 1)
            y = float(click["y"]) / max(preview_height - 1, 1)
            st.session_state["roi_pending_points"].append(
                [round(float(np.clip(x, 0, 1)), 6), round(float(np.clip(y, 0, 1)), 6)]
            )
            st.session_state["roi_last_click"] = click.get("unix_time")
            st.rerun()
        st.caption("Bấm lần lượt các đỉnh polygon trên ảnh. Với zone hiện có, các điểm đã lưu được nạp để chỉnh sửa; dùng nút xóa điểm nếu muốn vẽ lại.")

    points = st.session_state["roi_pending_points"]
    st.write(f"Số đỉnh đang có: {len(points)}")
    undo_col, clear_col, save_poly_col = st.columns([1, 1, 1.15], vertical_alignment="bottom")
    if undo_col.button("Hoàn tác điểm cuối", disabled=not points):
        points.pop()
        st.rerun()
    if clear_col.button("Xóa các điểm để vẽ lại", disabled=not points):
        st.session_state["roi_pending_points"] = []
        st.rerun()
    if save_poly_col.button("Lưu polygon vào cấu hình", type="primary"):
        name = st.session_state["roi_draft_name"].strip()
        capacity = int(st.session_state["roi_draft_capacity"])
        if not name or len(points) < 3:
            st.error("Nhập tên vùng và tạo polygon có ít nhất 3 đỉnh.")
        elif any(zone["name"].casefold() == name.casefold() and zone["name"] != selected for zone in zones):
            st.error("Tên vùng này đã tồn tại.")
        else:
            zone_data = {"name": name, "capacity": capacity, "polygon": [list(point) for point in points]}
            if existing:
                zones[zones.index(existing)] = zone_data
            else:
                zones.append(zone_data)
            config["zones"] = zones
            st.session_state["zone_config"] = config
            st.session_state["active_zone_editor"] = None
            st.success(f"Đã cập nhật polygon {name}. Nhấn 'Lưu file cấu hình' để ghi xuống máy.")
            st.rerun()

    delete_col, persist_col, download_col = st.columns([1, 1, 1.2], vertical_alignment="bottom")
    if existing and delete_col.button("Xóa vùng đang chọn"):
        config["zones"] = [zone for zone in zones if zone["name"] != selected]
        st.session_state["zone_config"] = config
        st.session_state["active_zone_editor"] = None
        st.rerun()
    if persist_col.button("Lưu file cấu hình"):
        try:
            parsed = load_zones_from_dict(config)
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            st.success(f"Đã lưu {len(parsed)} vùng vào configs/zones.json.")
        except (ValueError, TypeError, KeyError) as error:
            st.error(f"Cấu hình ROI chưa hợp lệ: {error}")
    download_col.download_button("Tải cấu hình ROI JSON", json.dumps(config, indent=2), "zones.json", "application/json", width="stretch")

    st.subheader("Xem trước các ROI")
    st.image(draw_roi_preview(preview, zones, st.session_state["roi_pending_points"]), width="stretch")

    if zones and st.button("Chạy Zone Monitoring", type="primary", key="run_zone_monitoring"):
        try:
            parsed = load_zones_from_dict(config)
            tracker = PersonTracker(weights, confidence, iou, image_size, device)
            with st.spinner("Đang tracking và tính occupancy theo vùng..."):
                with tempfile.TemporaryDirectory(prefix="crowdvision_zones_") as temporary:
                    folder = Path(temporary)
                    source = save_upload(upload, folder)
                    destination = folder / "zone_monitoring.mp4"
                    summary = process_zone_video(tracker, source, destination, parsed)
                    st.session_state["video_result"] = {
                        "signature": signature,
                        "mode": "Giám sát vùng",
                        "video": destination.read_bytes(),
                        "occupancy": summary.csv_path.read_bytes(),
                        "alerts": summary.alerts_path.read_bytes(),
                        "frames": summary.processed_frames,
                        "fps": summary.average_processing_fps,
                        "final": summary.final_occupancy,
                    }
                    occupancy = pd.read_csv(pd.io.common.BytesIO(summary.csv_path.read_bytes()))
                    zone_summary = occupancy.groupby("zone").agg(
                        peak_occupancy=("occupancy", "max"),
                        capacity=("capacity", "last"),
                        peak_occupancy_rate_percent=("occupancy_rate_percent", "max"),
                    ).to_dict(orient="index")
                    record_run_report(
                        "Zone Monitoring",
                        upload.name,
                        {
                            "frames": summary.processed_frames,
                            "processing_fps": round(summary.average_processing_fps, 2),
                            "peak_by_zone": zone_summary,
                            "capacity_alert_events": len(pd.read_csv(pd.io.common.BytesIO(summary.alerts_path.read_bytes()))),
                        },
                    )
        except (ValueError, OSError, RuntimeError) as error:
            present_error(error)

    result = st.session_state.get("video_result")
    if result and result.get("signature") == signature:
        st.subheader("Kết quả giám sát")
        occupancy = pd.read_csv(pd.io.common.BytesIO(result["occupancy"]))
        alerts = pd.read_csv(pd.io.common.BytesIO(result["alerts"]))
        summary_cols = st.columns(max(1, len(zones)))
        latest = occupancy.sort_values("frame").groupby("zone", as_index=False).tail(1)
        for column, (_, row) in zip(summary_cols, latest.iterrows()):
            with column:
                st.metric(str(row["zone"]), f"{int(row['occupancy'])}/{int(row['capacity'])}", f"{row['occupancy_rate_percent']:.0f}%")
                st.caption(str(row["status"]).replace("_", " ").title())
        st.video(result["video"])
        if not occupancy.empty:
            chart = occupancy.pivot_table(index="timestamp_seconds", columns="zone", values="occupancy", aggfunc="last")
            st.line_chart(chart)
            st.dataframe(latest[["zone", "occupancy", "capacity", "occupancy_rate_percent", "status"]], hide_index=True, width="stretch")
        if alerts.empty:
            st.success("Không có vùng nào vượt sức chứa trong video.")
        else:
            st.warning("Có cảnh báo vượt sức chứa.")
            st.dataframe(alerts, hide_index=True, width="stretch")
        a, b, c = st.columns(3)
        a.download_button("Tải video kết quả", result["video"], "zone_monitoring.mp4", "video/mp4")
        b.download_button("Tải occupancy CSV", result["occupancy"], "zone_monitoring_occupancy.csv", "text/csv")
        c.download_button("Tải alerts CSV", result["alerts"], "zone_monitoring_alerts.csv", "text/csv")


def _render_csrnet_video_mode(
    upload,
    signature: tuple[object, ...],
    device: str,
) -> None:
    st.caption("CSRNet ước lượng count và phân bố density theo frame lấy mẫu; không tracking ID hoặc đếm IN/OUT.")
    sample_every = st.slider("Phân tích mỗi N frame", 1, 60, 15, key="csrnet_sample_every")
    checkpoint = ROOT / "models" / "csrnet" / "PartAmodel_best.pth.tar"
    if st.button("Phân tích density video", type="primary", key="run_csrnet_video"):
        try:
            counter = get_csrnet(str(checkpoint), device)
            with st.spinner("CSRNet đang phân tích các frame đã chọn..."):
                with tempfile.TemporaryDirectory(prefix="crowdvision_density_") as temporary:
                    folder = Path(temporary)
                    source = save_upload(upload, folder)
                    output_dir = folder / "density_output"
                    summary = analyze_video_density(source, output_dir, counter, sample_every=sample_every)
                    result = {
                        "signature": signature,
                        "mode": "Mật độ CSRNet (lấy mẫu)",
                        "video": Path(summary["video"]).read_bytes(),
                        "trend": Path(summary["trend_chart"]).read_bytes(),
                        "csv": Path(summary["counts_csv"]).read_bytes(),
                        "frames": summary["frames"],
                        "sampled": summary["sampled_frames"],
                    }
                    st.session_state["video_result"] = result
                    record_run_report(
                        "Crowd Density / Video",
                        upload.name,
                        {
                            "frames": result["frames"],
                            "sampled_frames": result["sampled"],
                            "sample_every": sample_every,
                        },
                    )
        except (ValueError, OSError, RuntimeError) as error:
            present_error(error)

    result = st.session_state.get("video_result")
    if result and result.get("signature") == signature:
        st.video(result["video"])
        st.image(result["trend"], caption="Estimated count over time", width="stretch")
        st.caption(f"Đã xử lý {result['sampled']} frame mẫu trên tổng {result['frames']} frame.")
        st.download_button("Tải CSV density", result["csv"], "density_counts.csv", "text/csv")
        st.download_button("Tải video density", result["video"], "density_video.mp4", "video/mp4")


def page_video_analysis(device: str, weights: str, confidence: float, iou: float, image_size: int) -> None:
    st.title("Giám sát video")
    st.caption("Chọn một chế độ để chạy trên video — mỗi chế độ chạy tracker riêng.")
    st.info("Lưu ý (ENH-003): Hiện mỗi chế độ chạy một lượt xử lý riêng, chưa gộp một lượt và chưa hỗ trợ chạy nhiều chế độ cùng lúc.")

    upload = st.file_uploader("Tải video lên", type=["mp4", "mov", "avi", "mkv"], key="video_monitoring_upload")
    mode = st.radio("Chế độ phân tích", VIDEO_MODES, horizontal=True, key="video_mode")

    if upload is None:
        st.session_state.pop("video_result", None)
        st.info("Chọn một video để bắt đầu.")
        return

    signature = (upload.name, getattr(upload, "size", None), mode)
    if st.session_state.get("video_result", {}).get("signature") != signature:
        st.session_state.pop("video_result", None)

    if mode == "Chỉ phát hiện":
        _render_detection_mode(upload, signature, device, weights, confidence, iou, image_size)
    elif mode == "Theo dõi (ByteTrack)":
        _render_tracking_mode(upload, signature, device, weights, confidence, iou, image_size)
    elif mode == "Đếm vượt vạch":
        _render_line_crossing_mode(upload, signature, device, weights, confidence, iou, image_size)
    elif mode == "Giám sát vùng":
        _render_zone_monitoring_mode(upload, signature, device, weights, confidence, iou, image_size)
    else:
        _render_csrnet_video_mode(upload, signature, device)
