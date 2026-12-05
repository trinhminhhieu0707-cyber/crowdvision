from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.pipeline import process_monitoring_video
from src.tracking import PersonTracker
from src.video_transcode import ensure_browser_playable
from src.ui.common import (
    ROOT,
    ZONE_CONFIG,
    draw_roi_preview,
    first_video_frame,
    load_zones_from_dict,
    present_error,
    record_run_report,
    save_upload,
    streamlit_image_coordinates,
)


def _render_zone_editor(upload, preview: np.ndarray, width: int, height: int) -> tuple[dict, list[dict]]:
    config_path = ZONE_CONFIG
    if "zone_config" not in st.session_state:
        path = config_path if config_path.is_file() else ROOT / "configs" / "zones.example.json"
        st.session_state["zone_config"] = json.loads(path.read_text(encoding="utf-8"))
    config = st.session_state["zone_config"]
    zones = config.get("zones", [])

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
        config_text = st.text_area("ROI configuration JSON", json.dumps(config, indent=2), height=220, key="zone_json_fallback")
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
        st.caption("Bấm lần lượt các đỉnh polygon trên ảnh. Với zone hiện có, các điểm đã lưu được nạp để chỉnh sửa.")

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
    download_col.download_button(
        "Tải cấu hình ROI JSON",
        json.dumps(config, indent=2),
        "zones.json",
        "application/json",
        width="stretch",
    )

    st.image(draw_roi_preview(preview, zones, st.session_state["roi_pending_points"]), caption="Xem trước các ROI", width="stretch")
    return config, zones


def _sync_ground_truth_to_report(result: dict, truth_in: int, truth_out: int) -> None:
    report_timestamp = result.get("report_timestamp")
    for report in st.session_state.get("run_reports", []):
        if report.get("module") == "Video Monitoring" and report.get("timestamp") == report_timestamp:
            report["metrics"].update(
                {
                    "ground_truth_IN": truth_in,
                    "ground_truth_OUT": truth_out,
                    "IN_absolute_error": abs(int(result["in"]) - truth_in),
                    "OUT_absolute_error": abs(int(result["out"]) - truth_out),
                    "total_absolute_error": abs(int(result["total"]) - truth_in - truth_out),
                }
            )
            break


def page_video_analysis(device: str, weights: str, confidence: float, iou: float, image_size: int) -> None:
    st.title("Giám sát video")
    st.caption(
        "Pipeline một lượt tại điểm cố định: YOLO11s -> ByteTrack -> đếm vượt vạch IN/OUT -> giám sát vùng ROI & cảnh báo."
    )

    # Bước 1: Tải video
    upload = st.file_uploader("1. Tải video lên", type=["mp4", "mov", "avi", "mkv"], key="video_monitoring_upload")
    if upload is None:
        st.session_state.pop("video_result", None)
        st.info("Chọn một video camera cố định để bắt đầu.")
        return

    signature = (upload.name, getattr(upload, "size", None))
    if st.session_state.get("video_result", {}).get("signature") != signature:
        st.session_state.pop("video_result", None)

    try:
        preview, width, height, fps, frame_count = first_video_frame(upload)
    except (ValueError, OSError) as error:
        st.error(str(error))
        return

    duration_seconds = frame_count / fps if fps > 0 else 0.0
    st.caption(f"Video: {width}×{height} | {frame_count} frames | {fps:.1f} FPS (~{duration_seconds:.1f}s)")

    # Bước 2: Đặt vạch và vùng (tùy chọn)
    st.subheader("2. Đặt vạch đếm & vùng giám sát")
    enable_line = st.checkbox("Đếm vượt vạch (IN/OUT)", value=True, key="video_enable_line")
    orientation: str | None = None
    line_x: int | None = None
    line_y: int | None = None

    if enable_line:
        orientation = st.radio("Hướng đường đếm", ["Dọc", "Ngang"], horizontal=True, key="line_orientation")
        preview_bgr = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
        if orientation == "Dọc":
            line_x = st.slider("Vị trí line theo X", 0, width - 1, width // 2, key="line_x_slider")
            cv2.line(preview_bgr, (line_x, 0), (line_x, height - 1), (0, 0, 255), 3)
        else:
            line_y = st.slider("Vị trí line theo Y", 0, height - 1, height // 2, key="line_y_slider")
            cv2.line(preview_bgr, (0, line_y), (width - 1, line_y), (0, 0, 255), 3)
        st.image(cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB), caption="Xem trước vị trí line", width="stretch")

    t1, t2 = st.columns(2)
    start_second = float(t1.number_input("Bắt đầu từ (giây)", min_value=0.0, step=0.5, value=0.0, key="video_start_second"))
    end_second_raw = float(
        t2.number_input("Kết thúc ở (giây, 0 = hết video)", min_value=0.0, step=0.5, value=0.0, key="video_end_second")
    )
    end_second = end_second_raw if end_second_raw > 0 else None

    with st.expander("Giám sát vùng ROI & cảnh báo sức chứa (tùy chọn)", expanded=False):
        enable_zones = st.checkbox("Bật giám sát vùng ROI", value=False, key="video_enable_zones")
        near_full_ratio = float(st.slider("Ngưỡng near-full (%)", 10, 100, 80, key="zone_near_full_pct")) / 100.0
        config, zones = _render_zone_editor(upload, preview, width, height)

    # Bước 3: Chạy một nút kèm thanh tiến trình
    st.subheader("3. Chạy giám sát một lượt")
    if st.button("Chạy giám sát video", type="primary", key="run_video_monitoring"):
        if not enable_line and not enable_zones:
            st.warning("Hãy bật ít nhất Đếm vượt vạch hoặc Giám sát vùng ROI.")
        else:
            try:
                parsed_zones = load_zones_from_dict(config) if enable_zones else None
                tracker = PersonTracker(weights, confidence, iou, image_size, device)
                progress_bar = st.progress(0.0)
                status_text = st.empty()

                def _on_progress(done: int, total: int) -> None:
                    progress_bar.progress(min(1.0, done / max(total, 1)))
                    status_text.caption(f"Đang xử lý: {done}/{total} khung hình...")

                with st.spinner("Đang chạy pipeline một lượt..."):
                    with tempfile.TemporaryDirectory(prefix="crowdvision_monitor_") as temporary:
                        folder = Path(temporary)
                        source = save_upload(upload, folder)
                        destination = folder / "video_monitoring.mp4"
                        summary = process_monitoring_video(
                            tracker,
                            source,
                            destination,
                            line_y=line_y if enable_line else None,
                            line_x=line_x if enable_line else None,
                            zones=parsed_zones,
                            near_full_ratio=near_full_ratio,
                            start_second=start_second,
                            end_second=end_second,
                            progress_callback=_on_progress,
                        )
                        status_text.success(
                            f"Hoàn tất {summary.processed_frames} khung hình ({summary.average_processing_fps:.1f} FPS)."
                        )

                        zones_csv_bytes = summary.zone_csv_path.read_bytes() if summary.zone_csv_path else None
                        alerts_csv_bytes = summary.zone_alerts_path.read_bytes() if summary.zone_alerts_path else None

                        metrics: dict[str, object] = {
                            "frames": summary.processed_frames,
                            "processing_fps": round(summary.average_processing_fps, 2),
                            "line_enabled": enable_line,
                            "zones_enabled": enable_zones,
                        }
                        if enable_line:
                            metrics.update(
                                {
                                    "IN": summary.counts.entered,
                                    "OUT": summary.counts.exited,
                                    "total_crossings": summary.counts.total,
                                    "line_orientation": orientation,
                                    "line_position_px": line_x if line_x is not None else line_y,
                                }
                            )
                        if enable_zones and zones_csv_bytes is not None and alerts_csv_bytes is not None:
                            occupancy_df = pd.read_csv(pd.io.common.BytesIO(zones_csv_bytes))
                            alerts_df = pd.read_csv(pd.io.common.BytesIO(alerts_csv_bytes))
                            zone_summary = (
                                occupancy_df.groupby("zone")
                                .agg(
                                    peak_occupancy=("occupancy", "max"),
                                    capacity=("capacity", "last"),
                                    peak_occupancy_rate_percent=("occupancy_rate_percent", "max"),
                                )
                                .to_dict(orient="index")
                            )
                            metrics.update(
                                {
                                    "peak_by_zone": zone_summary,
                                    "capacity_alert_events": len(alerts_df),
                                }
                            )

                        record_run_report("Video Monitoring", upload.name, metrics)
                        latest_ts = st.session_state["run_reports"][0]["timestamp"]

                        raw_bytes = destination.read_bytes()
                        playable_path = ensure_browser_playable(destination)
                        transcode_ok = playable_path != destination
                        playable_bytes = playable_path.read_bytes() if transcode_ok else raw_bytes

                        st.session_state["video_result"] = {
                            "signature": signature,
                            "report_timestamp": latest_ts,
                            "video": playable_bytes,
                            "raw_video": raw_bytes,
                            "transcode_ok": transcode_ok,
                            "frames": summary.processed_frames,
                            "fps": summary.average_processing_fps,
                            "source_fps": summary.source_fps,
                            "enable_line": enable_line,
                            "in": summary.counts.entered,
                            "out": summary.counts.exited,
                            "total": summary.counts.total,
                            "enable_zones": enable_zones,
                            "zones_csv": zones_csv_bytes,
                            "alerts_csv": alerts_csv_bytes,
                            "final_occupancy": summary.final_occupancy,
                        }
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
                present_error(error)

    # Bước 4: Kết quả
    result = st.session_state.get("video_result")
    if not (result and result.get("signature") == signature):
        return

    st.subheader("4. Kết quả giám sát")
    if not result.get("transcode_ok", True):
        st.warning("Không chuyển mã H.264 để phát trực tiếp trên trình duyệt được; bạn vẫn có thể tải video gốc bên dưới.")
    st.video(result["video"])
    st.caption(f"Đã xử lý {result['frames']} khung hình · {result['fps']:.1f} FPS (nguồn {result['source_fps']:.1f} FPS)")

    if result["enable_line"]:
        c1, c2, c3 = st.columns(3)
        c1.metric("IN", result["in"])
        c2.metric("OUT", result["out"])
        c3.metric("TOTAL lượt crossing", result["total"])

        with st.expander("Đối chiếu số thật IN/OUT (tùy chọn)"):
            compare_truth = st.checkbox("Tôi có ground truth IN/OUT để đối chiếu", key="line_compare_truth")
            if compare_truth:
                ti_col, to_col = st.columns(2)
                truth_in = int(ti_col.number_input("Ground truth IN", min_value=0, step=1, key="line_truth_in"))
                truth_out = int(to_col.number_input("Ground truth OUT", min_value=0, step=1, key="line_truth_out"))
                _sync_ground_truth_to_report(result, truth_in, truth_out)
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Metric": "IN",
                                "Predicted": result["in"],
                                "Ground truth": truth_in,
                                "Absolute error": abs(int(result["in"]) - truth_in),
                            },
                            {
                                "Metric": "OUT",
                                "Predicted": result["out"],
                                "Ground truth": truth_out,
                                "Absolute error": abs(int(result["out"]) - truth_out),
                            },
                            {
                                "Metric": "TOTAL",
                                "Predicted": result["total"],
                                "Ground truth": truth_in + truth_out,
                                "Absolute error": abs(int(result["total"]) - truth_in - truth_out),
                            },
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )

    if result["enable_zones"] and result["zones_csv"] is not None and result["alerts_csv"] is not None:
        occupancy = pd.read_csv(pd.io.common.BytesIO(result["zones_csv"]))
        alerts = pd.read_csv(pd.io.common.BytesIO(result["alerts_csv"]))
        if not occupancy.empty:
            latest = occupancy.sort_values("frame").groupby("zone", as_index=False).tail(1)
            summary_cols = st.columns(max(1, len(latest)))
            for column, (_, row) in zip(summary_cols, latest.iterrows()):
                with column:
                    st.metric(
                        str(row["zone"]),
                        f"{int(row['occupancy'])}/{int(row['capacity'])}",
                        f"{row['occupancy_rate_percent']:.0f}%",
                    )
                    st.caption(str(row["status"]).replace("_", " ").title())
            chart = occupancy.pivot_table(index="timestamp_seconds", columns="zone", values="occupancy", aggfunc="last")
            st.line_chart(chart)
            st.dataframe(latest[["zone", "occupancy", "capacity", "occupancy_rate_percent", "status"]], hide_index=True, width="stretch")

        if alerts.empty:
            st.success("Không có vùng nào vượt sức chứa trong video.")
        else:
            st.warning("Có cảnh báo vượt sức chứa.")
            st.dataframe(alerts, hide_index=True, width="stretch")

        raw_download = result.get("raw_video", result["video"])
        d1, d2, d3 = st.columns(3)
        d1.download_button("Tải video gốc", raw_download, "video_monitoring.mp4", "video/mp4")
        d2.download_button("Tải CSV vùng (_zones.csv)", result["zones_csv"], "video_monitoring_zones.csv", "text/csv")
        d3.download_button("Tải CSV cảnh báo (_alerts.csv)", result["alerts_csv"], "video_monitoring_alerts.csv", "text/csv")
    else:
        raw_download = result.get("raw_video", result["video"])
        st.download_button("Tải video gốc", raw_download, "video_monitoring.mp4", "video/mp4")
