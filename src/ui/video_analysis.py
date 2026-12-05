from __future__ import annotations

import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import streamlit as st

from src.pipeline import process_monitoring_video
from src.tracking import PersonTracker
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
from src.ui.zone_helpers import (
    add_or_update_zone,
    delete_zone,
    parse_manual_coordinates,
    pixel_to_normalized,
    rect_points_to_polygon,
)
from src.video_transcode import ensure_browser_playable


def _render_stepper(has_video: bool, has_area: bool, has_result: bool) -> None:
    steps = [
        ("① Video", "done" if has_video else "active"),
        ("② Khu vực", "done" if (has_video and has_area and has_result) else ("active" if has_video else "")),
        ("③ Chạy", "done" if has_result else ("active" if (has_video and has_area) else "")),
        ("④ Kết quả", "active" if has_result else ""),
    ]
    items_html = "".join(
        f'<div class="cv-step{" cv-step--" + state if state else ""}">{label}</div>' for label, state in steps
    )
    st.markdown(f'<div class="cv-stepper">{items_html}</div>', unsafe_allow_html=True)


def _ensure_zone_state() -> dict:
    if "zone_config" not in st.session_state:
        path = ZONE_CONFIG if ZONE_CONFIG.is_file() else ROOT / "configs" / "zones.example.json"
        if path.is_file():
            st.session_state["zone_config"] = json.loads(path.read_text(encoding="utf-8"))
        else:
            st.session_state["zone_config"] = {"zones": []}
    st.session_state.setdefault("roi_pending_points", [])
    st.session_state.setdefault("roi_rect_p1", None)
    st.session_state.setdefault("roi_draft_name", "")
    st.session_state.setdefault("roi_draft_capacity", 10)
    st.session_state.setdefault("editing_zone_name", None)
    return st.session_state["zone_config"]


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


def _render_zone_section(
    upload,
    preview: np.ndarray,
    width: int,
    height: int,
    line_orientation: str | None,
    line_pos: int | None,
) -> tuple[bool, float, dict, list[dict]]:
    config = _ensure_zone_state()
    zones: list[dict] = config.get("zones", [])

    enable_zones = st.checkbox("Bật giám sát vùng", value=False, key="video_enable_zones")
    near_full_ratio = float(st.slider("Ngưỡng gần đầy (%)", 10, 100, 80, key="zone_near_full_pct")) / 100.0
    draw_mode = st.radio(
        "Công cụ vẽ vùng",
        ["Hình chữ nhật (2 lần bấm)", "Đa giác"],
        horizontal=True,
        key="zone_draw_mode",
    )

    preview_img = draw_roi_preview(
        preview,
        zones,
        st.session_state["roi_pending_points"],
        line_orientation=line_orientation,
        line_pos=line_pos,
    )
    preview_width = min(width, 900)
    preview_height = max(1, round(height * preview_width / width))

    if streamlit_image_coordinates is None:
        st.image(preview_img, caption="Xem trước vạch đếm và các vùng giám sát", width="stretch")
        st.warning(
            "Thiếu gói `streamlit-image-coordinates` để bấm trực tiếp trên ảnh. "
            "Chạy ứng dụng bằng đúng Python của môi trường ảo: "
            "`.\\.venv\\Scripts\\python.exe -m streamlit run app.py`"
        )
        manual_text = st.text_area(
            "Nhập tay tọa độ chuẩn hóa (mỗi dòng `x, y` trong 0..1; 2 điểm cho hình chữ nhật hoặc >= 3 điểm cho đa giác)",
            height=96,
            key="zone_fallback_coords",
        )
        if st.button("Tạo vùng từ tọa độ", key="apply_manual_coords"):
            try:
                pts = parse_manual_coordinates(manual_text)
                if draw_mode.startswith("Hình chữ nhật") and len(pts) == 2:
                    st.session_state["roi_pending_points"] = rect_points_to_polygon(pts[0], pts[1], clamp=False)
                elif len(pts) >= 3:
                    st.session_state["roi_pending_points"] = pts
                else:
                    raise ValueError("Hình chữ nhật cần 2 điểm góc đối diện; đa giác cần ít nhất 3 điểm.")
                st.session_state["roi_rect_p1"] = None
                st.success(f"Đã tạo {len(st.session_state['roi_pending_points'])} đỉnh từ tọa độ.")
                st.rerun()
            except ValueError as error:
                st.error(str(error))
    else:
        import cv2

        clickable_image = cv2.resize(preview_img, (preview_width, preview_height))
        click = streamlit_image_coordinates(
            clickable_image,
            width=preview_width,
            key=f"roi_canvas_{upload.name}_{upload.size}",
            cursor="crosshair",
        )
        if click and click.get("unix_time") != st.session_state.get("roi_last_click"):
            st.session_state["roi_last_click"] = click.get("unix_time")
            pt = pixel_to_normalized(click["x"], click["y"], preview_width, preview_height, clamp=True)
            if draw_mode.startswith("Hình chữ nhật"):
                first_pt = st.session_state.get("roi_rect_p1")
                if first_pt is None:
                    st.session_state["roi_rect_p1"] = pt
                    st.session_state["roi_pending_points"] = [pt]
                    st.rerun()
                else:
                    try:
                        st.session_state["roi_pending_points"] = rect_points_to_polygon(first_pt, pt, clamp=True)
                        st.session_state["roi_rect_p1"] = None
                        st.rerun()
                    except ValueError as error:
                        st.session_state["roi_rect_p1"] = None
                        st.session_state["roi_pending_points"] = []
                        st.error(str(error))
            else:
                st.session_state["roi_rect_p1"] = None
                st.session_state["roi_pending_points"].append(pt)
                st.rerun()

        if st.session_state.get("roi_rect_p1") is not None:
            st.info("Đã chọn góc 1/2 — bấm góc đối diện trên ảnh để hoàn thành hình chữ nhật.")
        elif draw_mode.startswith("Hình chữ nhật"):
            st.caption("Bấm 2 góc đối diện trên ảnh để vẽ nhanh vùng hình chữ nhật.")
        else:
            st.caption("Bấm lần lượt các đỉnh trên ảnh (tối thiểu 3 đỉnh) để vẽ vùng đa giác.")

    # Form nhỏ thêm/cập nhật vùng (áp dụng draft chờ trước khi khởi tạo widget)
    pending_draft = st.session_state.pop("roi_pending_draft", None)
    if pending_draft is not None:
        st.session_state["roi_draft_name"] = pending_draft[0]
        st.session_state["roi_draft_capacity"] = pending_draft[1]
    pending = st.session_state["roi_pending_points"]
    editing_name = st.session_state.get("editing_zone_name")
    c_name, c_cap, c_btn, c_clr = st.columns([2, 1, 1.2, 1], vertical_alignment="bottom")
    c_name.text_input("Tên vùng", key="roi_draft_name")
    c_cap.number_input("Sức chứa", min_value=1, step=1, key="roi_draft_capacity")
    btn_label = "Cập nhật vùng" if editing_name else "Thêm vùng"
    if c_btn.button(btn_label, type="primary", key="add_or_save_zone"):
        try:
            updated = add_or_update_zone(
                zones,
                st.session_state["roi_draft_name"],
                int(st.session_state["roi_draft_capacity"]),
                pending,
                edit_name=editing_name,
            )
            config["zones"] = updated
            st.session_state["zone_config"] = config
            st.session_state["roi_pending_points"] = []
            st.session_state["roi_rect_p1"] = None
            st.session_state["roi_pending_draft"] = ("", 10)
            st.session_state["editing_zone_name"] = None
            st.rerun()
        except ValueError as error:
            st.error(str(error))
    if c_clr.button("Xóa điểm vẽ", disabled=not pending, key="clear_pending_points"):
        st.session_state["roi_pending_points"] = []
        st.session_state["roi_rect_p1"] = None
        st.session_state["editing_zone_name"] = None
        st.rerun()

    # Danh sách vùng đã thêm dạng thẻ có nút Sửa / Xóa
    if zones:
        st.markdown("**Danh sách vùng đã thêm**")
        for idx, zone in enumerate(zones):
            card_col, edit_col, del_col = st.columns([5, 1, 1], vertical_alignment="center")
            card_col.markdown(
                f'<div class="cv-zone-card">'
                f'<div class="cv-zone-card-title">{zone["name"]}</div>'
                f'<div class="cv-zone-card-meta">Sức chứa: {zone["capacity"]} · {len(zone["polygon"])} đỉnh</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            if edit_col.button("Sửa", key=f"edit_zone_{idx}"):
                st.session_state["editing_zone_name"] = zone["name"]
                st.session_state["roi_pending_draft"] = (zone["name"], int(zone["capacity"]))
                st.session_state["roi_pending_points"] = [list(pt) for pt in zone["polygon"]]
                st.session_state["roi_rect_p1"] = None
                st.rerun()
            if del_col.button("Xóa", key=f"del_zone_{idx}"):
                config["zones"] = delete_zone(zones, str(zone["name"]))
                st.session_state["zone_config"] = config
                if st.session_state.get("editing_zone_name") == zone["name"]:
                    st.session_state["editing_zone_name"] = None
                    st.session_state["roi_pending_points"] = []
                st.rerun()

    # Gom nhập/xuất JSON vào expander nâng cao với đúng 2 nút
    with st.expander("Nâng cao: nhập/xuất cấu hình (JSON)", expanded=False):
        st.download_button(
            "Tải cấu hình về",
            json.dumps(config, ensure_ascii=False, indent=2),
            "zones.json",
            "application/json",
            key="download_zones_json",
        )
        json_file = st.file_uploader("Chọn tệp JSON cấu hình", type=["json"], key="zone_json_import_file")
        json_text = st.text_area("Hoặc dán nội dung JSON cấu hình", value="", height=120, key="zone_json_import_text")
        if st.button("Nạp cấu hình", key="import_zones_json"):
            try:
                raw_text = json_file.getvalue().decode("utf-8") if json_file is not None else json_text
                if not raw_text.strip():
                    raise ValueError("Chưa chọn tệp JSON hoặc nhập nội dung JSON.")
                edited_config = json.loads(raw_text)
                load_zones_from_dict(edited_config)
                st.session_state["zone_config"] = edited_config
                st.session_state["roi_pending_points"] = []
                st.session_state["roi_rect_p1"] = None
                st.session_state["editing_zone_name"] = None
                st.success(f"Đã nạp {len(edited_config['zones'])} vùng hợp lệ.")
                st.rerun()
            except (ValueError, TypeError, KeyError, UnicodeDecodeError) as error:
                st.error(f"Cấu hình ROI chưa hợp lệ: {error}")

    return enable_zones, near_full_ratio, config, zones


def page_video_analysis(device: str, weights: str, confidence: float, iou: float, image_size: int) -> None:
    st.title("Giám sát lưu lượng và sức chứa")
    st.caption("Pipeline một lượt cho camera cố định: YOLO11s -> ByteTrack -> đếm vượt vạch VÀO/RA -> giám sát vùng & cảnh báo.")

    upload = st.session_state.get("video_monitoring_upload")
    # Bước 1: Video
    st.subheader("① Video")
    upload = st.file_uploader("Tải video cần giám sát", type=["mp4", "mov", "avi", "mkv"], key="video_monitoring_upload")

    if upload is None:
        st.session_state.pop("video_result", None)
        _render_stepper(has_video=False, has_area=False, has_result=False)
        st.info("② Khu vực: Tải video ở bước ① để đặt vạch đếm và vùng giám sát.")
        st.info("③ Chạy: Hoàn tất bước ① và ② để bắt đầu giám sát một lượt.")
        st.info("④ Kết quả: Kết quả video, KPI VÀO/RA và cảnh báo vùng sẽ hiển thị tại đây.")
        return

    signature = (upload.name, getattr(upload, "size", None))
    if st.session_state.get("video_result", {}).get("signature") != signature:
        st.session_state.pop("video_result", None)

    try:
        preview, width, height, fps, frame_count = first_video_frame(upload)
    except (ValueError, OSError) as error:
        _render_stepper(has_video=False, has_area=False, has_result=False)
        st.error(str(error))
        return

    duration_seconds = frame_count / fps if fps > 0 else 0.0
    st.caption(f"Tệp: {upload.name} · {width}×{height} · {frame_count} khung hình · {fps:.1f} FPS (~{duration_seconds:.1f}s)")

    # Bước 2: Khu vực
    st.subheader("② Khu vực")
    st.markdown("**(a) Vạch đếm vượt ranh giới**")
    enable_line = st.checkbox("Bật đếm vượt vạch (VÀO / RA)", value=True, key="line_enabled")
    orientation: str | None = None
    line_x: int | None = None
    line_y: int | None = None
    if enable_line:
        orientation = st.radio("Hướng đường đếm", ["Ngang", "Dọc"], horizontal=True, key="line_orientation")
        if orientation == "Dọc":
            line_x = st.slider("Vị trí vạch theo X (pixel)", 0, width - 1, width // 2, key="line_x_slider")
        else:
            line_y = st.slider("Vị trí vạch theo Y (pixel)", 0, height - 1, height // 2, key="line_y_slider")
        st.caption("Quy ước hướng: xuống / phải = VÀO · lên / trái = RA")

    t1, t2 = st.columns(2)
    start_second = float(t1.number_input("Bắt đầu từ (giây)", min_value=0.0, step=0.5, value=0.0, key="video_start_second"))
    end_second_raw = float(
        t2.number_input("Kết thúc ở (giây, 0 = hết video)", min_value=0.0, step=0.5, value=0.0, key="video_end_second")
    )
    end_second = end_second_raw if end_second_raw > 0 else None

    st.markdown("**(b) Vùng giám sát**")
    enable_zones, near_full_ratio, config, zones = _render_zone_section(
        upload,
        preview,
        width,
        height,
        line_orientation=orientation if enable_line else None,
        line_pos=(line_x if orientation == "Dọc" else line_y) if enable_line else None,
    )

    has_area = bool(enable_line or (enable_zones and zones))
    has_result = bool(st.session_state.get("video_result") and st.session_state["video_result"].get("signature") == signature)
    _render_stepper(has_video=True, has_area=has_area, has_result=has_result)

    # Bước 3: Chạy
    st.subheader("③ Chạy")
    if not has_area:
        st.info("Hãy bật ít nhất Đếm vượt vạch hoặc Giám sát vùng (có tối thiểu 1 vùng) ở bước ②.")
    if st.button("Chạy giám sát", type="primary", key="run_video_monitoring"):
        if not enable_line and not enable_zones:
            st.warning("Hãy bật ít nhất Đếm vượt vạch hoặc Giám sát vùng ở bước ②.")
        else:
            try:
                parsed_zones = load_zones_from_dict(config) if enable_zones else None
                tracker = PersonTracker(weights, confidence, iou, image_size, device)
                progress_bar = st.progress(0.0)
                status_text = st.empty()

                def _on_progress(done: int, total: int) -> None:
                    progress_bar.progress(min(1.0, done / max(total, 1)))
                    status_text.caption(f"Đang xử lý: {done}/{total} khung hình...")

                run_started = perf_counter()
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
                        elapsed_wall = perf_counter() - run_started
                        status_text.success(
                            f"Hoàn tất {summary.processed_frames} khung hình trong {elapsed_wall:.2f}s "
                            f"({summary.average_processing_fps:.1f} FPS)."
                        )

                        zones_csv_bytes = summary.zone_csv_path.read_bytes() if summary.zone_csv_path else None
                        alerts_csv_bytes = summary.zone_alerts_path.read_bytes() if summary.zone_alerts_path else None

                        peak_occupancy = 0
                        alert_events = 0
                        metrics: dict[str, object] = {
                            "frames": summary.processed_frames,
                            "processing_seconds": round(elapsed_wall, 2),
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
                            peak_occupancy = int(occupancy_df["occupancy"].max()) if not occupancy_df.empty else 0
                            alert_events = len(alerts_df)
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
                                    "capacity_alert_events": alert_events,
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
                            "elapsed_wall": elapsed_wall,
                            "fps": summary.average_processing_fps,
                            "source_fps": summary.source_fps,
                            "enable_line": enable_line,
                            "in": summary.counts.entered,
                            "out": summary.counts.exited,
                            "net": summary.counts.net,
                            "total": summary.counts.total,
                            "enable_zones": enable_zones,
                            "peak_occupancy": peak_occupancy,
                            "alert_events": alert_events,
                            "zones_csv": zones_csv_bytes,
                            "alerts_csv": alerts_csv_bytes,
                        }
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
                present_error(error)

    # Bước 4: Kết quả
    st.subheader("④ Kết quả")
    result = st.session_state.get("video_result")
    if not (result and result.get("signature") == signature):
        st.info("Bấm nút Chạy giám sát ở bước ③ để xem KPI, video kết quả và báo cáo vùng.")
        return

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("VÀO", result["in"] if result["enable_line"] else "—")
    k2.metric("RA", result["out"] if result["enable_line"] else "—")
    k3.metric("Ròng", result["net"] if result["enable_line"] else "—")
    k4.metric("Đỉnh vùng", result["peak_occupancy"] if result["enable_zones"] else "—")
    k5.metric("Cảnh báo", result["alert_events"] if result["enable_zones"] else "—")

    if not result.get("transcode_ok", True):
        st.warning("Không chuyển mã H.264 để phát trực tiếp trên trình duyệt được; bạn vẫn có thể tải video gốc bên dưới.")
    st.video(result["video"])
    st.caption(
        f"Đã xử lý {result['frames']} khung hình trong {result['elapsed_wall']:.2f}s "
        f"· {result['fps']:.1f} FPS (nguồn {result['source_fps']:.1f} FPS)"
    )

    if result["enable_line"]:
        with st.expander("Đối chiếu số thật VÀO / RA (tùy chọn)"):
            compare_truth = st.checkbox("Tôi có số thật VÀO/RA để đối chiếu", key="line_compare_truth")
            if compare_truth:
                ti_col, to_col = st.columns(2)
                truth_in = int(ti_col.number_input("Số thật VÀO", min_value=0, step=1, key="line_truth_in"))
                truth_out = int(to_col.number_input("Số thật RA", min_value=0, step=1, key="line_truth_out"))
                _sync_ground_truth_to_report(result, truth_in, truth_out)
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Chỉ số": "VÀO",
                                "Dự đoán": result["in"],
                                "Số thật": truth_in,
                                "Sai số tuyệt đối": abs(int(result["in"]) - truth_in),
                            },
                            {
                                "Chỉ số": "RA",
                                "Dự đoán": result["out"],
                                "Số thật": truth_out,
                                "Sai số tuyệt đối": abs(int(result["out"]) - truth_out),
                            },
                            {
                                "Chỉ số": "Tổng lượt qua",
                                "Dự đoán": result["total"],
                                "Số thật": truth_in + truth_out,
                                "Sai số tuyệt đối": abs(int(result["total"]) - truth_in - truth_out),
                            },
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )

    raw_download = result.get("raw_video", result["video"])
    if result["enable_zones"] and result["zones_csv"] is not None and result["alerts_csv"] is not None:
        occupancy = pd.read_csv(pd.io.common.BytesIO(result["zones_csv"]))
        alerts = pd.read_csv(pd.io.common.BytesIO(result["alerts_csv"]))
        if not occupancy.empty:
            chart = occupancy.pivot_table(index="timestamp_seconds", columns="zone", values="occupancy", aggfunc="last")
            st.line_chart(chart)
            latest = occupancy.sort_values("frame").groupby("zone", as_index=False).tail(1)
            st.dataframe(
                latest[["zone", "occupancy", "capacity", "occupancy_rate_percent", "status"]].rename(
                    columns={
                        "zone": "Vùng",
                        "occupancy": "Số người",
                        "capacity": "Sức chứa",
                        "occupancy_rate_percent": "Tỉ lệ (%)",
                        "status": "Trạng thái",
                    }
                ),
                hide_index=True,
                width="stretch",
            )

        if alerts.empty:
            st.success("Không có vùng nào vượt sức chứa trong video.")
        else:
            st.warning("Có cảnh báo vượt sức chứa.")
            st.dataframe(alerts, hide_index=True, width="stretch")

        d1, d2, d3 = st.columns(3)
        d1.download_button("Tải video gốc", raw_download, "video_monitoring.mp4", "video/mp4")
        d2.download_button("Tải CSV vùng (_zones.csv)", result["zones_csv"], "video_monitoring_zones.csv", "text/csv")
        d3.download_button("Tải CSV cảnh báo (_alerts.csv)", result["alerts_csv"], "video_monitoring_alerts.csv", "text/csv")
    else:
        st.download_button("Tải video gốc", raw_download, "video_monitoring.mp4", "video/mp4")
