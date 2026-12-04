from __future__ import annotations

import cv2
import pandas as pd
import streamlit as st

from src.detection import draw_detections
from src.ui.common import decode_image, get_detector, present_error, record_run_report


def page_image_analysis(device: str, weights: str, confidence: float, iou: float, image_size: int) -> None:
    st.title("Phân tích ảnh")
    st.caption("Phát hiện và đếm từng người trên ảnh bằng YOLO11s (phù hợp cảnh thưa đến vừa).")

    upload = st.file_uploader("Tải ảnh lên", type=["jpg", "jpeg", "png"], key="image_analysis_upload")

    with st.expander("So sánh với số thật"):
        has_ground_truth = st.checkbox("Tôi đã nhập ground truth", key="image_has_ground_truth")
        ground_truth = st.number_input("Ground truth (tùy chọn)", min_value=0, step=1, value=0, key="image_ground_truth")

    if upload is None:
        st.session_state.pop("image_result", None)
        st.info("Chọn một ảnh để bắt đầu.")
        return

    signature = (upload.name, getattr(upload, "size", None))
    if st.session_state.get("image_result", {}).get("signature") != signature:
        st.session_state.pop("image_result", None)

    try:
        image = decode_image(upload)
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=upload.name, width="stretch")
        if st.button("Phân tích ảnh", type="primary", key="run_image_analysis"):
            with st.spinner("Đang phân tích ảnh bằng YOLO11s..."):
                truth = int(ground_truth) if has_ground_truth else None
                detector = get_detector(weights, confidence, iou, image_size, device)
                detections = detector.detect(image)
                annotated = draw_detections(image, detections)
                yolo_count = len(detections)

                st.session_state["image_result"] = {
                    "signature": signature,
                    "yolo_count": yolo_count,
                    "yolo_image": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    "truth": truth,
                }

                metrics: dict[str, object] = {
                    "predicted_count": yolo_count,
                    "confidence_threshold": confidence,
                    "iou_threshold": iou,
                    "image_size": image_size,
                }
                if truth is not None:
                    metrics.update(
                        {
                            "ground_truth": truth,
                            "yolo_absolute_error": abs(yolo_count - truth),
                            "yolo_signed_error": yolo_count - truth,
                        }
                    )
                record_run_report("Image / YOLO", upload.name, metrics)
    except (ValueError, OSError, RuntimeError) as error:
        present_error(error)

    result = st.session_state.get("image_result")
    if not result:
        return

    st.metric("Số người dự đoán (YOLO)", result["yolo_count"])
    st.image(result["yolo_image"], caption=f"YOLO | count={result['yolo_count']}", width="stretch")
    st.download_button(
        "Tải ảnh kết quả",
        cv2.imencode(".jpg", cv2.cvtColor(result["yolo_image"], cv2.COLOR_RGB2BGR))[1].tobytes(),
        "people_detected.jpg",
        "image/jpeg",
        key="download_yolo_image",
    )

    if result.get("truth") is not None:
        truth = int(result["truth"])
        st.metric("Ground truth", truth)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": "YOLO",
                        "Prediction": result["yolo_count"],
                        "Absolute error": abs(int(result["yolo_count"]) - truth),
                        "Signed error": int(result["yolo_count"]) - truth,
                    }
                ]
            ),
            hide_index=True,
            width="stretch",
        )
