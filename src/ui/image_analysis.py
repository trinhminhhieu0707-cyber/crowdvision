from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import pandas as pd
import streamlit as st

from src.crowd_counting.analysis import density_heatmap, find_dense_regions, overlay_density
from src.detection import draw_detections
from src.ui.common import ROOT, decode_image, get_csrnet, get_detector, present_error, record_run_report

# Uncalibrated heuristic thresholds for flagging large YOLO vs CSRNet divergence.
# Do not treat these as empirically calibrated scene-density cutoffs.
COMPAT_RATIO_THRESHOLD = 1.5
COMPAT_MIN_ABS_DIFF = 10


@dataclass(frozen=True)
class CompatibilityResult:
    """Neutral comparison summary between YOLO and CSRNet counts."""

    status: str
    warning: str | None
    abs_diff: float | None
    ratio: float | None


def _format_count(value: float, is_integer_model: bool = False) -> str:
    if is_integer_model and value.is_integer():
        return str(int(value))
    return f"{value:.1f}"


def assess_model_compatibility(
    yolo_count: float | int | None,
    csrnet_count: float | int | None,
) -> CompatibilityResult:
    """Flag large YOLO vs CSRNet divergence without recommending either model."""
    if yolo_count is None or csrnet_count is None:
        return CompatibilityResult(status="invalid", warning=None, abs_diff=None, ratio=None)

    yolo = float(yolo_count)
    csrnet = float(csrnet_count)
    if any(math.isnan(v) or math.isinf(v) or v < 0 for v in (yolo, csrnet)):
        return CompatibilityResult(status="invalid", warning=None, abs_diff=None, ratio=None)

    abs_diff = abs(yolo - csrnet)
    if yolo == 0.0 and csrnet == 0.0:
        ratio = 1.0
    elif min(yolo, csrnet) == 0.0:
        ratio = float("inf")
    else:
        ratio = max(yolo, csrnet) / min(yolo, csrnet)

    if abs_diff > COMPAT_MIN_ABS_DIFF and ratio > COMPAT_RATIO_THRESHOLD:
        warning = (
            f"Hai mô hình cho kết quả lệch nhau (YOLO: {_format_count(yolo, is_integer_model=True)}, "
            f"CSRNet: {_format_count(csrnet)}). Kết quả có thể không chắc chắn. "
            "YOLO thường đếm thiếu ở cảnh đông; CSRNet có thể kém ổn định ở cảnh thưa."
        )
        return CompatibilityResult(status="divergent", warning=warning, abs_diff=abs_diff, ratio=ratio)

    return CompatibilityResult(status="aligned", warning=None, abs_diff=abs_diff, ratio=ratio)


def _truth_error_rows(
    truth: int,
    yolo_count: int | None,
    csrnet_count: float | None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if yolo_count is not None:
        rows.append(
            {
                "Model": "YOLO",
                "Prediction": yolo_count,
                "Absolute error": abs(yolo_count - truth),
                "Signed error": yolo_count - truth,
            }
        )
    if csrnet_count is not None:
        rows.append(
            {
                "Model": "CSRNet",
                "Prediction": round(float(csrnet_count), 1),
                "Absolute error": round(abs(float(csrnet_count) - truth), 1),
                "Signed error": round(float(csrnet_count) - truth, 1),
            }
        )
    return rows


def page_image_analysis(device: str, weights: str, confidence: float, iou: float, image_size: int) -> None:
    st.title("Phân tích ảnh")
    st.caption("Chạy YOLO (đếm từng người), CSRNet (ước lượng mật độ), hoặc bật cả hai để đối chiếu trên cùng một ảnh.")

    upload = st.file_uploader("Tải ảnh lên", type=["jpg", "jpeg", "png"], key="image_analysis_upload")
    col_y, col_c = st.columns(2)
    use_yolo = col_y.checkbox("YOLO (đếm từng người)", value=True, key="image_use_yolo")
    use_csrnet = col_c.checkbox("CSRNet (mật độ)", value=False, key="image_use_csrnet")

    with st.expander("So sánh với số thật"):
        has_ground_truth = st.checkbox("Tôi đã nhập ground truth", key="image_has_ground_truth")
        ground_truth = st.number_input("Ground truth (tùy chọn)", min_value=0, step=1, value=0, key="image_ground_truth")

    if upload is None:
        st.session_state.pop("image_result", None)
        st.info("Chọn một ảnh để bắt đầu.")
        return

    signature = (upload.name, getattr(upload, "size", None), bool(use_yolo), bool(use_csrnet))
    if st.session_state.get("image_result", {}).get("signature") != signature:
        st.session_state.pop("image_result", None)

    if not use_yolo and not use_csrnet:
        st.warning("Hãy bật ít nhất một mô hình (YOLO hoặc CSRNet).")
        return

    try:
        image = decode_image(upload)
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=upload.name, width="stretch")
        if st.button("Phân tích ảnh", type="primary", key="run_image_analysis"):
            with st.spinner("Đang phân tích ảnh..."):
                truth = int(ground_truth) if has_ground_truth else None
                payload: dict[str, object] = {
                    "signature": signature,
                    "truth": truth,
                    "yolo_count": None,
                    "yolo_image": None,
                    "csrnet_count": None,
                    "csrnet_overlay": None,
                    "csrnet_heat": None,
                    "csrnet_regions": None,
                }

                if use_yolo:
                    detector = get_detector(weights, confidence, iou, image_size, device)
                    detections = detector.detect(image)
                    annotated = draw_detections(image, detections)
                    payload["yolo_count"] = len(detections)
                    payload["yolo_image"] = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                if use_csrnet:
                    checkpoint = ROOT / "models" / "csrnet" / "PartAmodel_best.pth.tar"
                    counter = get_csrnet(str(checkpoint), device)
                    prediction = counter.predict_rgb(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    overlay = overlay_density(image, prediction.density_map)
                    heat = density_heatmap(prediction.density_map, image.shape[:2])
                    regions = find_dense_regions(prediction.density_map, image.shape[:2], top_k=3)
                    payload["csrnet_count"] = float(prediction.count)
                    payload["csrnet_overlay"] = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                    payload["csrnet_heat"] = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
                    payload["csrnet_regions"] = [region.to_dict() for region in regions]

                st.session_state["image_result"] = payload

                if use_yolo and use_csrnet:
                    yolo_count = int(payload["yolo_count"])  # type: ignore[arg-type]
                    csrnet_count = float(payload["csrnet_count"])  # type: ignore[arg-type]
                    metrics: dict[str, object] = {
                        "yolo_count": yolo_count,
                        "csrnet_estimated_count": round(csrnet_count, 2),
                    }
                    if truth is not None:
                        metrics.update(
                            {
                                "ground_truth": truth,
                                "yolo_absolute_error": abs(yolo_count - truth),
                                "csrnet_absolute_error": round(abs(csrnet_count - truth), 2),
                                "yolo_signed_error": yolo_count - truth,
                                "csrnet_signed_error": round(csrnet_count - truth, 2),
                            }
                        )
                    record_run_report("Model Comparison", upload.name, metrics)
                elif use_yolo:
                    yolo_count = int(payload["yolo_count"])  # type: ignore[arg-type]
                    metrics = {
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
                else:
                    csrnet_count = float(payload["csrnet_count"])  # type: ignore[arg-type]
                    dense_regions = len(payload["csrnet_regions"] or [])  # type: ignore[arg-type]
                    metrics = {
                        "estimated_count": round(csrnet_count, 2),
                        "dense_regions": dense_regions,
                        "device": str(counter.device),
                    }
                    if truth is not None:
                        metrics.update(
                            {
                                "ground_truth": truth,
                                "csrnet_absolute_error": round(abs(csrnet_count - truth), 2),
                                "csrnet_signed_error": round(csrnet_count - truth, 2),
                            }
                        )
                    record_run_report("Crowd Density / Image", upload.name, metrics)
    except (ValueError, OSError, RuntimeError) as error:
        present_error(error)

    result = st.session_state.get("image_result")
    if not result:
        return

    has_yolo = result.get("yolo_count") is not None
    has_csrnet = result.get("csrnet_count") is not None

    if has_yolo and has_csrnet:
        compat = assess_model_compatibility(result["yolo_count"], result["csrnet_count"])
        if compat.warning:
            st.warning(compat.warning)
        left, right = st.columns(2)
        left.metric("YOLO (số người)", result["yolo_count"])
        left.image(result["yolo_image"], caption=f"YOLO | count={result['yolo_count']}", width="stretch")
        left.download_button(
            "Tải ảnh YOLO",
            cv2.imencode(".jpg", cv2.cvtColor(result["yolo_image"], cv2.COLOR_RGB2BGR))[1].tobytes(),
            "people_detected.jpg",
            "image/jpeg",
            key="download_yolo_image",
        )
        right.metric("CSRNet (ước lượng mật độ)", f"{result['csrnet_count']:.1f}")
        right.image(result["csrnet_overlay"], caption=f"CSRNet | estimate={result['csrnet_count']:.1f}", width="stretch")
        with right.expander("Heatmap & vùng tập trung (CSRNet)"):
            st.image(result["csrnet_heat"], caption="Density heatmap", width="stretch")
            st.dataframe(pd.DataFrame(result["csrnet_regions"]), hide_index=True, width="stretch")
    elif has_yolo:
        st.metric("Số người dự đoán (YOLO)", result["yolo_count"])
        st.image(result["yolo_image"], caption="YOLO detections", width="stretch")
        st.download_button(
            "Tải ảnh kết quả",
            cv2.imencode(".jpg", cv2.cvtColor(result["yolo_image"], cv2.COLOR_RGB2BGR))[1].tobytes(),
            "people_detected.jpg",
            "image/jpeg",
            key="download_yolo_image",
        )
    elif has_csrnet:
        st.metric("CSRNet estimated count", f"{result['csrnet_count']:.1f}")
        a, b = st.columns(2)
        a.image(result["csrnet_overlay"], caption="Density overlay", width="stretch")
        b.image(result["csrnet_heat"], caption="Density heatmap", width="stretch")
        st.dataframe(pd.DataFrame(result["csrnet_regions"]), hide_index=True, width="stretch")

    if result.get("truth") is not None:
        st.metric("Ground truth", result["truth"])
        rows = _truth_error_rows(result["truth"], result.get("yolo_count"), result.get("csrnet_count"))
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
