from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.detection.detector import Detection
from src.tracking.tracker import TrackedPerson
from src.ui import common as ui_common
from src.ui.image_analysis import COMPAT_MIN_ABS_DIFF, COMPAT_RATIO_THRESHOLD, assess_model_compatibility

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(PROJECT_ROOT / "app.py")

ALL_PAGES = [
    "Dashboard",
    "Phân tích ảnh",
    "Giám sát video",
    "Báo cáo & đánh giá",
]

VIDEO_MODES = [
    "Chỉ phát hiện",
    "Theo dõi (ByteTrack)",
    "Đếm vượt vạch",
    "Giám sát vùng",
    "Mật độ CSRNet (lấy mẫu)",
]


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


class _FakeCSRNet:
    device = "cpu"

    def __init__(self, count: float = 12.5) -> None:
        self._count = count

    def predict_rgb(self, rgb: np.ndarray):
        return SimpleNamespace(
            count=self._count,
            density_map=np.full((8, 8), self._count / 64.0, dtype=np.float32),
            image_rgb=rgb,
        )


def _png_bytes(height: int = 64, width: int = 64) -> bytes:
    ok, buf = cv2.imencode(".png", np.zeros((height, width, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


def test_assess_model_compatibility_boundaries() -> None:
    assert COMPAT_RATIO_THRESHOLD == 1.5
    assert COMPAT_MIN_ABS_DIFF == 10

    both_zero = assess_model_compatibility(0, 0)
    assert both_zero.status == "aligned"
    assert both_zero.warning is None

    one_zero_at_threshold = assess_model_compatibility(0, 10)
    assert one_zero_at_threshold.status == "aligned"
    assert one_zero_at_threshold.warning is None

    one_zero_above_threshold = assess_model_compatibility(0, 11)
    assert one_zero_above_threshold.status == "divergent"
    assert one_zero_above_threshold.warning is not None
    assert "Kết quả có thể không chắc chắn" in one_zero_above_threshold.warning

    one_zero_swapped = assess_model_compatibility(11, 0)
    assert one_zero_swapped.status == "divergent"
    assert one_zero_swapped.warning is not None

    exact_ratio = assess_model_compatibility(22, 33)  # 33 / 22 == 1.5, abs_diff == 11
    assert exact_ratio.status == "aligned"
    assert exact_ratio.warning is None

    exact_abs_diff = assess_model_compatibility(10, 20)  # ratio == 2.0, abs_diff == 10
    assert exact_abs_diff.status == "aligned"
    assert exact_abs_diff.warning is None

    above_both = assess_model_compatibility(20, 31)  # ratio == 1.55, abs_diff == 11
    above_both_swapped = assess_model_compatibility(31, 20)
    assert above_both.status == "divergent"
    assert above_both_swapped.status == "divergent"
    assert above_both.abs_diff == pytest.approx(above_both_swapped.abs_diff)
    assert above_both.ratio == pytest.approx(above_both_swapped.ratio)

    for bad_a, bad_b in [(None, 5), (5, None), (-1, 10), (10, -0.1), (math.nan, 5), (math.inf, 5)]:
        invalid = assess_model_compatibility(bad_a, bad_b)
        assert invalid.status == "invalid"
        assert invalid.warning is None


@pytest.mark.integration
def test_ui_boots_on_dashboard_and_navigates_all_pages() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()

    assert not at.exception
    assert at.sidebar.selectbox(key="navigation_page").value == "Dashboard"
    assert at.metric[0].value == "0"
    assert len([b for b in at.button if b.key and b.key.startswith("open_")]) == 3

    for page in ALL_PAGES[1:]:
        at.sidebar.selectbox(key="navigation_page").set_value(page).run()
        assert not at.exception
        assert len(at.title) >= 1


@pytest.mark.integration
def test_ui_dashboard_card_opens_target_page() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()

    at.button(key="open_phân_tích_ảnh").click().run()

    assert not at.exception
    assert at.session_state["navigation_page"] == "Phân tích ảnh"
    assert at.title[0].value == "Phân tích ảnh"


@pytest.mark.integration
def test_ui_evaluation_reports_empty_populated_and_clear() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.selectbox(key="navigation_page").set_value("Báo cáo & đánh giá").run()

    assert not at.exception
    assert "Chưa có báo cáo trong phiên này" in at.info[0].value

    at.session_state["run_reports"] = [
        {
            "timestamp": "2026-12-03T10:00:00+07:00",
            "module": "Model Comparison",
            "input": "sample.jpg",
            "metrics": {
                "yolo_count": 10,
                "csrnet_estimated_count": 14.0,
                "ground_truth": 12,
                "yolo_absolute_error": 2,
                "csrnet_absolute_error": 2.0,
                "yolo_signed_error": -2,
                "csrnet_signed_error": 2.0,
            },
        },
        {
            "timestamp": "2026-12-03T10:05:00+07:00",
            "module": "Line Crossing",
            "input": "clip.mp4",
            "metrics": {
                "frames": 20,
                "processing_fps": 15.0,
                "IN": 3,
                "OUT": 1,
                "total_crossings": 4,
                "ground_truth_IN": 2,
                "ground_truth_OUT": 1,
                "IN_absolute_error": 1,
                "OUT_absolute_error": 0,
                "total_absolute_error": 1,
            },
        },
    ]
    at.run()

    assert not at.exception
    assert at.metric[0].value == "2"
    assert len(at.dataframe) == 3  # session runs + model comparison error + line crossing error
    assert len(at.json) == 1
    parsed_json = json.loads(at.json[0].value)
    assert parsed_json["module"] == "Model Comparison"

    at.button[-1].click().run()
    assert not at.exception
    assert at.session_state["run_reports"] == []
    assert "Chưa có báo cáo trong phiên này" in at.info[0].value


@pytest.mark.integration
def test_ui_image_analysis_modes_and_compatibility_warning(
    monkeypatch: pytest.MonkeyPatch,
    fake_detector_factory: Callable[..., object],
) -> None:
    png_upload = _FakeUpload("crowd.png", _png_bytes())
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: png_upload)
    monkeypatch.setattr(
        "src.ui.image_analysis.get_detector",
        lambda *_a, **_kw: fake_detector_factory([Detection(5, 5, 25, 45, 0.91)]),
    )
    monkeypatch.setattr("src.ui.image_analysis.get_csrnet", lambda *_a, **_kw: _FakeCSRNet(count=25.0))

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.selectbox(key="navigation_page").set_value("Phân tích ảnh").run()

    # 1. YOLO only (default)
    at.button(key="run_image_analysis").click().run()
    assert not at.exception
    assert at.metric[0].value == "1"
    assert at.session_state["run_reports"][0]["module"] == "Image / YOLO"

    # 2. Neither enabled -> warning
    at.checkbox(key="image_use_yolo").uncheck().run()
    assert not at.exception
    assert any("Hãy bật ít nhất một mô hình" in w.value for w in at.warning)
    assert "image_result" not in at.session_state

    # 3. CSRNet only
    at.checkbox(key="image_use_csrnet").check().run()
    at.button(key="run_image_analysis").click().run()
    assert not at.exception
    assert at.metric[0].value == "25.0"
    assert at.session_state["run_reports"][0]["module"] == "Crowd Density / Image"

    # 4. Both YOLO and CSRNet + ground truth -> Model Comparison + divergence warning
    at.checkbox(key="image_use_yolo").check().run()
    at.checkbox(key="image_has_ground_truth").check().run()
    at.number_input(key="image_ground_truth").set_value(10).run()
    at.button(key="run_image_analysis").click().run()
    assert not at.exception
    assert len(at.session_state["run_reports"]) == 3
    assert at.session_state["run_reports"][0]["module"] == "Model Comparison"
    assert any("Hai mô hình cho kết quả lệch nhau" in w.value for w in at.warning)


@pytest.mark.integration
def test_ui_handles_corrupt_image_and_model_runtime_error_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_upload = _FakeUpload("broken.jpg", b"not a valid image")
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: bad_upload)

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.selectbox(key="navigation_page").set_value("Phân tích ảnh").run()
    assert not at.exception
    assert len(at.error) == 1
    assert "Không đọc được ảnh" in at.error[0].value

    good_upload = _FakeUpload("ok.png", _png_bytes())
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: good_upload)

    def _boom(*_a, **_kw):
        raise RuntimeError("stub model failure")

    monkeypatch.setattr("src.ui.image_analysis.get_detector", _boom)
    at2 = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at2.sidebar.selectbox(key="navigation_page").set_value("Phân tích ảnh").run()
    at2.button(key="run_image_analysis").click().run()
    assert not at2.exception
    assert len(at2.error) == 1
    assert "stub model failure" in at2.error[0].value


@pytest.mark.integration
def test_ui_video_monitoring_all_five_modes_and_roi_persistence(
    short_video: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_detector_factory: Callable[..., object],
    fake_tracker_factory: Callable[..., object],
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    video_upload = _FakeUpload("clip.mp4", short_video.read_bytes())
    frames = [[tracked_person_factory(track_id=1, center_x=64, bottom_y=20 + i * 15)] for i in range(5)]

    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: video_upload)
    monkeypatch.setattr(
        "src.ui.video_analysis.get_detector",
        lambda *_a, **_kw: fake_detector_factory([Detection(10, 10, 30, 50, 0.9)]),
    )
    monkeypatch.setattr("src.ui.video_analysis.PersonTracker", lambda *_a, **_kw: fake_tracker_factory(frames))
    monkeypatch.setattr("src.ui.video_analysis.get_csrnet", lambda *_a, **_kw: _FakeCSRNet())
    monkeypatch.setattr("src.ui.video_analysis.streamlit_image_coordinates", None)

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.selectbox(key="navigation_page").set_value("Giám sát video").run()
    assert not at.exception
    assert any("ENH-003" in info.value for info in at.info)

    # 1. Chỉ phát hiện
    at.button(key="run_video_detection").click().run()
    assert not at.exception
    assert at.metric[0].value == "5"
    assert at.session_state["run_reports"][0]["module"] == "Video Detection / YOLO"

    # 2. Theo dõi (ByteTrack) — switching mode clears stale video_result
    at.radio(key="video_mode").set_value("Theo dõi (ByteTrack)").run()
    assert "video_result" not in at.session_state
    at.button(key="run_video_tracking").click().run()
    assert not at.exception
    assert at.session_state["run_reports"][0]["module"] == "Tracking"

    # 3. Đếm vượt vạch
    at.radio(key="video_mode").set_value("Đếm vượt vạch").run()
    at.radio(key="line_orientation").set_value("Ngang").run()
    at.checkbox(key="line_compare_truth").check().run()
    at.number_input(key="line_truth_in").set_value(1).run()
    at.number_input(key="line_truth_out").set_value(0).run()
    at.button(key="run_line_crossing").click().run()
    assert not at.exception
    assert at.metric[0].value == "1"  # IN
    assert at.session_state["run_reports"][0]["module"] == "Line Crossing"

    # 4. Giám sát vùng — add pending ROI point, switch mode, switch back and verify ROI state persists
    at.radio(key="video_mode").set_value("Giám sát vùng").run()
    assert not at.exception
    at.session_state["roi_pending_points"] = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]
    at.button(key="run_zone_monitoring").click().run()
    assert not at.exception
    assert at.session_state["run_reports"][0]["module"] == "Zone Monitoring"

    # 5. Mật độ CSRNet (lấy mẫu)
    at.radio(key="video_mode").set_value("Mật độ CSRNet (lấy mẫu)").run()
    assert "video_result" not in at.session_state
    assert at.session_state["roi_pending_points"] == [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]
    at.button(key="run_csrnet_video").click().run()
    assert not at.exception
    assert at.session_state["run_reports"][0]["module"] == "Crowd Density / Video"
    assert len(at.session_state["run_reports"]) == 5


def test_ui_common_helpers_and_error_handling(short_video: Path, tmp_path: Path) -> None:
    decoded = ui_common.decode_image(_FakeUpload("ok.png", _png_bytes(32, 48)))
    assert decoded.shape == (32, 48, 3)

    with pytest.raises(ValueError, match="Không đọc được ảnh"):
        ui_common.decode_image(_FakeUpload("bad.png", b"invalid"))

    frame, width, height, fps, frame_count = ui_common.first_video_frame(_FakeUpload("clip.mp4", short_video.read_bytes()))
    assert frame.shape == (96, 128, 3)
    assert (width, height, frame_count) == (128, 96, 5)
    assert fps == pytest.approx(10.0)

    with pytest.raises(ValueError, match="Không mở được video"):
        ui_common.first_video_frame(_FakeUpload("bad.mp4", b"invalid video"))

    preview = ui_common.draw_roi_preview(
        np.zeros((64, 64, 3), dtype=np.uint8),
        zones=[{"name": "Z1", "polygon": [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8]]}],
        pending=[[0.2, 0.2], [0.5, 0.5]],
    )
    assert preview.shape == (64, 64, 3)

    valid_zones = ui_common.load_zones_from_dict({"zones": [{"name": "A", "capacity": 5, "polygon": [[0, 0], [1, 0], [1, 1]]}]})
    assert len(valid_zones) == 1
    with pytest.raises(ValueError):
        ui_common.load_zones_from_dict({"zones": []})

    saved = ui_common.save_upload(_FakeUpload("test.avi", b"abc"), tmp_path)
    assert saved.name == "input.avi" and saved.read_bytes() == b"abc"


@pytest.mark.integration
def test_ui_zone_json_fallback_validation_and_report_downloads(
    short_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_upload = _FakeUpload("clip.mp4", short_video.read_bytes())
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: video_upload)
    monkeypatch.setattr("src.ui.video_analysis.streamlit_image_coordinates", None)

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.selectbox(key="navigation_page").set_value("Giám sát video").run()
    at.radio(key="video_mode").set_value("Giám sát vùng").run()

    # Inject malformed JSON into the fallback editor and apply.
    at.text_area(key="zone_json_fallback").set_value("{bad json").run()
    apply_btn = [b for b in at.button if b.label == "Áp dụng JSON ROI"][0]
    apply_btn.click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert "Cấu hình ROI chưa hợp lệ" in at.error[0].value

    # Verify Báo cáo & đánh giá renders valid downloadable JSON and CSV when populated.
    at.session_state["run_reports"] = [
        {
            "timestamp": "2026-12-03T10:00:00+07:00",
            "module": "Image / YOLO",
            "input": "crowd.png",
            "metrics": {"predicted_count": 4},
        }
    ]
    at.sidebar.selectbox(key="navigation_page").set_value("Báo cáo & đánh giá").run()
    assert not at.exception
    downloads = at.get("download_button")
    assert len(downloads) == 2
