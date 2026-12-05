from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.detection.detector import Detection
from src.tracking.tracker import TrackedPerson
from src.ui import common as ui_common

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(PROJECT_ROOT / "app.py")

ALL_PAGES = [
    "Dashboard",
    "Phân tích ảnh",
    "Giám sát video",
    "Báo cáo & đánh giá",
]


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


def _png_bytes(height: int = 64, width: int = 64) -> bytes:
    ok, buf = cv2.imencode(".png", np.zeros((height, width, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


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
            "module": "Image / YOLO",
            "input": "sample.jpg",
            "metrics": {
                "predicted_count": 10,
                "ground_truth": 12,
                "yolo_absolute_error": 2,
                "yolo_signed_error": -2,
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
        {
            "timestamp": "2026-12-04T10:05:00+07:00",
            "module": "Video Monitoring",
            "input": "gate.mp4",
            "metrics": {
                "frames": 20,
                "processing_fps": 18.0,
                "IN": 5,
                "OUT": 2,
                "total_crossings": 7,
                "ground_truth_IN": 5,
                "ground_truth_OUT": 3,
                "IN_absolute_error": 0,
                "OUT_absolute_error": 1,
                "total_absolute_error": 1,
            },
        },
    ]
    at.run()

    assert not at.exception
    assert at.metric[0].value == "3"
    assert len(at.dataframe) == 3  # session runs + YOLO image error + IN/OUT error (Line Crossing + Video Monitoring)
    assert len(at.json) == 1
    parsed_json = json.loads(at.json[0].value)
    assert parsed_json["module"] == "Image / YOLO"

    at.button[-1].click().run()
    assert not at.exception
    assert at.session_state["run_reports"] == []
    assert "Chưa có báo cáo trong phiên này" in at.info[0].value


@pytest.mark.integration
def test_ui_image_analysis_yolo_and_ground_truth_with_fake_detector(
    monkeypatch: pytest.MonkeyPatch,
    fake_detector_factory: Callable[..., object],
) -> None:
    png_upload = _FakeUpload("crowd.png", _png_bytes())
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: png_upload)
    monkeypatch.setattr(
        "src.ui.image_analysis.get_detector",
        lambda *_a, **_kw: fake_detector_factory([Detection(5, 5, 25, 45, 0.91)]),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.selectbox(key="navigation_page").set_value("Phân tích ảnh").run()

    at.checkbox(key="image_has_ground_truth").check().run()
    at.number_input(key="image_ground_truth").set_value(3).run()
    at.button(key="run_image_analysis").click().run()

    assert not at.exception
    assert at.metric[0].value == "1"
    assert at.metric[1].value == "3"
    report = at.session_state["run_reports"][0]
    assert report["module"] == "Image / YOLO"
    assert report["metrics"]["yolo_absolute_error"] == 2
    assert report["metrics"]["yolo_signed_error"] == -2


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
def test_ui_video_monitoring_single_pass_with_line_zones_and_ground_truth(
    short_video: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_tracker_factory: Callable[..., object],
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    video_upload = _FakeUpload("clip.mp4", short_video.read_bytes())
    frames = [[tracked_person_factory(track_id=1, center_x=64, bottom_y=20 + i * 15)] for i in range(5)]

    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: video_upload)
    monkeypatch.setattr("src.ui.video_analysis.PersonTracker", lambda *_a, **_kw: fake_tracker_factory(frames))
    monkeypatch.setattr("src.ui.video_analysis.streamlit_image_coordinates", None)

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.selectbox(key="navigation_page").set_value("Giám sát video").run()
    assert not at.exception

    # Configure horizontal line + enable zones in single pass
    at.radio(key="line_orientation").set_value("Ngang").run()
    at.checkbox(key="video_enable_zones").check().run()
    at.button(key="run_video_monitoring").click().run()

    assert not at.exception
    assert at.metric[0].value == "1"  # IN
    assert at.metric[1].value == "0"  # OUT
    assert at.metric[2].value == "1"  # TOTAL
    assert len(at.get("download_button")) == 4  # ROI JSON + video + _zones.csv + _alerts.csv
    assert at.session_state["run_reports"][0]["module"] == "Video Monitoring"

    # Enter ground truth IN/OUT in result section and verify sync to Video Monitoring report
    at.checkbox(key="line_compare_truth").check().run()
    at.number_input(key="line_truth_in").set_value(2).run()
    at.number_input(key="line_truth_out").set_value(0).run()
    assert not at.exception
    metrics = at.session_state["run_reports"][0]["metrics"]
    assert metrics["ground_truth_IN"] == 2
    assert metrics["IN_absolute_error"] == 1
    assert metrics["total_absolute_error"] == 1

    # Navigate to Báo cáo & đánh giá and verify Video Monitoring IN/OUT summary renders
    at.sidebar.selectbox(key="navigation_page").set_value("Báo cáo & đánh giá").run()
    assert not at.exception
    assert len(at.dataframe) == 2  # session runs + IN/OUT ground truth summary


@pytest.mark.integration
def test_ui_video_monitoring_requires_at_least_one_option(
    short_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_upload = _FakeUpload("clip.mp4", short_video.read_bytes())
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: video_upload)
    monkeypatch.setattr("src.ui.video_analysis.streamlit_image_coordinates", None)

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.selectbox(key="navigation_page").set_value("Giám sát video").run()
    at.checkbox(key="video_enable_line").uncheck().run()
    at.button(key="run_video_monitoring").click().run()

    assert not at.exception
    assert any("Hãy bật ít nhất Đếm vượt vạch hoặc Giám sát vùng ROI" in w.value for w in at.warning)


@pytest.mark.integration
def test_ui_video_monitoring_transcode_fallback_keeps_download(
    short_video: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_tracker_factory: Callable[..., object],
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    video_upload = _FakeUpload("clip.mp4", short_video.read_bytes())
    frames = [[tracked_person_factory(track_id=1, center_x=64, bottom_y=20 + i * 15)] for i in range(5)]

    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: video_upload)
    monkeypatch.setattr("src.ui.video_analysis.PersonTracker", lambda *_a, **_kw: fake_tracker_factory(frames))
    monkeypatch.setattr("src.ui.video_analysis.streamlit_image_coordinates", None)
    monkeypatch.setattr("src.ui.video_analysis.ensure_browser_playable", lambda path: Path(path))

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.selectbox(key="navigation_page").set_value("Giám sát video").run()
    at.button(key="run_video_monitoring").click().run()

    assert not at.exception
    assert any("Không chuyển mã H.264" in w.value for w in at.warning)
    assert any(btn.label == "Tải video gốc" for btn in at.get("download_button"))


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

    # Inject malformed JSON into the fallback editor inside the ROI expander and apply.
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
