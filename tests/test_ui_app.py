from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.tracking.tracker import TrackedPerson
from src.ui import common as ui_common

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(PROJECT_ROOT / "app.py")

ALL_PAGES = ["Giám sát", "Báo cáo"]


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


@pytest.mark.integration
def test_ui_boots_on_monitor_page_and_navigates_two_pages() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()

    assert not at.exception
    nav = at.sidebar.radio(key="navigation_page")
    assert nav.value == "Giám sát"
    assert nav.options == ALL_PAGES
    assert at.sidebar.slider(key="adv_confidence").value == 0.35
    assert at.sidebar.slider(key="adv_iou").value == 0.45
    assert at.sidebar.slider(key="adv_iou").max == 0.70
    assert at.sidebar.select_slider(key="adv_image_size").value == 640

    # Empty state shows guidance for steps 2-4
    assert any("② Khu vực" in info.value for info in at.info)

    nav.set_value("Báo cáo").run()
    assert not at.exception
    assert "Chưa có báo cáo trong phiên này" in at.info[0].value


@pytest.mark.integration
def test_ui_reports_page_populated_and_clear() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.radio(key="navigation_page").set_value("Báo cáo").run()

    at.session_state["run_reports"] = [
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
    assert at.metric[0].value == "2"
    assert len(at.dataframe) == 2  # session runs + IN/OUT summary
    assert len(at.json) == 1
    assert len(at.get("download_button")) == 2

    at.button[-1].click().run()
    assert not at.exception
    assert at.session_state["run_reports"] == []
    assert "Chưa có báo cáo trong phiên này" in at.info[0].value


@pytest.mark.integration
def test_ui_handles_corrupt_video_and_requires_area_option(
    short_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_video = _FakeUpload("broken.mp4", b"not a valid video")
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: bad_video)

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    assert any("Không mở được video" in err.value for err in at.error)

    good_video = _FakeUpload("clip.mp4", short_video.read_bytes())
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: good_video)
    monkeypatch.setattr("src.ui.video_analysis.streamlit_image_coordinates", None)

    at2 = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at2.checkbox(key="line_enabled").uncheck().run()
    at2.button(key="run_video_monitoring").click().run()
    assert not at2.exception
    assert any("Hãy bật ít nhất Đếm vượt vạch hoặc Giám sát vùng" in w.value for w in at2.warning)


@pytest.mark.integration
def test_ui_two_column_layout_empty_zones_clear_all_and_video_switch(
    short_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_bytes = short_video.read_bytes()
    current_upload = {"file": _FakeUpload("clip_a.mp4", video_bytes)}
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: current_upload["file"])
    monkeypatch.setattr("src.ui.video_analysis.streamlit_image_coordinates", None)

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    assert any(".venv" in w.value for w in at.warning)

    # Step 2 has 2-column layout with sticky preview anchor and preview image
    assert len(at.columns) >= 2
    assert any("cv-sticky-preview-anchor" in m.value for m in at.markdown)
    assert len(at.get("image")) >= 1

    # Zones start empty in each new session (not loaded from configs/zones*.json)
    assert at.session_state["zones"] == []

    # Add two zones using manual normalized coordinates
    for name, coords in [("Cổng A", "0.1, 0.1\n0.4, 0.5"), ("Sảnh B", "0.5, 0.2\n0.9, 0.8")]:
        at.text_area(key="zone_fallback_coords").set_value(coords).run()
        at.button(key="apply_manual_coords").click().run()
        assert not at.exception
        at.text_input(key="roi_draft_name").set_value(name).run()
        at.number_input(key="roi_draft_capacity").set_value(12).run()
        at.button(key="add_or_save_zone").click().run()
        assert not at.exception

    assert [z["name"] for z in at.session_state["zones"]] == ["Cổng A", "Sảnh B"]

    # Delete one zone via card button, then clear all via "Xóa tất cả vùng"
    at.button(key="del_zone_0").click().run()
    assert [z["name"] for z in at.session_state["zones"]] == ["Sảnh B"]

    at.button(key="clear_all_zones").click().run()
    assert not at.exception
    assert at.session_state["zones"] == []

    # Add a zone again, then switch video -> zones must reset to empty
    at.text_area(key="zone_fallback_coords").set_value("0.1, 0.1\n0.6, 0.6").run()
    at.button(key="apply_manual_coords").click().run()
    at.text_input(key="roi_draft_name").set_value("Tạm").run()
    at.button(key="add_or_save_zone").click().run()
    assert len(at.session_state["zones"]) == 1

    current_upload["file"] = _FakeUpload("clip_b.mp4", video_bytes)
    at.run()
    assert not at.exception
    assert at.session_state["zones"] == []


@pytest.mark.integration
def test_ui_single_pass_monitoring_kpi_ground_truth_and_transcode_fallback(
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
    at.radio(key="line_orientation").set_value("Ngang").run()

    # Add a zone in session_state since UI starts empty without reading configs/zones*.json
    at.text_area(key="zone_fallback_coords").set_value("0.0, 0.0\n1.0, 1.0").run()
    at.button(key="apply_manual_coords").click().run()
    at.text_input(key="roi_draft_name").set_value("Cổng").run()
    at.number_input(key="roi_draft_capacity").set_value(5).run()
    at.button(key="add_or_save_zone").click().run()

    at.checkbox(key="video_enable_zones").check().run()
    at.button(key="run_video_monitoring").click().run()

    assert not at.exception
    assert at.metric[0].value == "1"  # VÀO
    assert at.metric[1].value == "0"  # RA
    assert at.metric[2].value == "1"  # Ròng
    assert any("Không chuyển mã H.264" in w.value for w in at.warning)
    assert any(btn.label == "Tải video gốc" for btn in at.get("download_button"))
    assert len(at.get("download_button")) == 3  # video gốc + _zones.csv + _alerts.csv
    assert at.session_state["run_reports"][0]["module"] == "Video Monitoring"

    # Ground truth IN/OUT syncs to Video Monitoring report and renders on Báo cáo page
    at.checkbox(key="line_compare_truth").check().run()
    at.number_input(key="line_truth_in").set_value(2).run()
    at.number_input(key="line_truth_out").set_value(0).run()
    assert at.session_state["run_reports"][0]["metrics"]["IN_absolute_error"] == 1

    at.sidebar.radio(key="navigation_page").set_value("Báo cáo").run()
    assert not at.exception
    assert len(at.dataframe) == 2


def test_ui_common_helpers_and_error_handling(short_video: Path, tmp_path: Path) -> None:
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
        line_orientation="Ngang",
        line_pos=32,
    )
    assert preview.shape == (64, 64, 3)

    valid_zones = ui_common.load_zones_from_dict({"zones": [{"name": "A", "capacity": 5, "polygon": [[0, 0], [1, 0], [1, 1]]}]})
    assert len(valid_zones) == 1
    with pytest.raises(ValueError):
        ui_common.load_zones_from_dict({"zones": []})

    saved = ui_common.save_upload(_FakeUpload("test.avi", b"abc"), tmp_path)
    assert saved.name == "input.avi" and saved.read_bytes() == b"abc"
