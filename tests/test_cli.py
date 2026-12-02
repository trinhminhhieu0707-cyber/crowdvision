from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts import (
    analyze_crowd_density,
    count_line_crossing,
    detect_image,
    detect_video,
    monitor_zones,
    track_video,
)
from src.detection.detector import Detection
from src.tracking.tracker import TrackedPerson

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script_rel", "extra_args"),
    [
        ("scripts/detect_image.py", ["--input", "missing_file.jpg"]),
        ("scripts/count_line_crossing.py", ["--input", "missing_video.mp4"]),
        ("scripts/count_line_crossing.py", ["--input", "missing_video.mp4", "--line-y", "-5"]),
        ("scripts/monitor_zones.py", ["--input", "missing_video.mp4", "--zones", "missing_zones.json"]),
        ("scripts/analyze_crowd_density.py", ["--mode", "image", "--input", "missing_image.jpg"]),
    ],
)
def test_cli_subprocess_exits_nonzero_on_invalid_inputs(
    script_rel: str, extra_args: list[str]
) -> None:
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / script_rel), *extra_args],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=30,
    )

    assert proc.returncode != 0


@pytest.mark.integration
def test_detect_image_cli_main_and_error_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_path = tmp_path / "sample.jpg"
    cv2.imwrite(str(image_path), np.zeros((48, 64, 3), dtype=np.uint8))
    out_path = tmp_path / "out.jpg"

    class _StubDetector:
        def __init__(self, **_kwargs) -> None:
            pass

        def detect(self, _img: np.ndarray) -> list[Detection]:
            return [Detection(5, 5, 25, 40, 0.9)]

    monkeypatch.setattr(detect_image, "PersonDetector", _StubDetector)
    monkeypatch.setattr(
        sys, "argv", ["detect_image.py", "--input", str(image_path), "--output", str(out_path)]
    )
    detect_image.main()
    assert out_path.is_file() and out_path.stat().st_size > 0

    bad_image = tmp_path / "corrupt.jpg"
    bad_image.write_bytes(b"not an image")
    monkeypatch.setattr(sys, "argv", ["detect_image.py", "--input", str(bad_image)])
    with pytest.raises(ValueError, match="decode"):
        detect_image.main()

    monkeypatch.setattr(sys, "argv", ["detect_image.py", "--input", str(tmp_path / "missing.jpg")])
    with pytest.raises(FileNotFoundError):
        detect_image.main()


@pytest.mark.integration
def test_detect_and_track_video_cli_main(
    tmp_path: Path,
    short_video: Path,
    fake_detector_factory: Callable[..., object],
    fake_tracker_factory: Callable[..., object],
    tracked_person_factory: Callable[..., TrackedPerson],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    det_out = tmp_path / "det.mp4"
    monkeypatch.setattr(
        detect_video, "PersonDetector", lambda **_kw: fake_detector_factory([Detection(4, 4, 20, 30, 0.9)])
    )
    monkeypatch.setattr(
        sys, "argv", ["detect_video.py", "--input", str(short_video), "--output", str(det_out)]
    )
    detect_video.main()
    assert det_out.is_file() and det_out.stat().st_size > 0

    trk_out = tmp_path / "trk.mp4"
    frames = [[tracked_person_factory(track_id=1)] for _ in range(5)]
    monkeypatch.setattr(track_video, "PersonTracker", lambda **_kw: fake_tracker_factory(frames))
    monkeypatch.setattr(
        sys, "argv", ["track_video.py", "--input", str(short_video), "--output", str(trk_out)]
    )
    track_video.main()
    assert trk_out.is_file() and trk_out.stat().st_size > 0


@pytest.mark.integration
def test_count_line_crossing_and_monitor_zones_cli_main(
    tmp_path: Path,
    video_factory: Callable[..., Path],
    fake_tracker_factory: Callable[..., object],
    tracked_person_factory: Callable[..., TrackedPerson],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = video_factory(filename="flow.mp4", frames=6, fps=10.0)
    frames = [
        [tracked_person_factory(track_id=1, center_x=64, bottom_y=20)],
        [tracked_person_factory(track_id=1, center_x=64, bottom_y=35)],
        [tracked_person_factory(track_id=1, center_x=64, bottom_y=55)],
        [tracked_person_factory(track_id=1, center_x=64, bottom_y=75)],
        [tracked_person_factory(track_id=1, center_x=64, bottom_y=85)],
        [tracked_person_factory(track_id=1, center_x=64, bottom_y=90)],
    ]
    flow_out = tmp_path / "flow_out.mp4"
    monkeypatch.setattr(
        count_line_crossing, "PersonTracker", lambda **_kw: fake_tracker_factory(frames)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["count_line_crossing.py", "--input", str(clip), "--line-y", "48", "--output", str(flow_out)],
    )
    count_line_crossing.main()
    assert flow_out.is_file() and flow_out.stat().st_size > 0

    zones_path = tmp_path / "zones.json"
    zones_path.write_text(
        json.dumps({"zones": [{"name": "A", "capacity": 1, "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}]}),
        encoding="utf-8",
    )
    zone_out = tmp_path / "zone_out.mp4"
    monkeypatch.setattr(monitor_zones, "PersonTracker", lambda **_kw: fake_tracker_factory(frames))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "monitor_zones.py",
            "--input",
            str(clip),
            "--zones",
            str(zones_path),
            "--output",
            str(zone_out),
        ],
    )
    monitor_zones.main()
    assert zone_out.is_file()
    assert (tmp_path / "zone_out_occupancy.csv").is_file()
    assert (tmp_path / "zone_out_alerts.csv").is_file()


@pytest.mark.integration
def test_analyze_crowd_density_cli_image_and_video(
    tmp_path: Path, short_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeCSRNetCounter:
        def __init__(self, _checkpoint: Path, device: str | None = None) -> None:
            self.device = device or "cpu"

        def predict_rgb(self, rgb: np.ndarray):
            return SimpleNamespace(
                count=12.0,
                density_map=np.full((8, 8), 12.0 / 64.0, dtype=np.float32),
                image_rgb=rgb,
            )

    monkeypatch.setattr(analyze_crowd_density, "CSRNetCounter", _FakeCSRNetCounter)

    img_path = tmp_path / "crowd.jpg"
    cv2.imwrite(str(img_path), np.zeros((64, 64, 3), dtype=np.uint8))
    img_out = tmp_path / "img_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_crowd_density.py",
            "--mode",
            "image",
            "--input",
            str(img_path),
            "--output-dir",
            str(img_out),
        ],
    )
    analyze_crowd_density.main()
    assert (img_out / "density_analysis.json").is_file()
    assert (img_out / "density_overlay.jpg").is_file()

    vid_out = tmp_path / "vid_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_crowd_density.py",
            "--mode",
            "video",
            "--input",
            str(short_video),
            "--output-dir",
            str(vid_out),
            "--sample-every",
            "2",
        ],
    )
    analyze_crowd_density.main()
    assert (vid_out / "density_counts.csv").is_file()
    assert (vid_out / "density_trend.png").is_file()
