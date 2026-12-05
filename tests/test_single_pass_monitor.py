from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.counting.flow_video import process_flow_video
from src.counting.line_counter import CrossingCounts
from src.counting.zone_monitor import Zone, process_zone_video
from src.pipeline import MonitorVideoSummary, process_monitoring_video
from src.tracking.tracker import TrackedPerson


class _CountingTracker:
    """FakeTracker that records reset() and per-frame track() calls."""

    def __init__(self, frames: list[list[TrackedPerson]]) -> None:
        self._frames = frames
        self.reset_calls = 0
        self.track_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1
        self.track_calls = 0

    def track(self, frame: np.ndarray) -> list[TrackedPerson]:
        del frame
        index = self.track_calls
        self.track_calls += 1
        if index < len(self._frames):
            return list(self._frames[index])
        return []


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _make_video(path: Path, frame_count: int = 8, fps: float = 10.0, width: int = 128, height: int = 96) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    for i in range(frame_count):
        frame = np.full((height, width, 3), i * 15 % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_differential_single_pass_matches_flow_and_zone_videos(
    tmp_path: Path,
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    video_path = _make_video(tmp_path / "gate.mp4", frame_count=8, fps=2.0)
    zones = [
        Zone(name="Gate", polygon=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), capacity=1),
    ]
    # Person 1 crosses downward across line_y=48; person 2 stays inside zone to trigger over-capacity (2/1).
    scripted_frames = [
        [tracked_person_factory(track_id=1, center_x=40, bottom_y=20), tracked_person_factory(track_id=2, center_x=90, bottom_y=30)],
        [tracked_person_factory(track_id=1, center_x=40, bottom_y=35), tracked_person_factory(track_id=2, center_x=90, bottom_y=30)],
        [tracked_person_factory(track_id=1, center_x=40, bottom_y=65), tracked_person_factory(track_id=2, center_x=90, bottom_y=30)],
        [tracked_person_factory(track_id=1, center_x=40, bottom_y=70), tracked_person_factory(track_id=2, center_x=90, bottom_y=30)],
        [tracked_person_factory(track_id=1, center_x=40, bottom_y=72)],
        [tracked_person_factory(track_id=1, center_x=40, bottom_y=72)],
        [tracked_person_factory(track_id=1, center_x=40, bottom_y=25)],  # crosses back upward -> OUT
        [tracked_person_factory(track_id=1, center_x=40, bottom_y=20)],
    ]

    flow_summary = process_flow_video(
        _CountingTracker(scripted_frames),
        video_path,
        tmp_path / "flow.mp4",
        line_y=48,
        crossing_margin=6,
    )
    zone_summary = process_zone_video(
        _CountingTracker(scripted_frames),
        video_path,
        tmp_path / "zone.mp4",
        zones,
        near_full_ratio=0.8,
        alert_min_seconds=0.5,
        alert_clear_seconds=0.5,
    )

    single_tracker = _CountingTracker(scripted_frames)
    single_summary = process_monitoring_video(
        single_tracker,
        video_path,
        tmp_path / "monitor.mp4",
        line_y=48,
        crossing_margin=6,
        zones=zones,
        near_full_ratio=0.8,
        alert_min_seconds=0.5,
        alert_clear_seconds=0.5,
    )

    assert isinstance(single_summary, MonitorVideoSummary)
    assert single_tracker.reset_calls == 1
    assert single_tracker.track_calls == single_summary.processed_frames == 8

    assert single_summary.counts == flow_summary.counts
    assert single_summary.processed_frames == flow_summary.processed_frames
    assert single_summary.final_occupancy == zone_summary.final_occupancy

    assert single_summary.zone_csv_path == tmp_path / "monitor_zones.csv"
    assert single_summary.zone_alerts_path == tmp_path / "monitor_alerts.csv"
    assert _read_csv(single_summary.zone_csv_path) == _read_csv(zone_summary.csv_path)
    assert _read_csv(single_summary.zone_alerts_path) == _read_csv(zone_summary.alerts_path)


def test_differential_time_range_matches_flow_video_and_frame_boundaries(
    tmp_path: Path,
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    # 5 frames at 10 fps -> frame indices 0..4 (timestamps 0.0..0.4).
    video_path = _make_video(tmp_path / "segment.mp4", frame_count=5, fps=10.0)
    scripted_frames = [
        [tracked_person_factory(track_id=1, center_x=64, bottom_y=20)],  # frame 0 (round(0.2*10)=2 skips this)
        [tracked_person_factory(track_id=1, center_x=64, bottom_y=70)],  # frame 1
        [tracked_person_factory(track_id=1, center_x=64, bottom_y=20)],  # frame 2
        [tracked_person_factory(track_id=1, center_x=64, bottom_y=75)],  # frame 3 -> IN
        [tracked_person_factory(track_id=1, center_x=64, bottom_y=75)],  # frame 4
    ]

    flow_seg = process_flow_video(
        _CountingTracker(scripted_frames),
        video_path,
        tmp_path / "flow_seg.mp4",
        line_x=64,
        start_second=0.2,
        end_second=0.4,
    )
    single_seg = process_monitoring_video(
        _CountingTracker(scripted_frames),
        video_path,
        tmp_path / "monitor_seg.mp4",
        line_x=64,
        start_second=0.2,
        end_second=0.4,
    )
    assert single_seg.processed_frames == flow_seg.processed_frames == 2
    assert single_seg.counts == flow_seg.counts

    # Boundary right at end of video: start_second=0.5 -> round(0.5*10)=5 == frame_count -> error.
    with pytest.raises(ValueError, match="no video frames"):
        process_monitoring_video(
            _CountingTracker(scripted_frames),
            video_path,
            tmp_path / "empty_seg.mp4",
            line_y=48,
            start_second=0.5,
        )


def test_option_combinations_and_csv_naming(
    short_video: Path,
    tmp_path: Path,
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    frames = [[tracked_person_factory(track_id=1, center_x=64, bottom_y=20 + i * 15)] for i in range(5)]
    zone = [Zone(name="Hall", polygon=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), capacity=3)]

    # 1. Neither line nor zones -> ValueError
    with pytest.raises(ValueError, match="at least"):
        process_monitoring_video(_CountingTracker(frames), short_video, tmp_path / "none.mp4")

    # 2. Both line_y and line_x -> ValueError
    with pytest.raises(ValueError, match="not both"):
        process_monitoring_video(_CountingTracker(frames), short_video, tmp_path / "both.mp4", line_y=48, line_x=64)

    # 3. Only line_y
    only_y = process_monitoring_video(_CountingTracker(frames), short_video, tmp_path / "only_y.mp4", line_y=48)
    assert only_y.counts == CrossingCounts(entered=1, exited=0)
    assert only_y.zone_csv_path is None
    assert only_y.zone_alerts_path is None
    assert only_y.final_occupancy is None

    # 4. Only line_x
    only_x = process_monitoring_video(_CountingTracker(frames), short_video, tmp_path / "only_x.mp4", line_x=30)
    assert only_x.counts == CrossingCounts(entered=0, exited=0)
    assert only_x.zone_csv_path is None

    # 5. Only zones -> counts = 0, <stem>_zones.csv & <stem>_alerts.csv written
    only_zones = process_monitoring_video(_CountingTracker(frames), short_video, tmp_path / "only_z.mp4", zones=zone)
    assert only_zones.counts == CrossingCounts(entered=0, exited=0)
    assert only_zones.zone_csv_path == tmp_path / "only_z_zones.csv"
    assert only_zones.zone_alerts_path == tmp_path / "only_z_alerts.csv"
    assert only_zones.zone_csv_path.is_file()
    assert only_zones.zone_alerts_path.is_file()
    assert only_zones.final_occupancy == {"Hall": 1}


def test_boundary_validation_and_progress_callback_cancellation(
    short_video: Path,
    tmp_path: Path,
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    frames = [[tracked_person_factory(track_id=1, center_x=64, bottom_y=48)] for _ in range(5)]
    tracker = _CountingTracker(frames)

    with pytest.raises(ValueError, match="line_y"):
        process_monitoring_video(tracker, short_video, tmp_path / "bad_y.mp4", line_y=96)

    with pytest.raises(ValueError, match="line_x"):
        process_monitoring_video(tracker, short_video, tmp_path / "bad_x.mp4", line_x=128)

    with pytest.raises(ValueError, match="start_second"):
        process_monitoring_video(tracker, short_video, tmp_path / "bad_time.mp4", line_y=48, start_second=0.4, end_second=0.2)

    bad_video = tmp_path / "broken.mp4"
    bad_video.write_bytes(b"not a valid video")
    with pytest.raises(ValueError):
        process_monitoring_video(tracker, bad_video, tmp_path / "bad_out.mp4", line_y=48)

    # Monotonic progress callback
    progress_events: list[tuple[int, int]] = []
    summary = process_monitoring_video(
        tracker,
        short_video,
        tmp_path / "prog.mp4",
        line_y=48,
        progress_callback=lambda done, total: progress_events.append((done, total)),
    )
    assert summary.processed_frames == 5
    assert progress_events == [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]

    # Mid-run cancellation via progress_callback
    class _Cancelled(RuntimeError):
        pass

    def _cancel_at_two(done: int, _total: int) -> None:
        if done >= 2:
            raise _Cancelled("cancelled by user")

    with pytest.raises(_Cancelled, match="cancelled by user"):
        process_monitoring_video(tracker, short_video, tmp_path / "cancel.mp4", line_y=48, progress_callback=_cancel_at_two)

