from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from src.counting.flow_video import process_flow_video
from src.counting.line_counter import LineCounter
from src.counting.zone_monitor import Zone, assign_tracks, load_zones, process_zone_video
from src.tracking.tracker import TrackedPerson


# --- LineCounter vertical line, boundary, multi-track & constructor validation ---


def test_line_counter_vertical_line_rightward_in_leftward_out(
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    counter = LineCounter(line_x=200, crossing_margin=5)
    counter.update(
        [
            tracked_person_factory(track_id=1, center_x=180, bottom_y=100),
            tracked_person_factory(track_id=2, center_x=220, bottom_y=100),
        ]
    )
    counts = counter.update(
        [
            tracked_person_factory(track_id=1, center_x=220, bottom_y=100),
            tracked_person_factory(track_id=2, center_x=180, bottom_y=100),
        ]
    )

    assert (counts.entered, counts.exited, counts.total, counts.net) == (1, 1, 2, 0)


def test_line_counter_margin_zero_and_person_standing_exactly_on_line(
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    counter = LineCounter(line_y=100, crossing_margin=0)
    counter.update([tracked_person_factory(track_id=1, bottom_y=99)])

    on_line = counter.update([tracked_person_factory(track_id=1, bottom_y=100)])
    assert (on_line.entered, on_line.exited) == (0, 0)

    crossed = counter.update([tracked_person_factory(track_id=1, bottom_y=101)])
    assert (crossed.entered, crossed.exited) == (1, 0)


def test_line_counter_multiple_people_crossing_simultaneously(
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    counter = LineCounter(line_y=100, crossing_margin=5)
    counter.update(
        [
            tracked_person_factory(track_id=1, bottom_y=80),
            tracked_person_factory(track_id=2, bottom_y=85),
            tracked_person_factory(track_id=3, bottom_y=120),
        ]
    )
    counts = counter.update(
        [
            tracked_person_factory(track_id=1, bottom_y=120),
            tracked_person_factory(track_id=2, bottom_y=125),
            tracked_person_factory(track_id=3, bottom_y=80),
        ]
    )

    assert (counts.entered, counts.exited, counts.total) == (2, 1, 3)


def test_line_counter_exact_idle_boundary(
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    # Seen at frame 1; absent for max_idle_frames (frames 2-4), returns on frame 5:
    # _forget_idle_tracks runs after updating _last_seen, so frame 5 still counts it.
    kept_counter = LineCounter(line_y=100, crossing_margin=5, max_idle_frames=3)
    kept_counter.update([tracked_person_factory(track_id=1, bottom_y=80)])
    for _ in range(3):
        kept_counter.update([])
    kept_counts = kept_counter.update([tracked_person_factory(track_id=1, bottom_y=120)])
    assert kept_counts.entered == 1

    # Absent for max_idle_frames + 1 (frames 2-5): forgotten at end of frame 5 (cutoff=5-3=2 > 1).
    forgotten_counter = LineCounter(line_y=100, crossing_margin=5, max_idle_frames=3)
    forgotten_counter.update([tracked_person_factory(track_id=1, bottom_y=80)])
    for _ in range(4):
        forgotten_counter.update([])
    forgotten_counts = forgotten_counter.update([tracked_person_factory(track_id=1, bottom_y=120)])
    assert forgotten_counts.entered == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"line_y": 10, "line_x": 10},
        {"line_y": -1},
        {"line_x": -5},
        {"line_y": 10, "crossing_margin": -1},
        {"line_y": 10, "max_idle_frames": 0},
    ],
)
def test_line_counter_rejects_invalid_init_args(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        LineCounter(**kwargs)  # type: ignore[arg-type]


# --- FlowVideo vertical clip segment & error inputs ---


@pytest.mark.integration
def test_flow_video_vertical_line_with_time_segment(
    tmp_path: Path,
    video_factory: Callable[..., Path],
    fake_tracker_factory: Callable[..., object],
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    clip = video_factory(filename="segment.mp4", frames=20, fps=10.0, size=(128, 96))
    # Only frames 5..14 (10 frames) are processed when start_second=0.5, end_second=1.5.
    xs = np.linspace(20, 100, 10)
    frames = [[tracked_person_factory(track_id=1, center_x=int(x), bottom_y=80)] for x in xs]
    tracker = fake_tracker_factory(frames)
    output_path = tmp_path / "flow_x.mp4"

    summary = process_flow_video(
        tracker,  # type: ignore[arg-type]
        clip,
        output_path,
        line_x=64,
        crossing_margin=4,
        start_second=0.5,
        end_second=1.5,
    )

    assert summary.counts.entered == 1
    assert summary.counts.exited == 0
    assert 9 <= summary.processed_frames <= 11
    assert output_path.is_file() and output_path.stat().st_size > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"line_x": 128},
        {"line_x": -1},
        {"line_y": 48, "line_x": 64},
        {"line_y": 48, "start_second": -0.5},
        {"line_y": 48, "start_second": 0.5, "end_second": 0.5},
        {"line_y": 48, "start_second": 0.8, "end_second": 0.2},
        {"line_y": 48, "start_second": 5.0},
    ],
)
def test_flow_video_rejects_invalid_line_or_time_range(
    tmp_path: Path,
    short_video: Path,
    fake_tracker_factory: Callable[..., object],
    kwargs: dict[str, float | int],
) -> None:
    with pytest.raises(ValueError):
        process_flow_video(
            fake_tracker_factory([]),  # type: ignore[arg-type]
            short_video,
            tmp_path / "out.mp4",
            **kwargs,  # type: ignore[arg-type]
        )


def test_flow_video_rejects_zero_frame_video(
    tmp_path: Path,
    video_factory: Callable[..., Path],
    fake_tracker_factory: Callable[..., object],
    capfd: pytest.CaptureFixture[str],
) -> None:
    empty_video = video_factory(filename="empty.mp4", frames=0, fps=10.0, size=(128, 96))

    with pytest.raises(ValueError, match="could not open|no video frames"):
        process_flow_video(fake_tracker_factory([]), empty_video, tmp_path / "out.mp4", line_y=48)  # type: ignore[arg-type]
    capfd.readouterr()


# --- ZoneMonitor boundaries, config validation & near-full ratios ---


def test_assign_tracks_counts_point_on_polygon_edge_as_inside(
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    zone = Zone("square", ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)), capacity=5)
    # On 101x101 image: 0.5 * (101 - 1) = 50 -> right/bottom edge at x=50, y=50.
    on_edge = tracked_person_factory(track_id=1, center_x=50, bottom_y=50)
    outside = tracked_person_factory(track_id=2, center_x=51, bottom_y=50)

    assigned = assign_tracks([on_edge, outside], [zone], width=101, height=101)

    assert assigned["square"] == {1}


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"zones": []},
        {"zones": [{"name": "   ", "polygon": [[0, 0], [1, 0], [1, 1]], "capacity": 5}]},
        {
            "zones": [
                {"name": "Zone A", "polygon": [[0, 0], [1, 0], [1, 1]], "capacity": 5},
                {"name": "Zone A", "polygon": [[0, 0], [0, 1], [1, 1]], "capacity": 5},
            ]
        },
        {"zones": [{"name": "a", "polygon": [[0, 0], [1.1, 0], [1, 1]], "capacity": 5}]},
        {"zones": [{"name": "a", "polygon": [[-0.1, 0], [1, 0], [1, 1]], "capacity": 5}]},
        {"zones": [{"name": "a", "polygon": [[0, 0], [1, 0], [1, 1]], "capacity": 0}]},
        {"zones": [{"name": "a", "polygon": [[0, 0], [1, 0], [1, 1]], "capacity": -3}]},
        {"zones": [{"name": "a", "polygon": [[0, 0], [1, 0], [1, 1]], "capacity": True}]},
        {"zones": [{"name": "a", "polygon": [[0, 0], [1, 0], [1, 1]], "capacity": 2.5}]},
        {"zones": [{"name": "a", "polygon": [[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]], "capacity": 5}]},
    ],
)
def test_load_zones_rejects_invalid_configs(tmp_path: Path, payload: object) -> None:
    path = tmp_path / "zones.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        load_zones(path)


def test_load_zones_rejects_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_zones(path)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("near_full_ratio", "counts", "expected_statuses"),
    [
        (0.8, [7, 8, 10, 11], ["normal", "near_full", "near_full", "over_capacity"]),
        (0.9, [8, 9, 10, 11], ["normal", "near_full", "near_full", "over_capacity"]),
    ],
)
def test_zone_status_boundaries_for_near_full_ratios(
    tmp_path: Path,
    video_factory: Callable[..., Path],
    fake_tracker_factory: Callable[..., object],
    tracked_person_factory: Callable[..., TrackedPerson],
    near_full_ratio: float,
    counts: list[int],
    expected_statuses: list[str],
) -> None:
    zone = Zone("hall", ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), capacity=10)
    clip = video_factory(filename=f"zone_{near_full_ratio}.mp4", frames=len(counts), fps=10.0)
    scripted = [[tracked_person_factory(track_id=i + 1, center_x=20 + i * 5, bottom_y=50) for i in range(c)] for c in counts]
    tracker = fake_tracker_factory(scripted)

    summary = process_zone_video(
        tracker,  # type: ignore[arg-type]
        clip,
        tmp_path / f"out_{near_full_ratio}.mp4",
        [zone],
        near_full_ratio=near_full_ratio,
    )

    with summary.csv_path.open(encoding="utf-8") as handle:
        statuses = [row["status"] for row in csv.DictReader(handle)]
    assert statuses == expected_statuses


@pytest.mark.parametrize(
    ("zones", "kwargs"),
    [
        ([], {}),
        ([Zone("z", ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)), 5)], {"near_full_ratio": 0.0}),
        ([Zone("z", ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)), 5)], {"near_full_ratio": 1.1}),
        ([Zone("z", ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)), 5)], {"alert_min_seconds": -0.1}),
        ([Zone("z", ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)), 5)], {"alert_clear_seconds": -0.1}),
    ],
)
def test_process_zone_video_validates_arguments(
    tmp_path: Path,
    short_video: Path,
    fake_tracker_factory: Callable[..., object],
    zones: list[Zone],
    kwargs: dict[str, float],
) -> None:
    with pytest.raises(ValueError):
        process_zone_video(
            fake_tracker_factory([]),  # type: ignore[arg-type]
            short_video,
            tmp_path / "out.mp4",
            zones,
            **kwargs,
        )
