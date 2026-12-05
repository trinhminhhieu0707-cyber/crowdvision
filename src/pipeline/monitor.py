from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2

from src.counting.flow_video import draw_flow_overlay
from src.counting.line_counter import CrossingCounts, LineCounter
from src.counting.zone_monitor import Zone, ZoneOccupancyTracker, _write_csv, draw_zones
from src.tracking.tracker import Tracker, draw_tracks
from src.video_io import open_video, open_writer

OCCUPANCY_CSV_FIELDS = [
    "frame",
    "timestamp_seconds",
    "zone",
    "occupancy",
    "capacity",
    "occupancy_rate_percent",
    "status",
]
ALERT_CSV_FIELDS = [
    "frame",
    "timestamp_seconds",
    "first_exceeded_frame",
    "zone",
    "occupancy",
    "capacity",
    "message",
]


@dataclass(frozen=True)
class MonitorVideoSummary:
    """Summary returned by the single-pass video monitoring pipeline."""

    input_path: Path
    output_path: Path
    processed_frames: int
    source_fps: float
    average_processing_fps: float
    counts: CrossingCounts
    zone_csv_path: Path | None = None
    zone_alerts_path: Path | None = None
    final_occupancy: dict[str, int] | None = None


def process_monitoring_video(
    tracker: Tracker,
    input_path: str | Path,
    output_path: str | Path,
    *,
    line_y: int | None = None,
    line_x: int | None = None,
    crossing_margin: int = 12,
    zones: list[Zone] | None = None,
    near_full_ratio: float = 0.8,
    alert_min_seconds: float = 1.0,
    alert_clear_seconds: float = 1.0,
    start_second: float = 0.0,
    end_second: float | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> MonitorVideoSummary:
    """Run YOLO+ByteTrack once per frame and update line-crossing and/or zone occupancy.

    When ``zones`` is provided and non-empty, per-frame occupancy and alert events are
    written to ``<output_path.stem>_zones.csv`` and ``<output_path.stem>_alerts.csv`` in
    ``output_path.parent`` and returned via ``zone_csv_path`` and ``zone_alerts_path``.
    """
    if line_y is not None and line_x is not None:
        raise ValueError("Provide at most one of line_y or line_x, not both.")

    has_line = line_y is not None or line_x is not None
    has_zones = bool(zones)
    if not has_line and not has_zones:
        raise ValueError("Provide at least a counting line (line_y or line_x) or zones.")

    input_path = Path(input_path)
    output_path = Path(output_path)

    with open_video(input_path) as (capture, info):
        width, height, source_fps = info.width, info.height, info.fps
        if line_y is not None and not 0 <= line_y < height:
            raise ValueError(f"line_y must be between 0 and {height - 1} for this video.")
        if line_x is not None and not 0 <= line_x < width:
            raise ValueError(f"line_x must be between 0 and {width - 1} for this video.")
        if start_second < 0 or (end_second is not None and end_second <= start_second):
            raise ValueError("Use start_second >= 0 and end_second > start_second.")

        start_frame = int(round(start_second * source_fps))
        end_frame = int(round(end_second * source_fps)) if end_second is not None else info.frame_count
        if start_frame >= info.frame_count or end_frame <= start_frame:
            raise ValueError("Selected time range contains no video frames.")

        total_target_frames = max(1, min(end_frame, info.frame_count) - start_frame)
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        counter = LineCounter(line_y=line_y, line_x=line_x, crossing_margin=crossing_margin) if has_line else None
        zone_tracker = (
            ZoneOccupancyTracker(
                zones,  # type: ignore[arg-type]
                source_fps,
                near_full_ratio=near_full_ratio,
                alert_min_seconds=alert_min_seconds,
                alert_clear_seconds=alert_clear_seconds,
            )
            if has_zones
            else None
        )

        tracker.reset()

        processed_frames = 0
        total_processing_seconds = 0.0
        with open_writer(output_path, source_fps, (width, height)) as writer:
            while True:
                ok, frame = capture.read()
                if not ok or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) > end_frame:
                    break

                started_at = perf_counter()
                tracks = tracker.track(frame)
                counts = counter.update(tracks) if counter is not None else CrossingCounts(0, 0)
                occupants = (
                    zone_tracker.update(tracks, width, height, processed_frames, processed_frames / source_fps)
                    if zone_tracker is not None
                    else None
                )
                annotated = draw_tracks(frame, tracks)
                elapsed_seconds = perf_counter() - started_at
                total_processing_seconds += elapsed_seconds
                processed_frames += 1

                if counter is not None:
                    draw_flow_overlay(annotated, line_y, line_x, counts, elapsed_seconds)
                if zone_tracker is not None and occupants is not None:
                    draw_zones(annotated, zones, occupants, near_full_ratio)  # type: ignore[arg-type]

                writer.write(annotated)
                if progress_callback is not None:
                    progress_callback(processed_frames, total_target_frames)

    zone_csv_path: Path | None = None
    zone_alerts_path: Path | None = None
    final_occupancy: dict[str, int] | None = None
    if zone_tracker is not None:
        zone_csv_path = output_path.with_name(f"{output_path.stem}_zones.csv")
        zone_alerts_path = output_path.with_name(f"{output_path.stem}_alerts.csv")
        _write_csv(zone_csv_path, zone_tracker.occupancy_rows, OCCUPANCY_CSV_FIELDS)
        _write_csv(zone_alerts_path, zone_tracker.alert_rows, ALERT_CSV_FIELDS)
        final_occupancy = zone_tracker.final_occupancy

    return MonitorVideoSummary(
        input_path=input_path,
        output_path=output_path,
        processed_frames=processed_frames,
        source_fps=source_fps,
        average_processing_fps=(
            processed_frames / total_processing_seconds if total_processing_seconds > 0 else 0.0
        ),
        counts=counter.counts if counter is not None else CrossingCounts(0, 0),
        zone_csv_path=zone_csv_path,
        zone_alerts_path=zone_alerts_path,
        final_occupancy=final_occupancy,
    )

