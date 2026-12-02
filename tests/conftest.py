from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from src.detection.detector import Detection
from src.tracking.tracker import TrackedPerson
from src.video_io import open_writer


class FakeDetector:
    """Stub detector implementing the Detector protocol without loading YOLO weights."""

    def __init__(self, detections_per_call: list[list[Detection]] | list[Detection] | None = None) -> None:
        self._detections_per_call = detections_per_call
        self.calls: list[tuple[int, ...]] = []

    def detect(self, image: np.ndarray) -> list[Detection]:
        self.calls.append(image.shape)
        if not self._detections_per_call:
            return []
        if isinstance(self._detections_per_call[0], list):
            index = min(len(self.calls) - 1, len(self._detections_per_call) - 1)
            return list(self._detections_per_call[index])  # type: ignore[arg-type]
        return list(self._detections_per_call)  # type: ignore[arg-type]


class FakeTracker:
    """Stub tracker implementing the Tracker protocol with scripted per-frame tracks."""

    def __init__(self, frames: list[list[TrackedPerson]] | None = None) -> None:
        self._frames = frames if frames is not None else []
        self.frame_index = 0
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1
        self.frame_index = 0

    def track(self, frame: np.ndarray) -> list[TrackedPerson]:
        if not self._frames:
            return []
        index = min(self.frame_index, len(self._frames) - 1)
        self.frame_index += 1
        return list(self._frames[index])


@pytest.fixture
def frame_factory() -> Callable[..., np.ndarray]:
    """Return a factory that builds synthetic uint8 BGR/RGB frames."""

    def _make(height: int = 96, width: int = 128, channels: int = 3, fill: int = 0) -> np.ndarray:
        return np.full((height, width, channels), fill, dtype=np.uint8)

    return _make


@pytest.fixture
def blank_frame(frame_factory: Callable[..., np.ndarray]) -> np.ndarray:
    """Default 96x128 synthetic black frame."""
    return frame_factory()


@pytest.fixture
def tracked_person_factory() -> Callable[..., TrackedPerson]:
    """Return a factory creating TrackedPerson boxes anchored by bottom-center footpoint."""

    def _make(
        track_id: int = 1,
        center_x: int = 64,
        bottom_y: int = 90,
        box_width: int = 20,
        box_height: int = 40,
        confidence: float = 0.9,
    ) -> TrackedPerson:
        half_w = box_width // 2
        return TrackedPerson(
            track_id=track_id,
            x1=center_x - half_w,
            y1=bottom_y - box_height,
            x2=center_x - half_w + box_width,
            y2=bottom_y,
            confidence=confidence,
        )

    return _make


@pytest.fixture
def video_factory(tmp_path: Path) -> Callable[..., Path]:
    """Return a factory that writes a short synthetic MP4 clip into tmp_path."""

    def _make(
        filename: str = "sample.mp4",
        frames: int = 5,
        fps: float = 10.0,
        size: tuple[int, int] = (128, 96),
    ) -> Path:
        destination = tmp_path / filename
        width, height = size
        with open_writer(destination, fps, (width, height)) as writer:
            for _ in range(frames):
                writer.write(np.zeros((height, width, 3), dtype=np.uint8))
        return destination

    return _make


@pytest.fixture
def short_video(video_factory: Callable[..., Path]) -> Path:
    """Default 5-frame synthetic MP4 video clip at 10 FPS."""
    return video_factory()


@pytest.fixture
def fake_detector_factory() -> Callable[..., FakeDetector]:
    """Return a factory creating FakeDetector instances."""

    def _make(detections: list[list[Detection]] | list[Detection] | None = None) -> FakeDetector:
        return FakeDetector(detections)

    return _make


@pytest.fixture
def fake_tracker_factory() -> Callable[..., FakeTracker]:
    """Return a factory creating FakeTracker instances."""

    def _make(frames: list[list[TrackedPerson]] | None = None) -> FakeTracker:
        return FakeTracker(frames)

    return _make

