from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.detection.detector import Detection, PersonDetector
from src.tracking.tracker import PersonTracker, TrackedPerson, process_tracking_video


class _FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._array

    def int(self) -> "_FakeTensor":
        return _FakeTensor(self._array.astype(int))


def _make_fake_yolo(names: dict[int, str], boxes: SimpleNamespace | None = None):
    class _FakeYOLO:
        def __init__(self, _weights: str) -> None:
            self.names = names
            self.predictor = object()

        def predict(self, **_kwargs):
            return [SimpleNamespace(boxes=boxes)]

        def track(self, **_kwargs):
            return [SimpleNamespace(boxes=boxes)]

    return _FakeYOLO


@pytest.mark.parametrize(
    ("confidence", "iou", "image_size"),
    [(-0.01, 0.45, 640), (1.01, 0.45, 640), (0.35, -0.1, 640), (0.35, 1.1, 640), (0.35, 0.45, 0)],
)
def test_person_detector_validates_init_params(
    confidence: float, iou: float, image_size: int
) -> None:
    with pytest.raises(ValueError):
        PersonDetector(
            confidence_threshold=confidence,
            iou_threshold=iou,
            image_size=image_size,
        )


def test_person_detector_detects_with_non_zero_person_class_id(monkeypatch: pytest.MonkeyPatch) -> None:
    boxes = SimpleNamespace(
        xyxy=_FakeTensor(np.array([[10.2, 20.4, 50.8, 90.6]], dtype=float)),
        conf=_FakeTensor(np.array([0.88])),
    )
    monkeypatch.setattr("src.detection.detector.YOLO", _make_fake_yolo({2: "person"}, boxes=boxes))

    detector = PersonDetector(weights="dummy.pt", confidence_threshold=0.4, iou_threshold=0.5)
    detections = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))

    assert detector.person_class_id == 2
    assert detections == [Detection(10, 20, 51, 91, pytest.approx(0.88))]


def test_person_detector_handles_missing_person_class_empty_boxes_and_bad_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.detection.detector.YOLO", _make_fake_yolo({0: "car"}))
    with pytest.raises(ValueError, match="person"):
        PersonDetector(weights="dummy.pt")

    monkeypatch.setattr("src.detection.detector.YOLO", _make_fake_yolo({0: "person"}, boxes=None))
    detector = PersonDetector(weights="dummy.pt")
    assert detector.detect(np.zeros((32, 32, 3), dtype=np.uint8)) == []

    with pytest.raises(ValueError, match="non-empty"):
        detector.detect(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        detector.detect(np.empty((0, 0, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    ("confidence", "iou", "image_size", "low_conf"),
    [
        (-0.1, 0.45, 640, 0.1),
        (1.2, 0.45, 640, 0.1),
        (0.35, -0.1, 640, 0.1),
        (0.35, 1.2, 640, 0.1),
        (0.35, 0.45, 0, 0.1),
        (0.35, 0.45, 640, -0.1),
        (0.35, 0.45, 640, 1.1),
    ],
)
def test_person_tracker_validates_init_params(
    confidence: float, iou: float, image_size: int, low_conf: float
) -> None:
    with pytest.raises(ValueError):
        PersonTracker(
            confidence_threshold=confidence,
            iou_threshold=iou,
            image_size=image_size,
            low_confidence_threshold=low_conf,
        )


def test_person_tracker_handles_missing_class_none_ids_and_bad_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.tracking.tracker.YOLO", _make_fake_yolo({0: "bicycle"}))
    with pytest.raises(ValueError, match="person"):
        PersonTracker(weights="dummy.pt")

    no_id_boxes = SimpleNamespace(
        xyxy=_FakeTensor(np.array([[0, 0, 10, 10]], dtype=float)),
        conf=_FakeTensor(np.array([0.9])),
        id=None,
    )
    monkeypatch.setattr("src.tracking.tracker.YOLO", _make_fake_yolo({0: "person"}, boxes=no_id_boxes))
    tracker = PersonTracker(weights="dummy.pt")

    assert tracker.track(np.zeros((32, 32, 3), dtype=np.uint8)) == []

    with pytest.raises(ValueError, match="non-empty"):
        tracker.track(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        tracker.track(np.empty((0, 0, 3), dtype=np.uint8))


@pytest.mark.integration
def test_process_tracking_video_resets_tracker_and_writes_mp4(
    tmp_path: Path,
    short_video: Path,
    fake_tracker_factory: Callable[..., object],
    tracked_person_factory: Callable[..., TrackedPerson],
) -> None:
    frames = [[tracked_person_factory(track_id=1)] for _ in range(5)]
    tracker = fake_tracker_factory(frames)
    output_path = tmp_path / "tracked.mp4"

    summary = process_tracking_video(tracker, short_video, output_path)  # type: ignore[arg-type]

    assert tracker.reset_calls == 1  # type: ignore[attr-defined]
    assert summary.processed_frames == 5
    assert summary.source_fps == pytest.approx(10.0)
    assert summary.average_processing_fps > 0
    assert output_path.is_file() and output_path.stat().st_size > 0
