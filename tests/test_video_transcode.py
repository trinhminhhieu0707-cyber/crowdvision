from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import pytest

from src.video_transcode import ensure_browser_playable


def test_ensure_browser_playable_converts_mp4v_to_h264(short_video: Path, tmp_path: Path) -> None:
    source = tmp_path / "clip.mp4"
    shutil.copy2(short_video, source)

    converted = ensure_browser_playable(source)

    assert converted != source
    assert converted.is_file()
    assert converted.name == "clip_h264.mp4"

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    probe = subprocess.run([ffmpeg_exe, "-i", str(converted)], capture_output=True, text=True, check=False)
    video_lines = [line for line in probe.stderr.splitlines() if "Video:" in line]
    assert video_lines
    assert "h264" in video_lines[0].lower()
    assert "yuv420p" in video_lines[0].lower()

    cap = cv2.VideoCapture(str(converted))
    try:
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 128
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 96
    finally:
        cap.release()


def test_ensure_browser_playable_falls_back_when_ffmpeg_missing_or_fails(
    short_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    shutil.copy2(short_video, source)

    monkeypatch.setattr("src.video_transcode._get_ffmpeg_exe", lambda: (_ for _ in ()).throw(RuntimeError("no ffmpeg")))
    assert ensure_browser_playable(source) == source

    monkeypatch.setattr("src.video_transcode._get_ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(
        "src.video_transcode.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=["ffmpeg"], returncode=1, stdout="", stderr="encode failed"),
    )
    assert ensure_browser_playable(source) == source
    assert not (tmp_path / "clip_h264.mp4").exists()

    missing = tmp_path / "does_not_exist.mp4"
    assert ensure_browser_playable(missing) == missing

