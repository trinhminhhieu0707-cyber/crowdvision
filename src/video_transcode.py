from __future__ import annotations

import subprocess
from pathlib import Path


def _get_ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def ensure_browser_playable(path: str | Path) -> Path:
    """Transcode an MP4 video to browser-compatible H.264 (yuv420p + faststart).

    Returns the transcoded file path on success, or falls back to the original ``path``
    without raising if ``imageio-ffmpeg`` is missing or transcoding fails.
    """
    source = Path(path)
    if not source.is_file():
        return source

    target = source.with_name(f"{source.stem}_h264.mp4")
    try:
        ffmpeg_exe = _get_ffmpeg_exe()
        completed = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(source),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(target),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except (ImportError, OSError, RuntimeError, subprocess.SubprocessError):
        target.unlink(missing_ok=True)
        return source

    if completed.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        target.unlink(missing_ok=True)
        return source
    return target
