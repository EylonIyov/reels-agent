"""ffmpeg / ffprobe helpers: audio extraction and frame sampling.

Blocking subprocess work, wrapped in async entry points at the bottom.
"""

from __future__ import annotations

import base64
import json
import logging
import shutil
import subprocess
from pathlib import Path

import anyio

from app.errors import ConfigurationError

logger = logging.getLogger(__name__)

_TIMEOUT = 120


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _require_ffmpeg() -> None:
    if not ffmpeg_available():
        raise ConfigurationError(
            "ffmpeg and ffprobe must be installed and on PATH for audio/frame analysis."
        )


def _run(cmd: list[str]) -> subprocess.CompletedProcess[bytes]:
    logger.debug("running: %s", " ".join(cmd))
    return subprocess.run(cmd, capture_output=True, timeout=_TIMEOUT, check=False)


def _probe_sync(video_path: str) -> dict:
    _require_ffmpeg()
    proc = _run(
        [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            video_path,
        ]
    )
    if proc.returncode != 0:
        logger.warning("ffprobe failed on %s: %s", video_path, proc.stderr.decode(errors="replace"))
        return {}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}


def _has_audio_stream_sync(video_path: str) -> bool:
    probe = _probe_sync(video_path)
    return any(s.get("codec_type") == "audio" for s in probe.get("streams", []))


def _duration_sync(video_path: str) -> float:
    probe = _probe_sync(video_path)
    try:
        return float(probe.get("format", {}).get("duration", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _extract_audio_sync(video_path: str, out_path: Path) -> Path | None:
    """Downmix to mono 16kHz WAV — what speech-to-text wants, and much smaller."""
    _require_ffmpeg()
    if not _has_audio_stream_sync(video_path):
        return None

    proc = _run(
        [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(out_path),
        ]
    )
    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        logger.warning("audio extraction failed: %s", proc.stderr.decode(errors="replace")[-500:])
        return None
    return out_path


def _sample_frames_sync(
    video_path: str, out_dir: Path, num_frames: int
) -> list[tuple[float, str]]:
    """Grab ``num_frames`` evenly-spaced JPEGs, returned as (timestamp, base64).

    Even spacing rather than ffmpeg scene detection: seeking to known offsets gives us
    exact timestamps to cite in evidence, and is deterministic enough to unit-test.
    Scene detection samples slightly better frames but makes timestamps awkward to
    recover — not worth it while coverage is the thing that matters.
    """
    _require_ffmpeg()
    duration = _duration_sync(video_path)
    if duration <= 0:
        duration = 15.0  # unknown container duration; assume a short reel

    # Inset from both ends: the very first and last frames are often fades to black.
    span_start, span_end = duration * 0.05, duration * 0.95
    if num_frames == 1:
        timestamps = [duration / 2]
    else:
        step = (span_end - span_start) / (num_frames - 1)
        timestamps = [span_start + i * step for i in range(num_frames)]

    frames: list[tuple[float, str]] = []
    for i, ts in enumerate(timestamps):
        out_path = out_dir / f"frame_{i:02d}.jpg"
        proc = _run(
            [
                "ffmpeg", "-y",
                "-ss", f"{ts:.3f}",     # before -i = fast seek
                "-i", video_path,
                "-frames:v", "1",
                # Cap the long edge at 768px: enough to read signage, cheap to send.
                "-vf", "scale='min(768,iw)':-2",
                "-q:v", "3",
                str(out_path),
            ]
        )
        if proc.returncode != 0 or not out_path.exists():
            logger.debug("frame at %.2fs failed, skipping", ts)
            continue
        data = out_path.read_bytes()
        if data:
            frames.append((round(ts, 2), base64.b64encode(data).decode("ascii")))

    return frames


# ---------------------------------------------------------------------------
# Async entry points
# ---------------------------------------------------------------------------


async def has_audio_stream(video_path: str) -> bool:
    return await anyio.to_thread.run_sync(_has_audio_stream_sync, video_path)


async def get_duration(video_path: str) -> float:
    return await anyio.to_thread.run_sync(_duration_sync, video_path)


async def extract_audio(video_path: str, out_path: Path) -> Path | None:
    return await anyio.to_thread.run_sync(_extract_audio_sync, video_path, out_path)


async def sample_frames(
    video_path: str, out_dir: Path, num_frames: int
) -> list[tuple[float, str]]:
    return await anyio.to_thread.run_sync(_sample_frames_sync, video_path, out_dir, num_frames)
