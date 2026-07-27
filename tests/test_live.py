"""Live checks against real platforms and ffmpeg.

Excluded from the default run — these hit the network and are subject to platform
rate-limiting. Run explicitly:

    pytest -m live
"""

import tempfile
from pathlib import Path

import pytest

from app.models import DownloadedVideo
from app.services import ffmpeg, ytdlp

pytestmark = pytest.mark.live

TIKTOK_URL = "https://www.tiktok.com/@natgeo/video/7666917050908019982"


@pytest.fixture(scope="module")
def workdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="via_live_"))


@pytest.fixture(scope="module")
async def downloaded(workdir: Path) -> DownloadedVideo:
    """Download once for the whole module.

    Re-downloading per test gets us rate-limited by TikTok partway through the run,
    which then looks like a code failure rather than the throttling it is.
    """
    return await ytdlp.download(ytdlp.normalize_url(TIKTOK_URL), workdir)


async def test_fetch_real_tiktok_metadata() -> None:
    meta = await ytdlp.fetch_metadata(ytdlp.normalize_url(TIKTOK_URL))
    assert meta.platform == "tiktok"
    assert meta.uploader
    assert meta.caption
    assert meta.duration_seconds and meta.duration_seconds > 0


async def test_download_produces_a_real_file(downloaded: DownloadedVideo) -> None:
    assert Path(downloaded.path).exists()
    assert downloaded.filesize_bytes > 0
    assert downloaded.duration_seconds > 0


async def test_ytdlp_and_ffprobe_agree_on_audio(downloaded: DownloadedVideo) -> None:
    """ffprobe is the authority; yt-dlp's guess drives whether we bother extracting."""
    assert await ffmpeg.has_audio_stream(downloaded.path) == downloaded.has_audio_stream


async def test_sample_frames_from_real_video(
    downloaded: DownloadedVideo, workdir: Path
) -> None:
    frames = await ffmpeg.sample_frames(downloaded.path, workdir, 3)
    assert len(frames) == 3
    assert all(ts > 0 for ts, _ in frames)
    assert all(b64 for _, b64 in frames)


async def test_extract_audio_from_real_video(
    downloaded: DownloadedVideo, workdir: Path
) -> None:
    if not downloaded.has_audio_stream:
        pytest.skip("sample video has no audio track")

    audio = await ffmpeg.extract_audio(downloaded.path, workdir / "audio.wav")
    assert audio is not None
    assert audio.stat().st_size > 0
