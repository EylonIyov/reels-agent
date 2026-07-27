"""Tier 2 (audio) and Tier 3 (frames) tools, plus the download they share."""

from __future__ import annotations

import logging
import re

from agents import RunContextWrapper, function_tool
from openai import AsyncOpenAI

from app.agent.context import RunContext
from app.config import get_settings
from app.errors import AnalyzerError
from app.models import DownloadedVideo, FrameReadings, Transcript
from app.services import ffmpeg, ytdlp

logger = logging.getLogger(__name__)

_VISION_PROMPT = """You are reading frames from a short travel/food social video to work
out WHICH SPECIFIC BUSINESS OR PLACE it shows.

For each frame, report what you can actually read or recognise:
- text on storefront signs, awnings, windows, menus, cups, napkins, receipts
- on-screen caption overlays burned into the video by the creator
- street signs, address numbers, neon signs
- recognisable landmarks that fix the city

Then list candidate business names, best first.

Rules:
- Transcribe text EXACTLY as it appears, including accents and non-Latin scripts.
- Do not guess a name you cannot see. An empty candidate list is a valid answer.
- A generic word on a sign ("CAFE", "BAR", "HOTEL") is not a business name on its own.
"""

# Speech-to-text models hallucinate stock phrases over music or silence. Treating these
# as a real transcript would strand us at Tier 2 with nothing usable.
_HALLUCINATION_PATTERNS = re.compile(
    r"^\W*("
    r"thank you|thanks for watching|subscribe|please subscribe|bye|you|"
    r"music|outro music|\[music\]|\(music\)|♪+|foreign|okay|so"
    r")[\W\s]*$",
    re.IGNORECASE,
)


def _client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=get_settings().openai_api_key)


def _looks_like_speech(text: str) -> bool:
    """Distinguish a real voiceover from silence, music, or a stock hallucination."""
    stripped = text.strip()
    if len(stripped) < 12:
        return False
    if _HALLUCINATION_PATTERNS.match(stripped):
        return False
    # Needs at least a few actual words, not just punctuation or note glyphs.
    return len(re.findall(r"\w+", stripped, re.UNICODE)) >= 4


async def _ensure_video(run: RunContext) -> DownloadedVideo:
    """Download once per request; Tier 3 reuses whatever Tier 2 already fetched."""
    if run.video is None:
        run.video = await ytdlp.download(run.url, run.temp_dir)
        run.record("download_video")
    return run.video


@function_tool
async def download_video(ctx: RunContextWrapper[RunContext]) -> DownloadedVideo | str:
    """Download the video so it can be transcribed or read frame by frame.

    You rarely need to call this directly — transcribe_audio and read_video_frames each
    download on demand and share the result.
    """
    try:
        return await _ensure_video(ctx.context)
    except AnalyzerError as exc:
        return f"ERROR: {exc.message}"


@function_tool
async def transcribe_audio(ctx: RunContextWrapper[RunContext]) -> Transcript | str:
    """TIER 2. Transcribe the video's spoken audio to look for a named place.

    Use this when the caption and hashtags do not name a specific business. Creators in
    this genre usually say the name out loud. Check `is_speech`: if it is false the
    video is silent or music-only, and you should go to read_video_frames instead.
    """
    run = ctx.context
    run.record("transcribe_audio")

    try:
        video = await _ensure_video(run)
    except AnalyzerError as exc:
        return f"ERROR: {exc.message}"

    if not video.has_audio_stream:
        return Transcript(text="", language=None, is_speech=False)

    audio_path = await ffmpeg.extract_audio(video.path, run.temp_dir / "audio.wav")
    if audio_path is None:
        return Transcript(text="", language=None, is_speech=False)

    settings = get_settings()
    try:
        with audio_path.open("rb") as handle:
            response = await _client().audio.transcriptions.create(
                file=handle,
                model=settings.transcription_model,
                response_format="json",
            )
    except Exception as exc:  # noqa: BLE001 - transcription failure must not kill the run
        logger.warning("transcription failed: %s", exc)
        return Transcript(text="", language=None, is_speech=False)

    text = (getattr(response, "text", "") or "").strip()
    return Transcript(
        text=text,
        language=getattr(response, "language", None),
        is_speech=_looks_like_speech(text),
    )


@function_tool
async def read_video_frames(
    ctx: RunContextWrapper[RunContext], num_frames: int = 6
) -> FrameReadings | str:
    """TIER 3. Read signage and on-screen text from sampled video frames.

    This is the most expensive tool. Only call it when the caption gave no name AND the
    transcript was absent, music-only (`is_speech: false`), or named no specific place.

    Args:
        num_frames: How many frames to sample across the video. Defaults to 6.
    """
    run = ctx.context
    run.record("read_video_frames")
    settings = get_settings()

    try:
        video = await _ensure_video(run)
    except AnalyzerError as exc:
        return f"ERROR: {exc.message}"

    count = max(1, min(num_frames, settings.max_frames))
    frames = await ffmpeg.sample_frames(video.path, run.temp_dir, count)
    if not frames:
        return "ERROR: could not extract any frames from this video."

    content: list[dict] = [
        {"type": "input_text", "text": _VISION_PROMPT},
        {
            "type": "input_text",
            "text": "Frame timestamps in order: "
            + ", ".join(f"{ts:.1f}s" for ts, _ in frames),
        },
    ]
    content += [
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"}
        for _, b64 in frames
    ]

    try:
        response = await _client().responses.parse(
            model=settings.vision_model,
            input=[{"role": "user", "content": content}],
            text_format=FrameReadings,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("vision pass failed: %s", exc)
        return f"ERROR: frame analysis failed: {exc}"

    readings = response.output_parsed
    if readings is None:
        return "ERROR: frame analysis returned no structured result."

    # Re-stamp with our real timestamps — the model only saw them as free text.
    for reading, (ts, _) in zip(readings.frames, frames, strict=False):
        reading.timestamp_seconds = ts
    return readings
