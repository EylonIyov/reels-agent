"""yt-dlp wrapper: URL normalisation, metadata extraction, download, error mapping.

Everything here is blocking. Callers must go through the async helpers at the bottom,
which push the work onto a worker thread so the event loop keeps serving requests.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlparse, urlunparse

import anyio
import yt_dlp

from app.config import get_settings
from app.errors import (
    AnalyzerError,
    FetchFailedError,
    MediaTooLargeError,
    PostUnavailableError,
    UnsupportedURLError,
)
from app.models import DownloadedVideo, PostMetadata

logger = logging.getLogger(__name__)

T = TypeVar("T")

SUPPORTED_HOSTS: dict[str, str] = {
    "tiktok.com": "tiktok",
    "vm.tiktok.com": "tiktok",
    "vt.tiktok.com": "tiktok",
    "instagram.com": "instagram",
    "instagr.am": "instagram",
    "facebook.com": "facebook",
    "fb.watch": "facebook",
    "fb.com": "facebook",
}

# Tracking params that change per-share but not per-video. Stripping them makes the
# cache key stable across users sharing the same reel.
_TRACKING_PARAMS = re.compile(
    r"^(utm_|igsh|igshid|fbclid|gclid|_r|_t|is_from_webapp|sender_device|share_|si$|feature$)",
    re.IGNORECASE,
)

_HASHTAG_RE = re.compile(r"#(\w+)", re.UNICODE)

# yt-dlp error text → our typed errors. Substring match, lowercased.
_UNAVAILABLE_SIGNATURES = (
    "private",
    "login required",
    "requested content is not available",
    "video unavailable",
    "this post is not available",
    "account is private",
    "removed",
    "deleted",
    "sign in to confirm",
    "empty media response",
)

# Anti-bot and throttling responses. These are not "the post is gone" — the same URL
# usually succeeds moments later — so they get retried before we give up.
_TRANSIENT_SIGNATURES = (
    "unable to extract universal data",
    "unable to extract webpage",
    "unable to extract initial state",
    "rate-limit",
    "http error 429",
    "http error 5",
    "temporarily unavailable",
    "connection reset",
    "read timed out",
)

_MAX_ATTEMPTS = 3
_BACKOFF_SECONDS = (1.0, 3.0)


def _is_transient(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(sig in text for sig in _TRANSIENT_SIGNATURES)


def detect_platform(url: str) -> str:
    """Return the platform slug for a URL, or raise if we don't support it."""
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError as exc:
        raise UnsupportedURLError(f"Malformed URL: {url}") from exc

    host = host.removeprefix("www.").removeprefix("m.")
    for suffix, platform in SUPPORTED_HOSTS.items():
        if host == suffix or host.endswith("." + suffix):
            return platform
    raise UnsupportedURLError(
        f"Unsupported host {host!r}. Supported: TikTok, Instagram, Facebook."
    )


def normalize_url(url: str) -> str:
    """Canonicalise a share URL so the same video always yields the same cache key."""
    url = url.strip()
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)
    detect_platform(url)  # raises UnsupportedURLError early

    kept = [
        part
        for part in parsed.query.split("&")
        if part and not _TRACKING_PARAMS.match(part.split("=", 1)[0])
    ]
    path = parsed.path.rstrip("/") or "/"
    host = (parsed.hostname or "").lower().removeprefix("www.")

    return urlunparse(("https", host, path, "", "&".join(kept), ""))


def _base_ydl_opts() -> dict[str, Any]:
    settings = get_settings()
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "skip_download": True,
        "socket_timeout": 20,
        "retries": 2,
        "extractor_retries": 1,
    }
    if settings.ytdlp_cookies_file:
        opts["cookiefile"] = settings.ytdlp_cookies_file
    if settings.ytdlp_cookies_from_browser:
        # yt-dlp expects a tuple: (browser, profile, keyring, container)
        opts["cookiesfrombrowser"] = (settings.ytdlp_cookies_from_browser, None, None, None)
    return opts


def _map_download_error(url: str, exc: Exception) -> Exception:
    """Translate yt-dlp's stringly-typed failures into something the API can act on."""
    text = str(exc).lower()
    if any(sig in text for sig in _UNAVAILABLE_SIGNATURES):
        return PostUnavailableError(
            "This post can't be read — it may be private, deleted, region-locked, "
            "or require login. Set YTDLP_COOKIES_FILE or YTDLP_COOKIES_FROM_BROWSER "
            "for Instagram and Facebook.",
            detail=str(exc),
        )
    logger.warning("yt-dlp failed for %s: %s", url, exc)
    return FetchFailedError("Could not fetch the post.", detail=str(exc))


def _parse_hashtags(*texts: str | None) -> list[str]:
    tags: list[str] = []
    for text in texts:
        if not text:
            continue
        for tag in _HASHTAG_RE.findall(text):
            lowered = tag.lower()
            if lowered not in tags:
                tags.append(lowered)
    return tags


def _extract_location(info: dict[str, Any]) -> str | None:
    """Platforms scatter the tagged place across several keys; take the first hit."""
    for key in ("location", "place", "venue"):
        value = info.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            name = value.get("name") or value.get("title")
            if isinstance(name, str) and name.strip():
                return name.strip()
    return None


def _info_to_metadata(url: str, info: dict[str, Any]) -> PostMetadata:
    caption = info.get("description") or None
    title = info.get("title") or None
    return PostMetadata(
        url=url,
        platform=detect_platform(url),
        title=title,
        caption=caption,
        hashtags=_parse_hashtags(caption, title),
        uploader=info.get("uploader") or info.get("channel") or info.get("uploader_id"),
        uploader_url=info.get("uploader_url") or info.get("channel_url"),
        location=_extract_location(info),
        duration_seconds=info.get("duration"),
        view_count=info.get("view_count"),
        like_count=info.get("like_count"),
        track=info.get("track") or info.get("music") or None,
        thumbnail_url=info.get("thumbnail"),
    )


def _with_retries(operation: Callable[[], T], url: str, what: str) -> T:
    """Run a yt-dlp operation, retrying the platform's intermittent anti-bot responses.

    Used by both the metadata and download paths — they each do their own extraction,
    and throttling hits them equally.
    """
    for attempt in range(_MAX_ATTEMPTS):
        try:
            return operation()
        except AnalyzerError:
            raise  # already mapped by an inner layer; don't retry or re-wrap
        except Exception as exc:  # noqa: BLE001 - extractors raise a wide variety
            if not _is_transient(exc) or attempt == _MAX_ATTEMPTS - 1:
                raise _map_download_error(url, exc) from exc
            delay = _BACKOFF_SECONDS[min(attempt, len(_BACKOFF_SECONDS) - 1)]
            logger.info(
                "transient %s failure for %s (attempt %d/%d), retrying in %.0fs",
                what,
                url,
                attempt + 1,
                _MAX_ATTEMPTS,
                delay,
            )
            time.sleep(delay)

    raise FetchFailedError(f"Exhausted retries while trying to {what} the post.")


def _first_entry(info: dict[str, Any]) -> dict[str, Any]:
    """Playlist-shaped results (some IG carousels) — take the first playable entry."""
    if info.get("_type") == "playlist" and info.get("entries"):
        entries = [e for e in info["entries"] if e]
        if not entries:
            raise PostUnavailableError("Post contains no playable video.")
        return entries[0]
    return info


def _extract_info_sync(url: str) -> dict[str, Any]:
    def attempt() -> dict[str, Any]:
        with yt_dlp.YoutubeDL(_base_ydl_opts()) as ydl:
            info = ydl.extract_info(url, download=False)
        if info is None:
            raise PostUnavailableError("yt-dlp returned no information for this post.")
        return _first_entry(info)

    return _with_retries(attempt, url, "metadata")


def _download_sync(url: str, dest_dir: Path) -> DownloadedVideo:
    settings = get_settings()

    opts = _base_ydl_opts()
    opts.update(
        {
            "skip_download": False,
            "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
            # Cap resolution: we only need to read signage, not archive the video.
            "format": "best[height<=720]/bestvideo[height<=720]+bestaudio/best",
            "merge_output_format": "mp4",
            "max_filesize": settings.max_filesize_mb * 1024 * 1024,
        }
    )

    def attempt() -> dict[str, Any]:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info is None:
                raise PostUnavailableError("Post contains no playable video.")
            info = _first_entry(info)

            # Check duration *before* spending bandwidth on the download.
            duration = info.get("duration") or 0
            if duration and duration > settings.max_duration_seconds:
                raise MediaTooLargeError(
                    f"Video is {int(duration)}s, over the "
                    f"{settings.max_duration_seconds}s limit."
                )

            return ydl.process_ie_result(info, download=True)

    info = _with_retries(attempt, url, "download")

    path = _resolve_downloaded_path(info, dest_dir)
    if path is None:
        raise FetchFailedError("Download completed but no output file was produced.")

    size = path.stat().st_size
    if size > settings.max_filesize_mb * 1024 * 1024:
        path.unlink(missing_ok=True)
        raise MediaTooLargeError(
            f"Video is {size // (1024 * 1024)}MB, over the {settings.max_filesize_mb}MB limit."
        )

    return DownloadedVideo(
        path=str(path),
        duration_seconds=float(info.get("duration") or 0.0),
        filesize_bytes=size,
        has_audio_stream=_has_audio(info),
    )


def _resolve_downloaded_path(info: dict[str, Any], dest_dir: Path) -> Path | None:
    """yt-dlp reports the output path in a few different places depending on merging."""
    candidates: list[str] = []
    for downloaded in info.get("requested_downloads") or []:
        for key in ("filepath", "_filename"):
            if downloaded.get(key):
                candidates.append(downloaded[key])
    if info.get("_filename"):
        candidates.append(info["_filename"])

    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    # Fall back to whatever landed in the temp dir.
    files = sorted(dest_dir.glob("*"), key=lambda p: p.stat().st_size, reverse=True)
    return files[0] if files else None


def _has_audio(info: dict[str, Any]) -> bool:
    """Best-effort from yt-dlp metadata; ffprobe is the authority and re-checks later."""
    if info.get("acodec") not in (None, "none"):
        return True
    for fmt in info.get("requested_formats") or []:
        if fmt.get("acodec") not in (None, "none"):
            return True
    # Unknown — assume yes and let ffprobe correct us rather than skipping Tier 2.
    return "acodec" not in info


# ---------------------------------------------------------------------------
# Async entry points
# ---------------------------------------------------------------------------


async def fetch_metadata(url: str) -> PostMetadata:
    info = await anyio.to_thread.run_sync(_extract_info_sync, url)
    return _info_to_metadata(url, info)


async def download(url: str, dest_dir: Path) -> DownloadedVideo:
    return await anyio.to_thread.run_sync(_download_sync, url, dest_dir)


def yt_dlp_version() -> str:
    return getattr(yt_dlp.version, "__version__", "unknown")
