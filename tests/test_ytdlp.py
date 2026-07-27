"""URL handling and yt-dlp error mapping."""

import pytest

from app.errors import (
    FetchFailedError,
    MediaTooLargeError,
    PostUnavailableError,
    UnsupportedURLError,
)
from app.services.ytdlp import (
    _extract_info_sync,
    _info_to_metadata,
    _is_transient,
    _map_download_error,
    _parse_hashtags,
    _with_retries,
    detect_platform,
    normalize_url,
)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.tiktok.com/@user/video/123", "tiktok"),
        ("https://vm.tiktok.com/ZMabc/", "tiktok"),
        ("https://www.instagram.com/reel/ABC123/", "instagram"),
        ("https://instagram.com/p/XYZ/", "instagram"),
        ("https://www.facebook.com/reel/123", "facebook"),
        ("https://fb.watch/abc/", "facebook"),
    ],
)
def test_detect_platform(url: str, expected: str) -> None:
    assert detect_platform(url) == expected


@pytest.mark.parametrize(
    "url",
    ["https://youtube.com/watch?v=1", "https://example.com/video", "https://vimeo.com/123"],
)
def test_detect_platform_rejects_unsupported(url: str) -> None:
    with pytest.raises(UnsupportedURLError):
        detect_platform(url)


def test_normalize_strips_tracking_params() -> None:
    """Two users sharing the same reel must produce the same cache key."""
    a = normalize_url("https://www.instagram.com/reel/ABC123/?igsh=xyz&utm_source=ig_web")
    b = normalize_url("https://instagram.com/reel/ABC123?igshid=different")
    assert a == b == "https://instagram.com/reel/ABC123"


def test_normalize_keeps_meaningful_params() -> None:
    assert "v=abc" in normalize_url("https://www.facebook.com/watch?v=abc&fbclid=junk")
    assert "fbclid" not in normalize_url("https://www.facebook.com/watch?v=abc&fbclid=junk")


def test_normalize_adds_scheme() -> None:
    assert normalize_url("tiktok.com/@u/video/1").startswith("https://")


def test_private_post_maps_to_unavailable() -> None:
    err = _map_download_error("u", Exception("ERROR: This account is private"))
    assert isinstance(err, PostUnavailableError)
    assert err.status_code == 422


def test_login_wall_maps_to_unavailable() -> None:
    err = _map_download_error("u", Exception("Requested content is not available, login required"))
    assert isinstance(err, PostUnavailableError)


def test_unknown_error_maps_to_fetch_failed() -> None:
    err = _map_download_error("u", Exception("connection reset by peer"))
    assert isinstance(err, FetchFailedError)
    assert err.status_code == 502


class TestTransientRetry:
    """TikTok's anti-bot response is intermittent — the same URL usually works a moment
    later, so retrying it is the difference between a working service and a flaky one."""

    def test_antibot_response_is_transient(self) -> None:
        assert _is_transient(Exception("Unable to extract universal data for rehydration"))

    @pytest.mark.parametrize(
        "message",
        ["HTTP Error 429: Too Many Requests", "rate-limit reached", "Connection reset by peer"],
    )
    def test_throttling_and_network_blips_are_transient(self, message: str) -> None:
        assert _is_transient(Exception(message))

    @pytest.mark.parametrize(
        "message", ["This account is private", "Video unavailable", "This post was deleted"],
    )
    def test_permanent_failures_are_not_transient(self, message: str) -> None:
        """Retrying a private post just wastes 4 seconds before the same 422."""
        assert not _is_transient(Exception(message))

    def test_retries_then_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = {"n": 0}

        class FakeYDL:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=False):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise Exception("Unable to extract universal data for rehydration")
                return {"description": "at Bar Luce", "duration": 10}

        monkeypatch.setattr("app.services.ytdlp.yt_dlp.YoutubeDL", lambda *a, **k: FakeYDL())
        monkeypatch.setattr("app.services.ytdlp.time.sleep", lambda s: None)

        info = _extract_info_sync("https://www.tiktok.com/@u/video/1")
        assert calls["n"] == 3
        assert info["description"] == "at Bar Luce"

    def test_gives_up_after_max_attempts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = {"n": 0}

        class AlwaysFails:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=False):
                calls["n"] += 1
                raise Exception("Unable to extract universal data for rehydration")

        monkeypatch.setattr("app.services.ytdlp.yt_dlp.YoutubeDL", lambda *a, **k: AlwaysFails())
        monkeypatch.setattr("app.services.ytdlp.time.sleep", lambda s: None)

        with pytest.raises(FetchFailedError):
            _extract_info_sync("https://www.tiktok.com/@u/video/1")
        assert calls["n"] == 3

    def test_already_typed_errors_are_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An oversize video won't shrink on retry — fail fast instead of sleeping 4s."""
        calls = {"n": 0}

        def attempt():
            calls["n"] += 1
            raise MediaTooLargeError("Video is 400s, over the 180s limit.")

        monkeypatch.setattr("app.services.ytdlp.time.sleep", lambda s: None)
        with pytest.raises(MediaTooLargeError):
            _with_retries(attempt, "https://tiktok.com/x", "download")
        assert calls["n"] == 1

    def test_retry_helper_returns_first_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.services.ytdlp.time.sleep", lambda s: None)
        assert _with_retries(lambda: {"ok": True}, "u", "download") == {"ok": True}

    def test_permanent_failure_is_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = {"n": 0}

        class PrivatePost:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=False):
                calls["n"] += 1
                raise Exception("ERROR: This account is private")

        monkeypatch.setattr("app.services.ytdlp.yt_dlp.YoutubeDL", lambda *a, **k: PrivatePost())
        monkeypatch.setattr("app.services.ytdlp.time.sleep", lambda s: None)

        with pytest.raises(PostUnavailableError):
            _extract_info_sync("https://www.tiktok.com/@u/video/1")
        assert calls["n"] == 1, "a private post must fail fast, not retry"


def test_parse_hashtags_dedupes_case_insensitively() -> None:
    assert _parse_hashtags("#Milan #food", "#MILAN #Travel") == ["milan", "food", "travel"]


def test_info_to_metadata_extracts_nested_location() -> None:
    meta = _info_to_metadata(
        "https://www.tiktok.com/@u/video/1",
        {
            "description": "best coffee in #Milan",
            "uploader": "traveller",
            "duration": 22.5,
            "location": {"name": "Bar Luce"},
        },
    )
    assert meta.platform == "tiktok"
    assert meta.hashtags == ["milan"]
    assert meta.location == "Bar Luce"
    assert meta.duration_seconds == 22.5
