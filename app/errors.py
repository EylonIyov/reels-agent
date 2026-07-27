"""Typed errors that map cleanly onto HTTP status codes.

Anything raised out of a tool or service should be one of these, so the API layer
never has to guess what a bare exception means.
"""


class AnalyzerError(Exception):
    """Base for everything this service raises deliberately."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail


class InvalidRequestError(AnalyzerError):
    """The request didn't carry a usable URL at all."""

    status_code = 422
    code = "invalid_request"


class UnsupportedURLError(AnalyzerError):
    """The URL isn't a recognised TikTok / Instagram / Facebook video URL."""

    status_code = 400
    code = "unsupported_url"


class PostUnavailableError(AnalyzerError):
    """The post exists but we can't read it: private, deleted, geo-blocked, or login-walled."""

    status_code = 422
    code = "post_unavailable"


class FetchFailedError(AnalyzerError):
    """yt-dlp failed for a reason we don't have a more specific class for."""

    status_code = 502
    code = "fetch_failed"


class MediaTooLargeError(AnalyzerError):
    """Video exceeds the configured duration or filesize guard."""

    status_code = 413
    code = "media_too_large"


class ConfigurationError(AnalyzerError):
    """A required API key or system dependency is missing."""

    status_code = 500
    code = "configuration_error"


class AgentTimeoutError(AnalyzerError):
    """The agent loop exceeded AGENT_TIMEOUT_SECONDS."""

    status_code = 504
    code = "agent_timeout"
