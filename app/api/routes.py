"""HTTP endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Query, Request

from app.api.schemas import AnalyzeRequest, ErrorResponse, HealthResponse
from app.config import get_settings
from app.errors import InvalidRequestError
from app.models import AnalysisResult
from app.services import ffmpeg, ytdlp
from app.services.analyze import analyze_video

logger = logging.getLogger(__name__)

router = APIRouter()

_ANALYZE_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Unsupported or malformed URL"},
    422: {"model": ErrorResponse, "description": "No URL given, or post is login-walled"},
    502: {"model": ErrorResponse, "description": "Upstream fetch failed"},
    504: {"model": ErrorResponse, "description": "Analysis timed out"},
}


@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    """Readiness check — surfaces missing system deps and keys before a request fails."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        yt_dlp=ytdlp.yt_dlp_version(),
        ffmpeg=ffmpeg.ffmpeg_available(),
        openai_configured=bool(settings.openai_api_key),
        places_configured=bool(settings.google_maps_api_key),
    )


def _resolve_url(query_url: str | None, body: AnalyzeRequest | None) -> str:
    """Pick which URL to analyse when a request supplies both.

    The query parameter wins. A stale body left over from a previous request is a very
    easy mistake to make in a REST client, and the failure it produces is the worst
    kind: a confident, well-formed answer about a completely different video. The
    explicit ``?url=`` on *this* request is the better signal of intent.
    """
    body_url = body.url if body else None

    if query_url and body_url and query_url != body_url:
        logger.warning(
            "request carried two different URLs; using the query parameter %r and "
            "ignoring the body %r",
            query_url,
            body_url,
        )

    resolved = query_url or body_url
    if not resolved:
        raise InvalidRequestError(
            "No URL supplied. Pass ?url=... as a query parameter, or send "
            '{"url": "..."} as a JSON body.'
        )
    return resolved


@router.post(
    "/v1/analyze",
    response_model=AnalysisResult,
    tags=["analysis"],
    responses=_ANALYZE_RESPONSES,
    summary="Identify the attraction in a reel and find its booking link",
)
async def analyze(
    request: Request,
    body: AnalyzeRequest | None = None,
    url: str | None = Query(default=None, description="Overrides the URL in the body."),
    force_refresh: bool | None = Query(default=None, description="Bypass the cache."),
) -> AnalysisResult:
    """Analyse a short-form video and return the attraction plus a booking link.

    Accepts the URL either as a JSON body or as `?url=`. If both are present and they
    disagree, the query parameter wins and the conflict is logged.

    A readable video whose attraction cannot be identified returns **200** with
    `status: "not_identified"` — that is a legitimate outcome, not an error. Only genuine
    failures (bad URL, private post, upstream outage) return 4xx/5xx.
    """
    resolved_url = _resolve_url(url, body)
    refresh = force_refresh if force_refresh is not None else bool(body and body.force_refresh)
    return await analyze_video(resolved_url, force_refresh=refresh)


@router.get(
    "/v1/analyze",
    response_model=AnalysisResult,
    tags=["analysis"],
    responses=_ANALYZE_RESPONSES,
    summary="Same as POST, with the URL as a query parameter",
)
async def analyze_via_query(
    request: Request,
    url: str = Query(description="A TikTok, Instagram Reel, or Facebook Reel URL."),
    force_refresh: bool = Query(default=False, description="Bypass the cache."),
) -> AnalysisResult:
    """Convenience form for browsers and quick curl checks."""
    return await analyze_video(url, force_refresh=force_refresh)
