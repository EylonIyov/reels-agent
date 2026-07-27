"""HTTP endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Query, Request

from app.api.schemas import AnalyzeRequest, ErrorResponse, HealthResponse
from app.config import get_settings
from app.models import AnalysisResult
from app.services import ffmpeg, ytdlp
from app.services.analyze import analyze_video

logger = logging.getLogger(__name__)

router = APIRouter()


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


@router.post(
    "/v1/analyze",
    response_model=AnalysisResult,
    tags=["analysis"],
    responses={
        400: {"model": ErrorResponse, "description": "Unsupported or malformed URL"},
        422: {"model": ErrorResponse, "description": "Post is private, deleted, or login-walled"},
        502: {"model": ErrorResponse, "description": "Upstream fetch failed"},
        504: {"model": ErrorResponse, "description": "Analysis timed out"},
    },
    summary="Identify the attraction in a reel and find its booking link",
)
async def analyze(request: Request, body: AnalyzeRequest) -> AnalysisResult:
    """Analyse a short-form video and return the attraction plus a booking link.

    A readable video whose attraction cannot be identified returns **200** with
    `status: "not_identified"` — that is a legitimate outcome, not an error. Only genuine
    failures (bad URL, private post, upstream outage) return 4xx/5xx.
    """
    return await analyze_video(body.url, force_refresh=body.force_refresh)


@router.get(
    "/v1/analyze",
    response_model=AnalysisResult,
    tags=["analysis"],
    summary="Same as POST, with the URL as a query parameter",
)
async def analyze_via_query(
    request: Request,
    url: str = Query(description="A TikTok, Instagram Reel, or Facebook Reel URL."),
    force_refresh: bool = Query(default=False, description="Bypass the cache."),
) -> AnalysisResult:
    """Convenience form for browsers and quick curl checks.

    Exists because `?url=` is what people reach for first. Without this route that
    request either 405s or — worse, if a JSON body is also present — silently ignores
    the query string and analyses the body instead, returning a confidently wrong
    answer for a completely different video.
    """
    return await analyze_video(url, force_refresh=force_refresh)
