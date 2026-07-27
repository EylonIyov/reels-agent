"""Request/response bodies for the HTTP layer."""

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    url: str = Field(
        description="A TikTok, Instagram Reel, or Facebook Reel URL.",
        examples=["https://www.tiktok.com/@user/video/7300000000000000000"],
    )
    force_refresh: bool = Field(
        default=False, description="Bypass the cache and re-analyse from scratch."
    )


class ErrorResponse(BaseModel):
    code: str
    message: str
    detail: str | None = None


class HealthResponse(BaseModel):
    status: str
    yt_dlp: str
    ffmpeg: bool
    openai_configured: bool
    places_configured: bool
