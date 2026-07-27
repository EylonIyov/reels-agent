"""Application settings, loaded from environment / .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Credentials
    openai_api_key: str = ""
    google_maps_api_key: str = ""

    # Models. IDs are config, not constants — verify against GET /v1/models.
    agent_model: str = "gpt-5.4"
    vision_model: str = "gpt-5.4"
    transcription_model: str = "whisper-1"

    # Cost / safety guards
    max_duration_seconds: int = 180
    max_filesize_mb: int = 100
    max_frames: int = 6
    max_agent_turns: int = 12
    agent_timeout_seconds: int = 90

    # yt-dlp auth. Instagram/Facebook generally need one of these set.
    ytdlp_cookies_file: str = ""
    ytdlp_cookies_from_browser: str = ""

    # Cache
    cache_ttl_seconds: int = 604_800  # 7 days

    # Server
    log_level: str = "INFO"
    rate_limit: str = "20/minute"
    cors_origins: str = "*"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Cached singleton so we parse the environment exactly once."""
    return Settings()
