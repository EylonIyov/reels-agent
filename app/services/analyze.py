"""The async-ready seam.

``analyze_video`` is a plain async function with no FastAPI types in its signature. The
route awaits it today; a job worker can call the exact same function tomorrow without
touching the agent or its tools.
"""

from __future__ import annotations

import logging
import time

from app.agent.context import RunContext
from app.agent.runner import run_agent
from app.config import get_settings
from app.models import AnalysisResult, RunMeta
from app.services import ytdlp
from app.services.cache import get_cache

logger = logging.getLogger(__name__)


async def analyze_video(url: str, *, force_refresh: bool = False) -> AnalysisResult:
    """Identify the attraction in a reel and find its booking link.

    Raises AnalyzerError subclasses for genuine failures (bad URL, unreadable post).
    An unidentifiable-but-readable video returns status ``not_identified``, not an error.
    """
    settings = get_settings()
    started = time.perf_counter()

    normalized = ytdlp.normalize_url(url)
    cache = get_cache()

    if not force_refresh:
        cached = await cache.get(normalized)
        if cached is not None:
            logger.info("cache hit for %s", normalized)
            # Report this request's latency, not the original run's. Carrying the old
            # number over makes a ~1ms cache hit look like a 24s analysis and quietly
            # ruins any latency metric built on this field.
            return cached.model_copy(
                update={
                    "meta": cached.meta.model_copy(
                        update={
                            "cached": True,
                            "latency_ms": int((time.perf_counter() - started) * 1000),
                        }
                    )
                }
            )

    # Tier 1 runs deterministically before the agent — it's needed 100% of the time, so
    # pre-fetching it saves a model round-trip.
    metadata = await ytdlp.fetch_metadata(normalized)

    run_context = RunContext(url=normalized, metadata=metadata)
    run_context.record("fetch_post_metadata")

    try:
        findings = await run_agent(metadata, run_context)
    finally:
        # Downloaded media is held transiently and deleted regardless of outcome.
        run_context.cleanup()

    meta = RunMeta(
        tier_reached=run_context.tier_reached,
        tools_used=run_context.tools_used,
        latency_ms=int((time.perf_counter() - started) * 1000),
        cached=False,
    )
    result = AnalysisResult.from_findings(findings, input_url=normalized, meta=meta)

    await cache.set(normalized, result, settings.cache_ttl_seconds)
    logger.info(
        "analysed %s -> %s (tier %d, %dms)",
        normalized,
        result.attraction.name if result.attraction else result.status.value,
        meta.tier_reached,
        meta.latency_ms,
    )
    return result
