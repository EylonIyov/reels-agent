"""Tier 1 tool: platform metadata."""

from __future__ import annotations

import logging

from agents import RunContextWrapper, function_tool

from app.agent.context import RunContext
from app.errors import AnalyzerError
from app.models import PostMetadata
from app.services import ytdlp

logger = logging.getLogger(__name__)


@function_tool
async def fetch_post_metadata(ctx: RunContextWrapper[RunContext]) -> PostMetadata | str:
    """Read the post's caption, hashtags, author, and any tagged location.

    This is the cheapest signal and is normally already supplied to you in the first
    message. Call it only if you need to re-read it.
    """
    run = ctx.context
    run.record("fetch_post_metadata")

    if run.metadata is not None:
        return run.metadata

    try:
        run.metadata = await ytdlp.fetch_metadata(run.url)
    except AnalyzerError as exc:
        return f"ERROR: {exc.message}"
    return run.metadata
