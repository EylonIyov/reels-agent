"""Grounding tool: turn a candidate name into a real, verifiable business."""

from __future__ import annotations

import logging

from agents import RunContextWrapper, function_tool

from app.agent.context import RunContext
from app.errors import AnalyzerError
from app.models import ResolvedPlace
from app.services import places

logger = logging.getLogger(__name__)


@function_tool
async def resolve_place(
    ctx: RunContextWrapper[RunContext],
    name: str,
    location_hint: str | None = None,
) -> list[ResolvedPlace] | str:
    """Look up a business name in Google Places to confirm it exists and get its details.

    Always call this before reporting an attraction. It returns the canonical spelling,
    address, coordinates, and official website.

    Pass a location_hint whenever you have one — a city from a hashtag, a location tag,
    or a street name spoken in the video. Without it, a common name like "Bar Central"
    will match the wrong city.

    Args:
        name: The business name as you read it from the evidence.
        location_hint: City, neighbourhood, or country to disambiguate. Optional.
    """
    ctx.context.record("resolve_place")

    try:
        results = await places.search_text(name, location_bias=location_hint)
    except AnalyzerError as exc:
        return f"ERROR: {exc.message}"

    if not results:
        return (
            f"No Google Places match for {name!r}"
            + (f" near {location_hint!r}" if location_hint else "")
            + ". Try a different spelling, or a broader location hint."
        )
    return results
