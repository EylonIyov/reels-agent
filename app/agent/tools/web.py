"""Booking-link discovery: search the web, then verify the page actually books."""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

import httpx
from agents import RunContextWrapper, function_tool
from openai import AsyncOpenAI
from selectolax.parser import HTMLParser

from app.agent.context import RunContext
from app.config import get_settings
from app.models import PageSummary, SearchResult

logger = logging.getLogger(__name__)

_MAX_BYTES = 2 * 1024 * 1024
_EXCERPT_CHARS = 3000

# Signals that a page actually offers a booking, rather than merely describing one.
#
# Deliberately generous about phrasing. Real booking pages say "Book your table",
# "Find me a table", "Reserve a spot" — an exact-phrase list misses them and reports
# verified=false on a page that plainly books, which makes the field worthless.
# Reservation widgets are the strongest tell, so party-size and date pickers count.
_BOOKABLE_HINTS = re.compile(
    r"(?:"
    r"book\s+(?:a|your|the|my)?\s*(?:table|room|ticket|seat|tour|stay|now)"
    r"|\bbooking\b"
    # reserve/reserved/reservation(s)/reservar - but not "reservoir"
    r"|\breserv(?:e|ed|es|ing|ation|ations|ar)\b"
    r"|\bréserv(?:er|ation|ations)\b"          # fr
    r"|\bprenot(?:a|azione|azioni)\b"          # it
    r"|\bbuchen\b|\breservieren\b"             # de
    r"|\breservar\b|\breservas?\b"             # es/pt
    r"|find\s+me\s+a\s+table"
    r"|table\s+for\s+\d"
    r"|check\s+availability"
    r"|(?:buy|get|purchase)\s+tickets?"
    r"|select\s+(?:a\s+)?date"
    r"|party\s+size"
    r"|check[\s-]?in\b"
    r"|add\s+to\s+(?:cart|basket)"
    r"|הזמ(?:ינו|נת|נה|ין)|מצאו\s+לי\s+שולחן"   # he: book / find me a table
    r"|احجز|حجز"                                  # ar: book / reservation
    r")",
    re.IGNORECASE,
)

# Language-independent signal. Keyword matching is inherently per-language and will
# always miss something — the Hebrew Ontopo page reads "הזמינו שולחן" and scores zero on
# an English word list. If the page lives on a dedicated reservation platform, it books,
# whatever language it renders in.
_BOOKING_PLATFORMS = frozenset(
    {
        "ontopo.com",
        "opentable.com",
        "resy.com",
        "thefork.com",
        "sevenrooms.com",
        "tock.com",
        "quandoo.com",
        "booking.com",
        "expedia.com",
        "hotels.com",
        "agoda.com",
        "airbnb.com",
        "getyourguide.com",
        "viator.com",
        "tiqets.com",
        "klook.com",
        "headout.com",
        "eventbrite.com",
    }
)


def _is_booking_platform(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    # Match the registrable domain and any regional variant (opentable.it, .co.uk...).
    for domain in _BOOKING_PLATFORMS:
        stem = domain.rsplit(".", 1)[0]
        if host == domain or host.endswith("." + domain) or f".{stem}." in f".{host}.":
            return True
    return False


@function_tool
async def web_search(ctx: RunContextWrapper[RunContext], query: str) -> list[SearchResult] | str:
    """Search the web — use this to find the booking or reservation page for a place.

    Good queries name the business and its city plus what you want, e.g.
    "Bar Luce Milan reservation" or "Hotel Eden Rome book a room".

    Args:
        query: The search query.
    """
    ctx.context.record("web_search")
    settings = get_settings()

    try:
        response = await AsyncOpenAI(api_key=settings.openai_api_key).responses.create(
            model=settings.agent_model,
            input=(
                f"Search the web for: {query}\n\n"
                "List the most relevant results as a plain numbered list, each as "
                "'Title — URL — one-line description'. Prefer official booking pages "
                "and well-known reservation platforms."
            ),
            tools=[{"type": "web_search"}],
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("web search failed: %s", exc)
        return f"ERROR: web search failed: {exc}"

    text = response.output_text or ""
    results = _parse_search_output(text)
    return results or f"No parseable results. Raw output:\n{text[:1500]}"


def _parse_search_output(text: str) -> list[SearchResult]:
    """Pull (title, url, snippet) triples out of the model's list."""
    results: list[SearchResult] = []
    for line in text.splitlines():
        urls = re.findall(r"https?://[^\s<>\"'\)\]]+", line)
        if not urls:
            continue
        url = urls[0].rstrip(".,;")
        parts = [p.strip(" -—–*#0123456789.") for p in line.split("—")]
        title = next((p for p in parts if p and not p.startswith("http")), url)
        snippet = parts[-1] if len(parts) > 2 else None
        results.append(SearchResult(title=title[:200], url=url, snippet=snippet))
    return results


@function_tool
async def fetch_page(ctx: RunContextWrapper[RunContext], url: str) -> PageSummary | str:
    """Fetch a candidate booking page to confirm it really offers booking.

    Call this before reporting a booking URL with verified=true. A search snippet is not
    proof — plenty of pages rank for "book" without having a booking flow.

    Args:
        url: The page to check.
    """
    ctx.context.record("fetch_page")

    if not url.lower().startswith(("http://", "https://")):
        return "ERROR: only http(s) URLs can be fetched."

    try:
        async with httpx.AsyncClient(
            timeout=10.0,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; VideoAttractionBot/0.1)"},
        ) as client:
            response = await client.get(url)
    except httpx.HTTPError as exc:
        return f"ERROR: could not fetch {url}: {exc}"

    if response.status_code >= 400:
        return f"ERROR: {url} returned HTTP {response.status_code}."

    content_type = response.headers.get("content-type", "")
    if "html" not in content_type and "text" not in content_type:
        return f"ERROR: {url} is {content_type or 'an unknown type'}, not a web page."

    body = response.content[:_MAX_BYTES]
    tree = HTMLParser(body.decode(response.encoding or "utf-8", errors="replace"))
    for tag in tree.css("script, style, noscript"):
        tag.decompose()

    title = tree.css_first("title")
    text = " ".join((tree.body.text() if tree.body else "").split())

    return PageSummary(
        url=url,
        final_url=str(response.url),
        title=title.text().strip() if title else None,
        text_excerpt=text[:_EXCERPT_CHARS],
        looks_bookable=(
            _is_booking_platform(str(response.url))
            or bool(_BOOKABLE_HINTS.search(text[:20000]))
        ),
    )
