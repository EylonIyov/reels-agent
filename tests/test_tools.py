"""Tool-level heuristics — the bits that decide whether a tier escalates."""

import pytest

from app.agent.context import RunContext
from app.agent.tools.media import _looks_like_speech
from app.agent.tools.web import _BOOKABLE_HINTS, _parse_search_output
from app.models import Coordinates
from app.services.places import _to_resolved


class TestSpeechDetection:
    """is_speech is what stops a music-only reel getting stuck at Tier 2."""

    @pytest.mark.parametrize(
        "text",
        [
            "we found this incredible little place called Bar Luce in Milan",
            "so this is the best pizza I have had in my entire life, it is called Sorbillo",
        ],
    )
    def test_real_narration_is_speech(self, text: str) -> None:
        assert _looks_like_speech(text) is True

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "   ",
            "Thank you.",
            "Thanks for watching!",
            "♪♪♪",
            "[Music]",
            "you",
            "Bye.",
        ],
    )
    def test_silence_and_hallucinations_are_not_speech(self, text: str) -> None:
        """Whisper invents stock phrases over music; treating them as a transcript
        would strand the agent at Tier 2 with nothing usable."""
        assert _looks_like_speech(text) is False


class TestBookableHeuristic:
    @pytest.mark.parametrize(
        "text",
        ["Book a table online", "Check availability", "Buy tickets now", "Réserver une table"],
    )
    def test_detects_booking_affordances(self, text: str) -> None:
        assert _BOOKABLE_HINTS.search(text) is not None

    @pytest.mark.parametrize("text", ["About our chef", "Photo gallery", "Our story since 1952"])
    def test_ignores_plain_content_pages(self, text: str) -> None:
        assert _BOOKABLE_HINTS.search(text) is None


class TestSearchOutputParsing:
    def test_extracts_title_and_url(self) -> None:
        results = _parse_search_output(
            "1. Bar Luce — https://www.opentable.it/r/bar-luce — Book a table\n"
            "2. Official site — https://barluce.it — Home page\n"
            "no url on this line"
        )
        assert len(results) == 2
        assert results[0].url == "https://www.opentable.it/r/bar-luce"
        assert results[0].title == "Bar Luce"

    def test_strips_trailing_punctuation_from_url(self) -> None:
        results = _parse_search_output("- Something — https://example.com/book.")
        assert results[0].url == "https://example.com/book"


class TestPlacesParsing:
    def test_maps_places_new_response(self) -> None:
        place = _to_resolved(
            {
                "id": "ChIJabc",
                "displayName": {"text": "Bar Luce"},
                "formattedAddress": "Largo Isarco 2, Milano MI, Italy",
                "location": {"latitude": 45.4452, "longitude": 9.2043},
                "websiteUri": "https://barluce.it",
                "types": ["cafe", "restaurant"],
                "rating": 4.3,
                "priceLevel": "PRICE_LEVEL_MODERATE",
                "businessStatus": "OPERATIONAL",
                "addressComponents": [
                    {"longText": "Milan", "shortText": "Milan", "types": ["locality"]},
                    {"longText": "Italy", "shortText": "IT", "types": ["country"]},
                ],
            }
        )
        assert place.name == "Bar Luce"
        assert place.city == "Milan"
        assert place.country == "IT"  # short form, per the schema's ISO-3166 contract
        assert place.price_level == 2
        assert place.coordinates == Coordinates(lat=45.4452, lng=9.2043)


class TestRunContext:
    def test_records_tools_and_tracks_highest_tier(self) -> None:
        ctx = RunContext(url="https://tiktok.com/x")
        ctx.record("fetch_post_metadata")
        assert ctx.tier_reached == 1
        ctx.record("transcribe_audio")
        assert ctx.tier_reached == 2
        ctx.record("read_video_frames")
        assert ctx.tier_reached == 3
        # A later cheap tool must not walk the tier back down.
        ctx.record("resolve_place")
        assert ctx.tier_reached == 3

    def test_deduplicates_repeated_tool_calls(self) -> None:
        ctx = RunContext(url="https://tiktok.com/x")
        ctx.record("resolve_place")
        ctx.record("resolve_place")
        assert ctx.tools_used == ["resolve_place"]

    def test_download_alone_does_not_raise_tier(self) -> None:
        """Downloading is a shared prerequisite, not evidence of a tier."""
        ctx = RunContext(url="https://tiktok.com/x")
        ctx.record("download_video")
        assert ctx.tier_reached == 1
