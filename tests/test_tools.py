"""Tool-level heuristics — the bits that decide whether a tier escalates."""

import pytest

from app.agent.context import RunContext
from app.agent.tools.media import _looks_like_speech
from app.agent.tools.web import _BOOKABLE_HINTS, _is_booking_platform, _parse_search_output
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


# Real text scraped from the Ontopo reservation page for Backyard 51, Tel Aviv.
# An earlier exact-phrase pattern reported this page as not bookable because it says
# "Book your table" rather than "Book a table" — a false negative on an obvious
# booking widget, which made booking.verified useless.
ONTOPO_PAGE_TEXT = (
    "EnglishBackyard 51Tel Aviv-YafoBook your table at Backyard 512 people"
    "Today06:15 PMFind me a tableThe menuThe AmbienceMore at Backyard 51"
)


class TestBookableHeuristic:
    @pytest.mark.parametrize(
        "text",
        [
            "Book a table online",
            "Book your table",
            "Book the table",
            "Find me a table",
            "Table for 2",
            "Check availability",
            "Buy tickets now",
            "Purchase tickets",
            "Reserve a spot",
            "Reserved seating available",
            "Make a reservation",
            "Reservations",
            "Réserver une table",
            "Prenota un tavolo",
            "Jetzt buchen",
            "Party size",
            "Select a date",
            "Check-in",
        ],
    )
    def test_detects_booking_affordances(self, text: str) -> None:
        assert _BOOKABLE_HINTS.search(text) is not None

    def test_detects_real_ontopo_reservation_page(self) -> None:
        assert _BOOKABLE_HINTS.search(ONTOPO_PAGE_TEXT) is not None

    @pytest.mark.parametrize(
        "text",
        [
            "About our chef",
            "Photo gallery",
            "Our story since 1952",
            "The reservoir supplies the whole valley",  # must not match "reserv..."
            "Opening hours and directions",
        ],
    )
    def test_ignores_plain_content_pages(self, text: str) -> None:
        assert _BOOKABLE_HINTS.search(text) is None

    def test_detects_hebrew_booking_copy(self) -> None:
        """Real text from the Hebrew Ontopo page: "book a table" / "find me a table"."""
        assert _BOOKABLE_HINTS.search("הזמינו שולחן בBackyard 51 מצאו לי שולחן") is not None


class TestBookingPlatformDetection:
    """Keyword matching is per-language and will always miss something. A page on a
    dedicated reservation platform books regardless of the language it renders in."""

    @pytest.mark.parametrize(
        "url",
        [
            "https://ontopo.com/he/il/page/95957187",
            "https://www.opentable.com/r/some-place",
            "https://www.opentable.it/r/bar-luce-milano",
            "https://resy.com/cities/ny/venue",
            "https://www.booking.com/hotel/it/eden.html",
            "https://www.getyourguide.com/milan-l158/",
            "https://www.thefork.co.uk/restaurant/x",
        ],
    )
    def test_recognises_reservation_platforms(self, url: str) -> None:
        assert _is_booking_platform(url) is True

    @pytest.mark.parametrize(
        "url",
        [
            "https://barluce.it/",
            "https://www.tajmahal.gov.in/",
            "https://en.wikipedia.org/wiki/Bar_Luce",
            "https://notopentable.example.com/",
        ],
    )
    def test_ignores_other_domains(self, url: str) -> None:
        assert _is_booking_platform(url) is False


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
