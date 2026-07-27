"""Domain models.

Two layers, deliberately separated:

* ``AgentFindings`` is what the LLM produces. It contains only things the model can
  actually know from evidence.
* ``AnalysisResult`` is what the API returns. It wraps the findings with ``meta`` that
  *we* measure (tier reached, tools used, latency). Those are facts about the run, so
  letting the model report them would just invite hallucinated numbers.
"""

from enum import StrEnum

from pydantic import BaseModel, Field


class Status(StrEnum):
    OK = "ok"
    NOT_IDENTIFIED = "not_identified"


class AttractionKind(StrEnum):
    RESTAURANT = "restaurant"
    CAFE = "cafe"
    BAR = "bar"
    HOTEL = "hotel"
    MUSEUM = "museum"
    TOUR = "tour"
    ATTRACTION = "attraction"
    SHOP = "shop"
    OTHER = "other"


class BookingKind(StrEnum):
    RESERVATION = "reservation"
    TICKETS = "tickets"
    ROOMS = "rooms"
    OFFICIAL_SITE = "official_site"
    NONE = "none"


class EvidenceSource(StrEnum):
    CAPTION = "caption"
    HASHTAGS = "hashtags"
    LOCATION_TAG = "location_tag"
    UPLOADER = "uploader"
    TRANSCRIPT = "transcript"
    FRAME_OCR = "frame_ocr"
    PLACES = "places"
    WEB_SEARCH = "web_search"
    PAGE = "page"


class Coordinates(BaseModel):
    lat: float
    lng: float


class Evidence(BaseModel):
    """Why the agent believes what it believes. Makes wrong answers debuggable."""

    source: EvidenceSource
    excerpt: str = Field(description="The specific text or observation supporting the finding.")


class Attraction(BaseModel):
    name: str = Field(description="Canonical business name, as Google Places spells it.")
    kind: AttractionKind
    address: str | None = None
    city: str | None = None
    country: str | None = Field(default=None, description="ISO 3166-1 alpha-2 where known.")
    coordinates: Coordinates | None = None
    place_id: str | None = None
    website: str | None = None
    confidence: float = Field(ge=0.0, le=1.0, description="0-1. Be honest; low is fine.")


class Booking(BaseModel):
    url: str | None = None
    provider: str | None = Field(
        default=None, description="e.g. opentable, booking.com, getyourguide, official"
    )
    kind: BookingKind
    verified: bool = Field(
        default=False,
        description="True only if the page was fetched and confirmed to offer booking.",
    )


class AgentFindings(BaseModel):
    """The agent's structured output. Passed to the SDK as ``output_type``."""

    status: Status
    attraction: Attraction | None = None
    booking: Booking | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    reason: str | None = Field(
        default=None,
        description="When status is not_identified, why. Otherwise null.",
    )


class RunMeta(BaseModel):
    """Measured facts about the run. Populated by us, never by the model."""

    tier_reached: int = Field(ge=1, le=3, description="1=metadata, 2=transcript, 3=frames/OCR")
    tools_used: list[str] = Field(default_factory=list)
    latency_ms: int = 0
    cached: bool = False


class AnalysisResult(BaseModel):
    """The API response body."""

    status: Status
    input_url: str
    attraction: Attraction | None = None
    booking: Booking | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    reason: str | None = None
    meta: RunMeta

    @classmethod
    def from_findings(
        cls, findings: AgentFindings, *, input_url: str, meta: RunMeta
    ) -> "AnalysisResult":
        return cls(
            status=findings.status,
            input_url=input_url,
            attraction=findings.attraction,
            booking=findings.booking,
            evidence=findings.evidence,
            reason=findings.reason,
            meta=meta,
        )


# ---------------------------------------------------------------------------
# Tool return types
# ---------------------------------------------------------------------------


class PostMetadata(BaseModel):
    """Tier 1 signal: everything the platform tells us without downloading the video."""

    url: str
    platform: str
    title: str | None = None
    caption: str | None = None
    hashtags: list[str] = Field(default_factory=list)
    uploader: str | None = None
    uploader_url: str | None = None
    location: str | None = Field(default=None, description="Platform-tagged place, if any.")
    duration_seconds: float | None = None
    view_count: int | None = None
    like_count: int | None = None
    track: str | None = Field(default=None, description="Background music title, if any.")
    thumbnail_url: str | None = None


class DownloadedVideo(BaseModel):
    path: str
    duration_seconds: float
    filesize_bytes: int
    has_audio_stream: bool


class Transcript(BaseModel):
    text: str
    language: str | None = None
    is_speech: bool = Field(
        description="False for silent or music-only audio. An explicit signal to escalate."
    )


class FrameReading(BaseModel):
    timestamp_seconds: float
    observations: list[str] = Field(
        description="Text read from signage/overlays and notable visual landmarks."
    )


class FrameReadings(BaseModel):
    frames: list[FrameReading] = Field(default_factory=list)
    candidate_names: list[str] = Field(
        default_factory=list,
        description="Business names the vision pass believes it saw, best first.",
    )


class ResolvedPlace(BaseModel):
    place_id: str
    name: str
    formatted_address: str | None = None
    city: str | None = None
    country: str | None = None
    coordinates: Coordinates | None = None
    website: str | None = None
    types: list[str] = Field(default_factory=list)
    rating: float | None = None
    price_level: int | None = None
    business_status: str | None = None


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str | None = None


class PageSummary(BaseModel):
    url: str
    final_url: str
    title: str | None = None
    text_excerpt: str
    looks_bookable: bool = Field(
        description="Heuristic: page contains reservation/booking/ticket affordances."
    )
