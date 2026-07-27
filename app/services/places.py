"""Google Places API (New) client.

One Text Search call returns everything we need — canonical name, address, coords,
website, types — so we skip the separate Place Details lookup and halve the billing.
"""

from __future__ import annotations

import logging

import httpx

from app.config import get_settings
from app.errors import ConfigurationError
from app.models import Coordinates, ResolvedPlace

logger = logging.getLogger(__name__)

_SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"

_FIELD_MASK = ",".join(
    f"places.{f}"
    for f in (
        "id",
        "displayName",
        "formattedAddress",
        "location",
        "websiteUri",
        "types",
        "rating",
        "priceLevel",
        "businessStatus",
        "addressComponents",
    )
)

# Places (New) returns price level as an enum string.
_PRICE_LEVELS = {
    "PRICE_LEVEL_FREE": 0,
    "PRICE_LEVEL_INEXPENSIVE": 1,
    "PRICE_LEVEL_MODERATE": 2,
    "PRICE_LEVEL_EXPENSIVE": 3,
    "PRICE_LEVEL_VERY_EXPENSIVE": 4,
}


def _component(components: list[dict], *wanted: str, short: bool = False) -> str | None:
    key = "shortText" if short else "longText"
    for component in components:
        types = component.get("types", [])
        if any(t in types for t in wanted):
            value = component.get(key) or component.get("longText")
            if value:
                return value
    return None


def _to_resolved(place: dict) -> ResolvedPlace:
    components = place.get("addressComponents", [])
    location = place.get("location") or {}
    coords = None
    if "latitude" in location and "longitude" in location:
        coords = Coordinates(lat=location["latitude"], lng=location["longitude"])

    return ResolvedPlace(
        place_id=place.get("id", ""),
        name=(place.get("displayName") or {}).get("text", ""),
        formatted_address=place.get("formattedAddress"),
        city=_component(components, "locality", "postal_town", "administrative_area_level_2"),
        country=_component(components, "country", short=True),
        coordinates=coords,
        website=place.get("websiteUri"),
        types=place.get("types", []),
        rating=place.get("rating"),
        price_level=_PRICE_LEVELS.get(place.get("priceLevel", "")),
        business_status=place.get("businessStatus"),
    )


async def search_text(
    query: str, *, location_bias: str | None = None, limit: int = 3
) -> list[ResolvedPlace]:
    """Resolve a free-text business name to real places. Empty list if nothing matches."""
    settings = get_settings()
    if not settings.google_maps_api_key:
        raise ConfigurationError(
            "GOOGLE_MAPS_API_KEY is not set — cannot ground the attraction to a real place."
        )

    text_query = f"{query} {location_bias}".strip() if location_bias else query
    payload: dict = {"textQuery": text_query, "maxResultCount": limit}

    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.post(
            _SEARCH_URL,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "X-Goog-Api-Key": settings.google_maps_api_key,
                "X-Goog-FieldMask": _FIELD_MASK,
            },
        )

    # A credentials/enablement problem must not look like "this place doesn't exist" —
    # otherwise every request quietly degrades to not_identified and the real cause
    # (a disabled API, a bad key) never surfaces.
    if response.status_code in (401, 403):
        raise ConfigurationError(
            "Google Places rejected the request. Check GOOGLE_MAPS_API_KEY and that "
            "'Places API (New)' is enabled for the project.",
            detail=response.text[:400],
        )

    if response.status_code != 200:
        logger.warning("Places search failed (%s): %s", response.status_code, response.text[:400])
        return []

    places = response.json().get("places", []) or []
    return [_to_resolved(p) for p in places if p.get("id")]
