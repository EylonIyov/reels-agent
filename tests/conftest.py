"""Shared test fixtures.

The important job here is isolation from the developer's real ``.env``. Without it,
tests quietly pick up live API keys — which both makes "missing key" assertions fail on
a configured machine and risks a stubbed test making a real, billable call.
"""

import pytest

from app.config import Settings, get_settings


def make_settings(**overrides) -> Settings:
    """Build Settings without reading the on-disk .env."""
    return Settings(_env_file=None, **overrides)


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """Give every non-live test a settings object that ignores .env.

    Live tests are excluded — they need the real credentials.
    """
    if request.node.get_closest_marker("live"):
        yield
        return

    get_settings.cache_clear()
    monkeypatch.setattr("app.config.get_settings", lambda: make_settings())
    yield
    get_settings.cache_clear()
