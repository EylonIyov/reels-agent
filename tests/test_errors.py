"""Error propagation — the paths where a misleading result is worse than a failure."""

import httpx
import pytest
import respx

from app.agent.runner import _unwrap_analyzer_error, configure_sdk_credentials
from app.config import Settings, get_settings
from app.errors import ConfigurationError, PostUnavailableError
from app.services import places

SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"


@pytest.fixture
def with_places_key(monkeypatch: pytest.MonkeyPatch):
    get_settings.cache_clear()
    monkeypatch.setattr(
        "app.services.places.get_settings",
        lambda: Settings(google_maps_api_key="test-key", openai_api_key="sk-test"),
    )
    yield
    get_settings.cache_clear()


class TestPlacesCredentialErrors:
    """A disabled API must not look like 'this place does not exist'.

    Silently returning [] makes every request degrade to not_identified while the real
    cause — an un-enabled API — never surfaces anywhere an operator would look.
    """

    @pytest.mark.parametrize("status", [401, 403])
    async def test_auth_failure_raises_configuration_error(
        self, status: int, with_places_key
    ) -> None:
        with respx.mock:
            respx.post(SEARCH_URL).mock(
                return_value=httpx.Response(status, json={"error": {"message": "disabled"}})
            )
            with pytest.raises(ConfigurationError) as exc:
                await places.search_text("Bar Luce")

        assert exc.value.status_code == 500
        assert "Places API (New)" in exc.value.message

    async def test_transient_failure_returns_empty_not_an_error(self, with_places_key) -> None:
        """A 500 from Google is worth degrading over; a bad key is not."""
        with respx.mock:
            respx.post(SEARCH_URL).mock(return_value=httpx.Response(500, json={}))
            assert await places.search_text("Bar Luce") == []

    async def test_no_match_returns_empty_list(self, with_places_key) -> None:
        with respx.mock:
            respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json={"places": []}))
            assert await places.search_text("Nonexistent Place") == []

    async def test_missing_key_raises_before_any_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("app.services.places.get_settings", lambda: Settings())
        with pytest.raises(ConfigurationError):
            await places.search_text("Bar Luce")


class TestUnwrapAnalyzerError:
    """The Agents SDK rewraps tool exceptions, which would flatten our typed errors
    into a generic 500 and lose the actionable message."""

    def test_finds_error_through_cause_chain(self) -> None:
        original = PostUnavailableError("private post")
        try:
            try:
                raise original
            except PostUnavailableError as inner:
                raise RuntimeError("Error running tool") from inner
        except RuntimeError as outer:
            assert _unwrap_analyzer_error(outer) is original

    def test_returns_none_for_unrelated_exception(self) -> None:
        assert _unwrap_analyzer_error(ValueError("something else")) is None

    def test_survives_a_self_referential_chain(self) -> None:
        """A cycle in __cause__/__context__ must not hang the error handler."""
        a = RuntimeError("a")
        b = RuntimeError("b")
        a.__cause__ = b
        b.__cause__ = a
        assert _unwrap_analyzer_error(a) is None


class TestSDKCredentials:
    def test_missing_openai_key_is_a_configuration_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The SDK builds its client from os.environ, so a key that only lives in
        .env must be handed over explicitly or the run dies mid-loop."""
        monkeypatch.setattr("app.agent.runner._credentials_configured", False)
        monkeypatch.setattr("app.agent.runner.get_settings", lambda: Settings(openai_api_key=""))
        with pytest.raises(ConfigurationError):
            configure_sdk_credentials()
