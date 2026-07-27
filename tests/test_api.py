"""API-level behaviour, with the agent stubbed out."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models import (
    AgentFindings,
    Attraction,
    AttractionKind,
    Booking,
    BookingKind,
    Evidence,
    EvidenceSource,
    PostMetadata,
    Status,
)
from app.services.cache import get_cache

URL = "https://www.tiktok.com/@user/video/123"


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(autouse=True)
async def clear_cache():
    await get_cache().clear()
    yield
    await get_cache().clear()


@pytest.fixture
def stub_pipeline(monkeypatch: pytest.MonkeyPatch):
    """Replace network + model calls with deterministic stand-ins."""
    calls = {"agent_runs": 0}

    async def fake_metadata(url: str) -> PostMetadata:
        return PostMetadata(url=url, platform="tiktok", caption="coffee at Bar Luce #milan")

    async def fake_run_agent(metadata, run_context):
        calls["agent_runs"] += 1
        run_context.record("resolve_place")
        return AgentFindings(
            status=Status.OK,
            attraction=Attraction(
                name="Bar Luce",
                kind=AttractionKind.CAFE,
                city="Milan",
                country="IT",
                confidence=0.93,
            ),
            booking=Booking(
                url="https://www.opentable.it/r/bar-luce",
                provider="opentable",
                kind=BookingKind.RESERVATION,
                verified=True,
            ),
            evidence=[Evidence(source=EvidenceSource.CAPTION, excerpt="coffee at Bar Luce")],
        )

    monkeypatch.setattr("app.services.analyze.ytdlp.fetch_metadata", fake_metadata)
    monkeypatch.setattr("app.services.analyze.run_agent", fake_run_agent)
    return calls


def test_health_reports_dependencies(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "yt_dlp" in body
    assert isinstance(body["ffmpeg"], bool)


def test_analyze_returns_attraction_and_booking(client: TestClient, stub_pipeline) -> None:
    response = client.post("/v1/analyze", json={"url": URL})
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ok"
    assert body["attraction"]["name"] == "Bar Luce"
    assert body["booking"]["url"] == "https://www.opentable.it/r/bar-luce"
    assert body["booking"]["verified"] is True
    assert body["evidence"][0]["source"] == "caption"


def test_meta_is_measured_not_reported_by_the_model(client: TestClient, stub_pipeline) -> None:
    """tier_reached and tools_used come from what actually ran."""
    body = client.post("/v1/analyze", json={"url": URL}).json()
    assert body["meta"]["tier_reached"] == 1
    assert body["meta"]["tools_used"] == ["fetch_post_metadata", "resolve_place"]
    assert body["meta"]["latency_ms"] >= 0
    assert body["meta"]["cached"] is False


def test_second_request_is_served_from_cache(client: TestClient, stub_pipeline) -> None:
    first = client.post("/v1/analyze", json={"url": URL}).json()
    body = client.post("/v1/analyze", json={"url": URL}).json()

    assert body["meta"]["cached"] is True
    assert stub_pipeline["agent_runs"] == 1, "cached request must not re-run the agent"
    # Latency must describe *this* request; carrying the original number over would
    # make a cache hit look as slow as the analysis it replaced.
    assert body["meta"]["latency_ms"] <= first["meta"]["latency_ms"]


def test_get_form_accepts_url_as_query_param(client: TestClient, stub_pipeline) -> None:
    """`?url=` is what people reach for first; it must analyse that URL, not ignore it."""
    response = client.get("/v1/analyze", params={"url": URL})

    assert response.status_code == 200
    body = response.json()
    assert body["input_url"] == "https://tiktok.com/@user/video/123"
    assert body["attraction"]["name"] == "Bar Luce"


def test_get_form_requires_a_url(client: TestClient) -> None:
    assert client.get("/v1/analyze").status_code == 422


def test_get_form_shares_the_cache_with_post(client: TestClient, stub_pipeline) -> None:
    client.post("/v1/analyze", json={"url": URL})
    body = client.get("/v1/analyze", params={"url": URL}).json()

    assert body["meta"]["cached"] is True
    assert stub_pipeline["agent_runs"] == 1


def test_get_form_rejects_unsupported_url(client: TestClient) -> None:
    response = client.get("/v1/analyze", params={"url": "https://youtube.com/watch?v=1"})
    assert response.status_code == 400
    assert response.json()["code"] == "unsupported_url"


OTHER_URL = "https://www.tiktok.com/@someone/video/999"


class TestURLPrecedence:
    """A stale JSON body left over in a REST client is easy to send by accident, and
    the failure it caused was the worst kind: a confident, well-formed answer about a
    completely different video. The ?url= on *this* request wins."""

    def test_query_param_overrides_a_stale_body(
        self, client: TestClient, stub_pipeline
    ) -> None:
        response = client.post(
            "/v1/analyze", params={"url": OTHER_URL}, json={"url": URL}
        )

        assert response.status_code == 200
        assert response.json()["input_url"] == "https://tiktok.com/@someone/video/999"

    def test_post_works_with_query_param_and_no_body(
        self, client: TestClient, stub_pipeline
    ) -> None:
        response = client.post("/v1/analyze", params={"url": URL})

        assert response.status_code == 200
        assert response.json()["input_url"] == "https://tiktok.com/@user/video/123"

    def test_body_still_works_on_its_own(self, client: TestClient, stub_pipeline) -> None:
        response = client.post("/v1/analyze", json={"url": URL})

        assert response.status_code == 200
        assert response.json()["input_url"] == "https://tiktok.com/@user/video/123"

    def test_no_url_anywhere_returns_a_clear_error(self, client: TestClient) -> None:
        response = client.post("/v1/analyze")

        assert response.status_code == 422
        body = response.json()
        assert body["code"] == "invalid_request"
        assert "?url=" in body["message"]

    def test_query_force_refresh_overrides_body(self, client: TestClient, stub_pipeline) -> None:
        client.post("/v1/analyze", json={"url": URL})
        body = client.post(
            "/v1/analyze", params={"force_refresh": "true"}, json={"url": URL}
        ).json()

        assert body["meta"]["cached"] is False
        assert stub_pipeline["agent_runs"] == 2

    def test_body_force_refresh_still_honoured(self, client: TestClient, stub_pipeline) -> None:
        client.post("/v1/analyze", json={"url": URL})
        body = client.post("/v1/analyze", json={"url": URL, "force_refresh": True}).json()

        assert body["meta"]["cached"] is False
        assert stub_pipeline["agent_runs"] == 2


def test_cache_key_ignores_share_tracking_params(client: TestClient, stub_pipeline) -> None:
    client.post("/v1/analyze", json={"url": URL})
    body = client.post("/v1/analyze", json={"url": URL + "?utm_source=x&_r=1"}).json()

    assert body["meta"]["cached"] is True
    assert stub_pipeline["agent_runs"] == 1


def test_force_refresh_bypasses_cache(client: TestClient, stub_pipeline) -> None:
    client.post("/v1/analyze", json={"url": URL})
    body = client.post("/v1/analyze", json={"url": URL, "force_refresh": True}).json()

    assert body["meta"]["cached"] is False
    assert stub_pipeline["agent_runs"] == 2


def test_unsupported_url_returns_400(client: TestClient) -> None:
    response = client.post("/v1/analyze", json={"url": "https://youtube.com/watch?v=1"})
    assert response.status_code == 400
    assert response.json()["code"] == "unsupported_url"


def test_private_post_returns_422(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.errors import PostUnavailableError

    async def boom(url: str):
        raise PostUnavailableError("This account is private.")

    monkeypatch.setattr("app.services.analyze.ytdlp.fetch_metadata", boom)
    response = client.post("/v1/analyze", json={"url": URL})

    assert response.status_code == 422
    assert response.json()["code"] == "post_unavailable"


def test_unidentifiable_video_is_200_not_an_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A readable video we can't identify is a legitimate outcome, not a failure —
    clients shouldn't have to catch an exception to handle it."""

    async def fake_metadata(url: str) -> PostMetadata:
        return PostMetadata(url=url, platform="tiktok", caption="what a view")

    async def fake_run_agent(metadata, run_context):
        run_context.record("read_video_frames")
        return AgentFindings(
            status=Status.NOT_IDENTIFIED, reason="No business name appears anywhere."
        )

    monkeypatch.setattr("app.services.analyze.ytdlp.fetch_metadata", fake_metadata)
    monkeypatch.setattr("app.services.analyze.run_agent", fake_run_agent)

    response = client.post("/v1/analyze", json={"url": URL})
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "not_identified"
    assert body["attraction"] is None
    assert body["reason"]
    assert body["meta"]["tier_reached"] == 3


def test_request_id_header_is_echoed(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert response.headers["X-Request-ID"] == "abc123"
