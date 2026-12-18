import uuid

import httpx

from app.core.config import Settings
from app.integrations.beyond_presence import BeyondPresenceAdapter


def test_beyond_presence_unconfigured_falls_back_gracefully():
    adapter = BeyondPresenceAdapter(Settings(beyond_presence_api_key=""))
    assert adapter.is_configured is False
    resp = adapter.create_session(
        interview_id=uuid.uuid4(),
        candidate_name="Alex",
        target_role="Backend Developer",
    )
    assert resp.available is False
    assert resp.fallback_to_text is True


def test_beyond_presence_livekit_room_creation_success():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/livekit-rooms"
        assert request.headers["x-api-key"] == "bey-secret"
        return httpx.Response(
            201,
            json={
                "id": "room_999",
                "agent_id": "agent_123",
                "livekit_url": "wss://demo.livekit.cloud",
                "livekit_token": "jwt_token_value",
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(
        beyond_presence_api_key="bey-secret",
        beyond_presence_agent_id="agent_123",
        beyond_presence_api_url="https://api.bey.dev/v1",
    )
    adapter = BeyondPresenceAdapter(settings, http_client=mock_client)
    assert adapter.is_configured is True

    resp = adapter.create_session(
        interview_id=uuid.uuid4(),
        candidate_name="Alex",
        target_role="Backend Developer",
    )
    assert resp.available is True
    assert resp.session_id == "room_999"
    assert resp.livekit_url == "wss://demo.livekit.cloud"
    assert resp.livekit_token == "jwt_token_value"
    assert resp.embed_url == "https://bey.chat/agent_123"


def test_beyond_presence_avatar_creates_agent_and_falls_back_to_embed_on_402():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/agents" and request.method == "POST":
            return httpx.Response(201, json={"id": "agent_new_1"})
        if request.url.path == "/v1/livekit-rooms" and request.method == "POST":
            return httpx.Response(402, json={"detail": "Growth Plan required"})
        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(
        beyond_presence_api_key="bey-secret",
        beyond_presence_avatar_id="avatar_123",
        beyond_presence_api_url="https://api.bey.dev/v1",
    )
    adapter = BeyondPresenceAdapter(settings, http_client=mock_client)
    resp = adapter.create_session(
        interview_id=uuid.uuid4(),
        candidate_name="Alex",
        target_role="Backend Developer",
        questions=["Tell me about your Python projects."],
    )
    assert resp.available is True
    assert resp.agent_id == "agent_new_1"
    assert resp.embed_url == "https://bey.chat/agent_new_1"


def test_beyond_presence_http_error_triggers_fallback():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "upstream unavailable"})

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(
        beyond_presence_api_key="bey-secret",
        beyond_presence_avatar_id="avatar_123",
    )
    adapter = BeyondPresenceAdapter(settings, http_client=mock_client)
    resp = adapter.create_session(
        interview_id=uuid.uuid4(),
        candidate_name="Alex",
        target_role="Backend Developer",
    )
    assert resp.available is False
    assert resp.fallback_to_text is True


def test_beyond_presence_fetch_transcript():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/conversations":
            return httpx.Response(200, json={"data": [{"id": "conv_77", "agent_id": "agent_123"}]})
        if request.url.path == "/v1/conversations/conv_77/messages":
            return httpx.Response(
                200,
                json=[
                    {"sender": "ai", "message": "Tell me about FastAPI.", "sent_at": "2026-12-16T00:00:00Z"},
                    {"sender": "user", "message": "I built production REST APIs.", "sent_at": "2026-12-16T00:00:10Z"},
                ],
            )
        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(beyond_presence_api_key="bey-secret", beyond_presence_avatar_id="avatar_123")
    adapter = BeyondPresenceAdapter(settings, http_client=mock_client)
    conv_id, messages = adapter.fetch_transcript(agent_id="agent_123")
    assert conv_id == "conv_77"
    assert len(messages) == 2
    assert messages[1]["sender"] == "user"
