from typing import Any, Protocol
from uuid import UUID

import httpx

from app.core.config import Settings
from app.core.logging import get_logger
from app.schemas.interview import VideoSessionResponse

logger = get_logger(__name__)

PRIVACY_NOTICE = (
    "By starting a video session, you consent to microphone/camera access and real-time audio/video "
    "processing by Beyond Presence. AI Interviewer stores your interview transcript and evaluation report, "
    "not raw video or audio recordings."
)


class VideoAdapterProtocol(Protocol):
    @property
    def is_configured(self) -> bool: ...

    def create_session(
        self,
        *,
        interview_id: UUID,
        candidate_name: str,
        target_role: str,
        questions: list[str] | None = None,
        resume_summary: str | None = None,
    ) -> VideoSessionResponse: ...

    def fetch_transcript(
        self,
        *,
        agent_id: str | None,
        conversation_id: str | None = None,
    ) -> tuple[str | None, list[dict[str, Any]]]: ...

    def delete_agent(self, agent_id: str | None) -> None: ...


def build_interview_agent_prompt(
    *,
    candidate_name: str,
    target_role: str,
    questions: list[str],
    resume_summary: str | None = None,
) -> tuple[str, str]:
    """Build a concise system prompt and greeting for the Beyond Presence interview avatar."""
    q_lines = "\n".join(f"{idx}. {q}" for idx, q in enumerate(questions, start=1))
    summary_block = f"Candidate resume summary: {resume_summary}\n\n" if resume_summary else ""
    first_q = questions[0] if questions else f"Tell me about your background for {target_role}."

    greeting = (
        f"Hi {candidate_name}! Welcome to your mock interview for {target_role}. "
        f"I will ask you one question at a time. Let's start: {first_q}"
    )[:950]

    system_prompt = (
        f"You are a professional, friendly mock interviewer interviewing {candidate_name} "
        f"for the role of {target_role}.\n"
        f"{summary_block}"
        "Follow these strict rules:\n"
        "1. Ask ONE question at a time from the planned list below in order.\n"
        "2. Wait for the candidate to finish answering before moving to the next question.\n"
        "3. Give only a brief, neutral 1-sentence acknowledgement after each answer. "
        "Do NOT give coaching, scores, or ideal answers during the interview.\n"
        "4. Keep responses concise (under 3 sentences) so the spoken interview feels natural.\n"
        "5. After the final question is answered, thank the candidate and tell them to click 'Finish & Get Score'.\n\n"
        f"Planned interview questions:\n{q_lines}"
    )[:9500]

    return system_prompt, greeting


class BeyondPresenceAdapter:
    """
    Adapter for Beyond Presence (`https://api.bey.dev/v1`).
    - Creates a personalized Managed Agent using `BEYOND_PRESENCE_AVATAR_ID` (or uses `BEYOND_PRESENCE_AGENT_ID`).
    - Attempts `POST /v1/livekit-rooms` for direct WebRTC transport; if the account plan does not include
      programmatic LiveKit rooms (HTTP 402), seamlessly returns `embed_url = https://bey.chat/{agent_id}`
      which works on all Beyond Presence plans for live avatar audio/video + mic input.
    """

    def __init__(self, settings: Settings, http_client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._http_client = http_client

    @property
    def is_configured(self) -> bool:
        return bool(
            self.settings.beyond_presence_api_key
            and (self.settings.beyond_presence_agent_id or self.settings.beyond_presence_avatar_id)
        )

    def _post(self, path: str, json_body: dict[str, Any]) -> httpx.Response:
        base_url = self.settings.beyond_presence_api_url.rstrip("/")
        headers = {
            "x-api-key": self.settings.beyond_presence_api_key,
            "Content-Type": "application/json",
        }
        url = f"{base_url}{path}"
        if self._http_client is not None:
            return self._http_client.post(url, headers=headers, json=json_body)
        with httpx.Client(timeout=self.settings.beyond_presence_timeout_seconds) as client:
            return client.post(url, headers=headers, json=json_body)

    def _get(self, path: str) -> httpx.Response:
        base_url = self.settings.beyond_presence_api_url.rstrip("/")
        headers = {"x-api-key": self.settings.beyond_presence_api_key}
        url = f"{base_url}{path}"
        if self._http_client is not None:
            return self._http_client.get(url, headers=headers)
        with httpx.Client(timeout=self.settings.beyond_presence_timeout_seconds) as client:
            return client.get(url, headers=headers)

    def _delete(self, path: str) -> httpx.Response:
        base_url = self.settings.beyond_presence_api_url.rstrip("/")
        headers = {"x-api-key": self.settings.beyond_presence_api_key}
        url = f"{base_url}{path}"
        if self._http_client is not None:
            return self._http_client.delete(url, headers=headers)
        with httpx.Client(timeout=self.settings.beyond_presence_timeout_seconds) as client:
            return client.delete(url, headers=headers)

    def create_session(
        self,
        *,
        interview_id: UUID,
        candidate_name: str,
        target_role: str,
        questions: list[str] | None = None,
        resume_summary: str | None = None,
    ) -> VideoSessionResponse:
        if not self.is_configured:
            return VideoSessionResponse(
                interview_id=interview_id,
                available=False,
                fallback_to_text=True,
                message=(
                    "Beyond Presence video credentials are not configured on the server. "
                    "You can continue seamlessly in Text Interview mode."
                ),
                privacy_notice=PRIVACY_NOTICE,
            )

        agent_id = self.settings.beyond_presence_agent_id or None
        created_ephemeral_agent = False

        try:
            # Create a tailored interview agent whenever avatar_id is configured and no fixed agent_id overrides it
            if not agent_id and self.settings.beyond_presence_avatar_id:
                system_prompt, greeting = build_interview_agent_prompt(
                    candidate_name=candidate_name,
                    target_role=target_role,
                    questions=questions or [],
                    resume_summary=resume_summary,
                )
                agent_resp = self._post(
                    "/agents",
                    {
                        "name": f"Interviewer ({target_role[:40]})",
                        "avatar_id": self.settings.beyond_presence_avatar_id,
                        "system_prompt": system_prompt,
                        "greeting": greeting,
                        "language": "en",
                    },
                )
                if agent_resp.status_code >= 400:
                    logger.warning(
                        "Beyond Presence agent creation failed",
                        extra={
                            "interview_id": str(interview_id),
                            "extra_fields": {"status_code": agent_resp.status_code},
                        },
                    )
                    return VideoSessionResponse(
                        interview_id=interview_id,
                        available=False,
                        fallback_to_text=True,
                        message="Could not start Beyond Presence avatar right now. Switch to Text Interview mode.",
                        privacy_notice=PRIVACY_NOTICE,
                    )
                agent_id = agent_resp.json().get("id")
                created_ephemeral_agent = True

            if not agent_id:
                return VideoSessionResponse(
                    interview_id=interview_id,
                    available=False,
                    fallback_to_text=True,
                    message="No Beyond Presence agent or avatar configured.",
                    privacy_notice=PRIVACY_NOTICE,
                )

            # Try programmatic LiveKit room first (available on Growth Plan+)
            room_resp = self._post(
                "/livekit-rooms",
                {
                    "agent_id": agent_id,
                    "user_name": candidate_name,
                    "tags": {"interview_id": str(interview_id)},
                },
            )
            if room_resp.status_code < 400:
                data = room_resp.json()
                return VideoSessionResponse(
                    interview_id=interview_id,
                    available=True,
                    session_id=data.get("id"),
                    agent_id=agent_id,
                    embed_url=f"https://bey.chat/{agent_id}",
                    livekit_url=data.get("livekit_url") or data.get("url"),
                    livekit_token=data.get("livekit_token"),
                    fallback_to_text=True,
                    message="Beyond Presence video avatar connected.",
                    privacy_notice=PRIVACY_NOTICE,
                )

            # On Free/Starter plan (402), bey.chat/{agent_id} works on any plan
            if room_resp.status_code == 402:
                return VideoSessionResponse(
                    interview_id=interview_id,
                    available=True,
                    session_id=None,
                    agent_id=agent_id,
                    embed_url=f"https://bey.chat/{agent_id}",
                    fallback_to_text=True,
                    message="Beyond Presence avatar ready. Allow microphone access to speak your answers.",
                    privacy_notice=PRIVACY_NOTICE,
                )

            logger.warning(
                "Beyond Presence room request rejected",
                extra={
                    "interview_id": str(interview_id),
                    "extra_fields": {"status_code": room_resp.status_code},
                },
            )
            if created_ephemeral_agent:
                self.delete_agent(agent_id)
            return VideoSessionResponse(
                interview_id=interview_id,
                available=False,
                fallback_to_text=True,
                message="Beyond Presence video service returned an error. Switch to Text Interview mode.",
                privacy_notice=PRIVACY_NOTICE,
            )
        except httpx.HTTPError:
            logger.warning("Beyond Presence unreachable", extra={"interview_id": str(interview_id)})
            return VideoSessionResponse(
                interview_id=interview_id,
                available=False,
                fallback_to_text=True,
                message="Could not reach Beyond Presence right now. Switch to Text Interview mode.",
                privacy_notice=PRIVACY_NOTICE,
            )

    def fetch_transcript(
        self,
        *,
        agent_id: str | None,
        conversation_id: str | None = None,
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Retrieve conversation messages from Beyond Presence for a finished video interview."""
        if not self.settings.beyond_presence_api_key or (not agent_id and not conversation_id):
            return conversation_id, []
        try:
            conv_id = conversation_id
            if not conv_id and agent_id:
                conv_resp = self._get("/conversations?limit=30")
                if conv_resp.status_code < 400:
                    payload = conv_resp.json()
                    items = payload.get("data", payload) if isinstance(payload, dict) else payload
                    if isinstance(items, list):
                        for item in items:
                            if isinstance(item, dict) and item.get("agent_id") == agent_id:
                                conv_id = item.get("id")
                                break
            if not conv_id:
                return None, []
            msg_resp = self._get(f"/conversations/{conv_id}/messages")
            if msg_resp.status_code >= 400:
                return conv_id, []
            messages = msg_resp.json()
            return conv_id, messages if isinstance(messages, list) else []
        except httpx.HTTPError:
            logger.warning("Failed fetching Beyond Presence transcript")
            return conversation_id, []

    def delete_agent(self, agent_id: str | None) -> None:
        if not agent_id or not self.settings.beyond_presence_api_key:
            return
        # Never delete a user's fixed configured agent_id
        if agent_id == self.settings.beyond_presence_agent_id:
            return
        try:
            self._delete(f"/agents/{agent_id}")
        except httpx.HTTPError:
            pass
