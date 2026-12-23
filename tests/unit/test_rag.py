import json

import httpx
from sqlalchemy import select

from app.api.dependencies import get_embedding_client
from app.core.config import Settings
from app.integrations.gemini_embeddings import GeminiEmbeddingClient
from app.models.document_chunk import DocumentChunk
from app.prompts.evaluation import build_answer_evaluation_user_prompt
from app.prompts.question_generation import build_interview_plan_user_prompt
from app.services.rag_service import (
    RAGService,
    chunk_text,
    compact_profile_for_prompt,
    cosine_similarity,
)
from tests.conftest import make_sample_pdf_bytes


class FakeEmbeddingClient:
    """Deterministic bag-of-keywords embedding client for testing RAG without network calls."""

    def __init__(self, configured: bool = True) -> None:
        self._configured = configured
        self.keywords = ["python", "fastapi", "postgres", "redis", "rag", "kubernetes", "latency", "backend"]

    @property
    def is_configured(self) -> bool:
        return self._configured

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return [float(low.count(kw)) for kw in self.keywords]

    def embed_texts(self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        if not self._configured:
            return []
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if not self._configured:
            return []
        return self._vec(text)


def test_chunk_text_splits_paragraphs_and_caps_chunks() -> None:
    text = "\n\n".join([f"Paragraph {i}: " + ("backend fastapi " * 25) for i in range(6)])
    chunks = chunk_text(text, chunk_size=300, overlap=50, max_chunks=4)
    assert 1 <= len(chunks) <= 4
    assert all(len(c) <= 300 for c in chunks)
    assert chunk_text("   ") == []


def test_cosine_similarity_basic() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0


def test_compact_profile_for_prompt_reduces_verbose_fields() -> None:
    profile = {
        "professional_summary": "A" * 500,
        "skills_by_category": {
            "Languages": ["Python", "SQL", "Go"],
            "Extra": ["Python", "FastAPI"],
        },
        "relevant_experience": [
            {"role_title": f"Role {i}", "organization": f"Org {i}", "highlights": ["long" * 50]}
            for i in range(5)
        ],
        "projects_and_technologies": [
            {"name": f"Proj {i}", "description": "verbose " * 40, "technologies": [f"T{j}" for j in range(10)]}
            for i in range(6)
        ],
        "seniority_estimate": "mid",
        "potential_gaps": ["g1", "g2", "g3", "g4", "g5"],
        "question_opportunities": ["should be stripped"],
    }
    compact = compact_profile_for_prompt(profile)
    assert len(compact["summary"]) == 320
    assert compact["skills"] == ["Python", "SQL", "Go", "FastAPI"]
    assert len(compact["experience"]) == 3
    assert "highlights" not in compact["experience"][0]
    assert len(compact["projects"]) == 4
    assert len(compact["projects"][0]["tech"]) == 6
    assert len(compact["gaps"]) == 4
    assert "question_opportunities" not in compact


def test_gemini_embedding_client_single_and_batch_mocked() -> None:
    seen_requests: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), body))
        if ":embedContent" in request.url.path:
            return httpx.Response(200, json={"embedding": {"values": [0.1, 0.2, 0.3]}})
        if ":batchEmbedContents" in request.url.path:
            count = len(body["requests"])
            return httpx.Response(
                200,
                json={"embeddings": [{"values": [float(i), 0.5, 0.9]} for i in range(count)]},
            )
        return httpx.Response(404, json={"error": "not found"})

    settings = Settings(
        app_env="test",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-001",
        rag_embedding_dim=128,
    )
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = GeminiEmbeddingClient(settings=settings, http_client=http_client)
    assert client.is_configured is True

    batch_vecs = client.embed_texts(["doc one", "doc two"])
    assert len(batch_vecs) == 2
    assert batch_vecs[0] == [0.0, 0.5, 0.9]
    assert seen_requests[0][1]["requests"][0]["outputDimensionality"] == 128
    assert seen_requests[0][1]["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"

    q_vec = client.embed_query("fastapi question")
    assert q_vec == [0.1, 0.2, 0.3]
    assert ":embedContent" in seen_requests[1][0]
    assert seen_requests[1][1]["taskType"] == "RETRIEVAL_QUERY"

    http_client.close()


def test_prompts_include_fenced_rag_context_only_when_present() -> None:
    p_empty = build_interview_plan_user_prompt(
        candidate_name="Alex",
        target_role="Backend Engineer",
        structured_profile={"skills": ["Python"]},
        question_count=5,
    )
    assert "rag_context" not in p_empty

    p_rag = build_interview_plan_user_prompt(
        candidate_name="Alex",
        target_role="Backend Engineer",
        structured_profile={"skills": ["Python"]},
        question_count=5,
        rag_context="[JD] Must know FastAPI and PostgreSQL.",
    )
    assert "rag_context" in p_rag
    assert "Must know FastAPI" in p_rag

    e_empty = build_answer_evaluation_user_prompt(
        target_role="Backend Engineer",
        question_text="Explain indexing",
        category="technical",
        difficulty="medium",
        competency="Databases",
        evaluation_criteria=["B-tree"],
        answer_text="Indexes speed up reads.",
    )
    assert "reference_context" not in e_empty

    e_rag = build_answer_evaluation_user_prompt(
        target_role="Backend Engineer",
        question_text="Explain indexing",
        category="technical",
        difficulty="medium",
        competency="Databases",
        evaluation_criteria=["B-tree"],
        answer_text="Indexes speed up reads.",
        reference_context="[KNOWLEDGE] Composite index ordering matters.",
    )
    assert "reference_context" in e_rag
    assert "Composite index ordering" in e_rag


def test_rag_knowledge_crud_and_interview_jd_retrieval(test_context: dict) -> None:
    client = test_context["client"]
    fake_llm = test_context["llm"]
    session_factory = test_context["session_factory"]
    fake_emb = FakeEmbeddingClient(configured=True)

    # Override embedding dependency for this test app
    client.app.dependency_overrides[get_embedding_client] = lambda: fake_emb

    # Health reports RAG configured
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["rag_configured"] is True

    # Sign up a user to manage knowledge docs
    signup = client.post(
        "/api/v1/auth/signup",
        json={"name": "Rag User", "email": "rag@example.com", "password": "password123"},
    )
    assert signup.status_code == 201

    # Add a knowledge doc
    add_resp = client.post(
        "/api/v1/knowledge",
        json={
            "title": "FastAPI Prep Notes",
            "role_tag": "Backend Engineer",
            "content": "FastAPI dependency injection, async PostgreSQL pooling, and Redis caching reduce latency.",
        },
    )
    assert add_resp.status_code == 201
    doc_id = add_resp.json()["doc_group_id"]
    assert add_resp.json()["chunk_count"] >= 1

    # List docs
    list_resp = client.get("/api/v1/knowledge")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1
    assert list_resp.json()[0]["doc_group_id"] == doc_id

    # Create candidate, upload resume, create interview with JD
    cand_id = client.post(
        "/api/v1/candidates",
        json={"name": "Rag User", "target_role": "Backend Engineer"},
    ).json()["candidate_id"]

    pdf_bytes = make_sample_pdf_bytes(
        "Rag User - Backend Engineer\nExperience: Built FastAPI APIs with PostgreSQL and reduced p95 latency by 40%."
    )
    res = client.post(
        f"/api/v1/candidates/{cand_id}/resume",
        files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert res.status_code == 201
    resume_id = res.json()["resume_id"]

    iv = client.post(
        "/api/v1/interviews",
        json={
            "candidate_id": cand_id,
            "resume_id": resume_id,
            "mode": "text",
            "question_count": 5,
            "job_description": "Seeking Backend Engineer skilled in FastAPI, PostgreSQL indexing, and Redis caching.",
        },
    )
    assert iv.status_code == 201
    interview_id = iv.json()["interview_id"]

    # Confirm compact profile & RAG context were passed to LLM planner
    assert fake_llm.last_profile is not None
    assert "skills" in fake_llm.last_profile
    assert "question_opportunities" not in fake_llm.last_profile
    assert "[JD]" in fake_llm.last_rag_context or "[KNOWLEDGE]" in fake_llm.last_rag_context

    # Confirm chunks exist in DB
    with session_factory() as db:
        chunks = list(db.execute(select(DocumentChunk)).scalars())
        source_types = {c.source_type for c in chunks}
        assert {"knowledge", "resume", "jd"}.issubset(source_types)

    # Start, answer first question, end, and generate report (verifies RAG reference_context during eval)
    client.post(f"/api/v1/interviews/{interview_id}/start")
    first_q = iv.json()["questions"][0]["question_id"]
    ans = client.post(
        f"/api/v1/interviews/{interview_id}/answers",
        json={
            "question_id": first_q,
            "answer_text": "I optimize FastAPI endpoints using PostgreSQL composite indexes and Redis caching.",
            "answer_source": "text",
        },
    )
    assert ans.status_code == 200
    client.post(f"/api/v1/interviews/{interview_id}/end", json={"reason": "early_exit"})
    rep = client.get(f"/api/v1/interviews/{interview_id}/report")
    assert rep.status_code == 200
    assert fake_llm.last_reference_context != ""

    # Delete knowledge doc
    del_resp = client.delete(f"/api/v1/knowledge/{doc_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert client.get("/api/v1/knowledge").json() == []


def test_rag_service_noop_when_unconfigured(test_context: dict) -> None:
    session_factory = test_context["session_factory"]
    settings = test_context["settings"]
    rag = RAGService(settings=settings, embedding_client=FakeEmbeddingClient(configured=False))
    with session_factory() as db:
        assert rag.index_document(db, source_type="resume", text="Sample resume text.") == []
        assert rag.retrieve_context(db, query="python") == ""
