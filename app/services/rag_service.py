import math
import re
import uuid
from typing import Any
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.logging import get_logger
from app.integrations.gemini_embeddings import EmbeddingClientProtocol
from app.models.document_chunk import DocumentChunk

logger = get_logger(__name__)


def chunk_text(text: str, *, chunk_size: int = 650, overlap: int = 100, max_chunks: int = 24) -> list[str]:
    """Split text into compact, overlapping paragraph-aware chunks suitable for RAG."""
    cleaned = re.sub(r"\r\n?", "\n", text or "").strip()
    if not cleaned:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: list[str] = []
    buffer = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            # Flush existing buffer first
            if buffer:
                chunks.append(buffer.strip())
                buffer = ""
            # Slice oversized paragraph with overlap
            start = 0
            step = max(1, chunk_size - overlap)
            while start < len(para) and len(chunks) < max_chunks:
                piece = para[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
                start += step
        elif not buffer:
            buffer = para
        elif len(buffer) + len(para) + 2 <= chunk_size:
            buffer = f"{buffer}\n\n{para}"
        else:
            chunks.append(buffer.strip())
            tail = buffer[-overlap:].strip() if overlap > 0 else ""
            buffer = f"{tail}\n\n{para}".strip() if tail and len(tail) + len(para) + 2 <= chunk_size else para
        if len(chunks) >= max_chunks:
            break

    if buffer and len(chunks) < max_chunks:
        chunks.append(buffer.strip())
    return chunks[:max_chunks]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    return dot / denom if denom > 0 else 0.0


def compact_profile_for_prompt(profile: dict[str, Any]) -> dict[str, Any]:
    """Strip verbose/duplicate resume fields before sending to Groq to minimize prompt tokens."""
    skills_flat: list[str] = []
    for values in (profile.get("skills_by_category") or {}).values():
        if isinstance(values, list):
            for s in values:
                if s not in skills_flat:
                    skills_flat.append(str(s))

    projects = [
        {
            "name": p.get("name", ""),
            "tech": (p.get("technologies") or [])[:6],
        }
        for p in (profile.get("projects_and_technologies") or [])[:4]
        if isinstance(p, dict)
    ]
    exp = [
        {
            "role": e.get("role_title", ""),
            "org": e.get("organization", ""),
        }
        for e in (profile.get("relevant_experience") or [])[:3]
        if isinstance(e, dict)
    ]
    return {
        "summary": str(profile.get("professional_summary", ""))[:320],
        "skills": skills_flat[:18],
        "experience": exp,
        "projects": projects,
        "seniority": profile.get("seniority_estimate", "unknown"),
        "gaps": (profile.get("potential_gaps") or [])[:4],
    }


class RAGService:
    """Indexes resume, JD, and knowledge docs using Google AI Studio embeddings and retrieves compact snippets."""

    def __init__(self, settings: Settings, embedding_client: EmbeddingClientProtocol) -> None:
        self.settings = settings
        self.embedding_client = embedding_client

    @property
    def is_enabled(self) -> bool:
        return self.embedding_client.is_configured

    def index_document(
        self,
        db: Session,
        *,
        source_type: str,
        text: str,
        title: str = "",
        user_id: UUID | None = None,
        resume_id: UUID | None = None,
        interview_id: UUID | None = None,
        role_tag: str | None = None,
        doc_group_id: UUID | None = None,
    ) -> list[DocumentChunk]:
        if not self.is_enabled:
            return []

        chunks = chunk_text(text)
        if not chunks:
            return []

        vectors = self.embedding_client.embed_texts(chunks, task_type="RETRIEVAL_DOCUMENT")
        if len(vectors) != len(chunks):
            logger.warning(
                "Skipping RAG indexing due to embedding mismatch",
                extra={"extra_fields": {"source_type": source_type, "chunks": len(chunks), "vectors": len(vectors)}},
            )
            return []

        group_id = doc_group_id or uuid.uuid4()
        rows: list[DocumentChunk] = []
        for idx, (content, emb) in enumerate(zip(chunks, vectors)):
            row = DocumentChunk(
                doc_group_id=group_id,
                user_id=user_id,
                resume_id=resume_id,
                interview_id=interview_id,
                source_type=source_type,
                title=title[:200],
                role_tag=role_tag[:120] if role_tag else None,
                chunk_index=idx,
                content=content,
                embedding=emb,
            )
            db.add(row)
            rows.append(row)
        db.commit()
        logger.info(
            "RAG document indexed",
            extra={"extra_fields": {"source_type": source_type, "chunk_count": len(rows)}},
        )
        return rows

    def retrieve_context(
        self,
        db: Session,
        *,
        query: str,
        user_id: UUID | None = None,
        resume_id: UUID | None = None,
        interview_id: UUID | None = None,
        top_k: int | None = None,
        max_chars: int | None = None,
    ) -> str:
        """Return compact, relevant snippet text strictly bounded to save Groq prompt tokens."""
        if not self.is_enabled or not query.strip():
            return ""

        filters = []
        if resume_id is not None:
            filters.append(DocumentChunk.resume_id == resume_id)
        if interview_id is not None:
            filters.append(DocumentChunk.interview_id == interview_id)
        if user_id is not None:
            filters.append((DocumentChunk.source_type == "knowledge") & (DocumentChunk.user_id == user_id))
        else:
            filters.append((DocumentChunk.source_type == "knowledge") & (DocumentChunk.user_id.is_(None)))

        candidates = list(db.execute(select(DocumentChunk).where(or_(*filters))).scalars())
        if not candidates:
            return ""

        q_vec = self.embedding_client.embed_query(query)
        if not q_vec:
            return ""

        scored = [
            (cosine_similarity(q_vec, row.embedding), row)
            for row in candidates
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)

        limit_k = top_k or self.settings.rag_top_k
        char_budget = max_chars or self.settings.rag_max_context_chars
        selected: list[str] = []
        used = 0
        for score, row in scored[:limit_k]:
            if score <= 0.1:
                continue
            label = row.source_type.upper()
            snippet = f"[{label}] {row.content.strip()}"
            if used + len(snippet) > char_budget:
                remaining = char_budget - used
                if remaining < 80:
                    break
                snippet = snippet[:remaining].rstrip() + "..."
            selected.append(snippet)
            used += len(snippet) + 1
            if used >= char_budget:
                break

        return "\n".join(selected)
