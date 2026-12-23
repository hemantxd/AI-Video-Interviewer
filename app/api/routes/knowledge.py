from uuid import UUID

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.dependencies import (
    enforce_standard_rate_limit,
    get_current_user,
    get_embedding_client,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.exceptions import ConfigurationAppError, NotFoundError
from app.integrations.gemini_embeddings import EmbeddingClientProtocol
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.services.rag_service import RAGService

router = APIRouter(prefix="/knowledge", tags=["knowledge"])


class KnowledgeCreateRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    content: str = Field(..., min_length=20, max_length=20000)
    role_tag: str | None = Field(default=None, max_length=120)


class KnowledgeDocSummary(BaseModel):
    doc_group_id: UUID
    title: str
    role_tag: str | None = None
    chunk_count: int


@router.post(
    "",
    response_model=KnowledgeDocSummary,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_standard_rate_limit)],
)
def add_knowledge_doc(
    payload: KnowledgeCreateRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    embedding_client: EmbeddingClientProtocol = Depends(get_embedding_client),
    current_user: User = Depends(get_current_user),
) -> KnowledgeDocSummary:
    rag = RAGService(settings=settings, embedding_client=embedding_client)
    if not rag.is_enabled:
        raise ConfigurationAppError(
            "GEMINI_API_KEY is not configured. Add a free Google AI Studio key in .env to index knowledge docs.",
            error_code="rag_not_configured",
        )
    rows = rag.index_document(
        db,
        source_type="knowledge",
        text=payload.content,
        title=payload.title.strip(),
        role_tag=payload.role_tag.strip() if payload.role_tag else None,
        user_id=current_user.id,
    )
    if not rows:
        raise ConfigurationAppError(
            "Failed to generate embeddings for this document. Verify your GEMINI_API_KEY and retry.",
            error_code="embedding_failed",
        )
    return KnowledgeDocSummary(
        doc_group_id=rows[0].doc_group_id,
        title=rows[0].title,
        role_tag=rows[0].role_tag,
        chunk_count=len(rows),
    )


@router.get("", response_model=list[KnowledgeDocSummary])
def list_knowledge_docs(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[KnowledgeDocSummary]:
    rows = db.execute(
        select(
            DocumentChunk.doc_group_id,
            DocumentChunk.title,
            DocumentChunk.role_tag,
            func.count(DocumentChunk.id).label("chunk_count"),
        )
        .where(
            DocumentChunk.source_type == "knowledge",
            DocumentChunk.user_id == current_user.id,
        )
        .group_by(DocumentChunk.doc_group_id, DocumentChunk.title, DocumentChunk.role_tag)
    ).all()
    return [
        KnowledgeDocSummary(
            doc_group_id=r.doc_group_id,
            title=r.title,
            role_tag=r.role_tag,
            chunk_count=int(r.chunk_count),
        )
        for r in rows
    ]


@router.delete("/{doc_group_id}")
def delete_knowledge_doc(
    doc_group_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict[str, object]:
    rows = list(
        db.execute(
            select(DocumentChunk).where(
                DocumentChunk.doc_group_id == doc_group_id,
                DocumentChunk.source_type == "knowledge",
                DocumentChunk.user_id == current_user.id,
            )
        ).scalars()
    )
    if not rows:
        raise NotFoundError("Knowledge document not found.", error_code="knowledge_not_found")
    for row in rows:
        db.delete(row)
    db.commit()
    return {"doc_group_id": str(doc_group_id), "deleted": True, "deleted_chunks": len(rows)}
