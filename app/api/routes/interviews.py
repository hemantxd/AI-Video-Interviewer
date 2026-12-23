from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import (
    enforce_standard_rate_limit,
    get_current_user,
    get_embedding_client,
    get_llm_client,
    get_optional_current_user,
    get_video_adapter,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.exceptions import ForbiddenError, UnauthorizedError, ValidationAppError
from app.core.logging import interview_id_ctx
from app.integrations.beyond_presence import PRIVACY_NOTICE, VideoAdapterProtocol
from app.integrations.gemini_embeddings import EmbeddingClientProtocol
from app.integrations.groq_client import LLMServiceProtocol
from app.models.candidate import Candidate
from app.models.interview import Interview
from app.models.user import User
from app.schemas.interview import (
    AnswerSubmitRequest,
    AnswerSubmitResponse,
    CurrentQuestionResponse,
    InterviewCreateRequest,
    InterviewDeleteResponse,
    InterviewEndRequest,
    InterviewHistoryItem,
    InterviewResponse,
    QuestionOut,
    VideoSessionRequest,
    VideoSessionResponse,
)
from app.services.interview_engine import InterviewEngineService
from app.services.interview_planner import InterviewPlannerService
from app.services.rag_service import RAGService

router = APIRouter(prefix="/interviews", tags=["interviews"])


def _verify_interview_access(interview: Interview, current_user: User | None) -> None:
    if interview.user_id is None:
        return
    if current_user is None:
        raise UnauthorizedError("Please sign in to access this interview.")
    if interview.user_id != current_user.id:
        raise ForbiddenError("You do not have access to this interview.")


def _serialize_interview(interview: Interview) -> InterviewResponse:
    questions = [
        QuestionOut(
            question_id=q.id,
            sequence_number=q.sequence_number,
            question_text=q.question_text,
            category=q.category,
            difficulty=q.difficulty,
            competency=q.competency,
            relevance_reason=q.relevance_reason,
            evaluation_criteria=q.evaluation_criteria,
        )
        for q in sorted(interview.questions, key=lambda x: x.sequence_number)
    ]
    return InterviewResponse(
        interview_id=interview.id,
        candidate_id=interview.candidate_id,
        resume_id=interview.resume_id,
        mode=interview.mode,
        status=interview.status,
        current_question_index=interview.current_question_index,
        total_questions=len(questions),
        answered_count=len(interview.answers),
        questions=questions,
        conversation_history=list(interview.conversation_history or []),
        error_message=interview.error_message,
        started_at=interview.started_at,
        ended_at=interview.ended_at,
        created_at=interview.created_at,
    )


@router.get("", response_model=list[InterviewHistoryItem])
def list_my_interviews(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[InterviewHistoryItem]:
    interviews = list(
        db.execute(
            select(Interview)
            .where(Interview.user_id == current_user.id)
            .order_by(Interview.created_at.desc())
            .limit(50)
        ).scalars()
    )
    items: list[InterviewHistoryItem] = []
    for iv in interviews:
        cand = iv.candidate
        items.append(
            InterviewHistoryItem(
                interview_id=iv.id,
                candidate_name=cand.name if cand else current_user.name,
                target_role=cand.target_role if cand else "Target Role",
                mode=iv.mode,
                status=iv.status,
                overall_score=iv.report.overall_score if iv.report else None,
                answered_count=len(iv.answers),
                total_questions=len(iv.questions),
                created_at=iv.created_at,
            )
        )
    return items


@router.post(
    "",
    response_model=InterviewResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_standard_rate_limit)],
)
def create_interview(
    payload: InterviewCreateRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
    embedding_client: EmbeddingClientProtocol = Depends(get_embedding_client),
    current_user: User | None = Depends(get_optional_current_user),
) -> InterviewResponse:
    cand = db.get(Candidate, payload.candidate_id)
    if cand and cand.user_id is not None:
        if current_user is None:
            raise UnauthorizedError("Please sign in to create an interview for this candidate.")
        if cand.user_id != current_user.id:
            raise ForbiddenError("You do not have access to this candidate.")

    rag_service = RAGService(settings=settings, embedding_client=embedding_client)
    planner = InterviewPlannerService(llm_client=llm_client, rag_service=rag_service)
    interview = planner.create_and_plan(
        db,
        candidate_id=payload.candidate_id,
        resume_id=payload.resume_id,
        mode=payload.mode,
        question_count=payload.question_count,
        rubric_weights=payload.rubric_weights,
        job_description=payload.job_description,
        user_id=current_user.id if current_user else None,
    )
    if current_user is not None:
        interview.user_id = current_user.id
        db.commit()
        db.refresh(interview)
    interview_id_ctx.set(str(interview.id))
    return _serialize_interview(interview)


@router.get("/{interview_id}", response_model=InterviewResponse)
def get_interview(
    interview_id: UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
    current_user: User | None = Depends(get_optional_current_user),
) -> InterviewResponse:
    interview_id_ctx.set(str(interview_id))
    engine = InterviewEngineService(settings=settings, llm_client=llm_client)
    interview = engine.get_interview(db, interview_id)
    _verify_interview_access(interview, current_user)
    return _serialize_interview(interview)


@router.post("/{interview_id}/start", response_model=InterviewResponse)
def start_interview(
    interview_id: UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
    current_user: User | None = Depends(get_optional_current_user),
) -> InterviewResponse:
    interview_id_ctx.set(str(interview_id))
    engine = InterviewEngineService(settings=settings, llm_client=llm_client)
    _verify_interview_access(engine.get_interview(db, interview_id), current_user)
    interview = engine.start_interview(db, interview_id)
    return _serialize_interview(interview)


@router.get("/{interview_id}/current-question", response_model=CurrentQuestionResponse)
def get_current_question(
    interview_id: UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
    current_user: User | None = Depends(get_optional_current_user),
) -> CurrentQuestionResponse:
    interview_id_ctx.set(str(interview_id))
    engine = InterviewEngineService(settings=settings, llm_client=llm_client)
    interview, question, total = engine.get_current_question(db, interview_id)
    _verify_interview_access(interview, current_user)
    question_out = (
        QuestionOut(
            question_id=question.id,
            sequence_number=question.sequence_number,
            question_text=question.question_text,
            category=question.category,
            difficulty=question.difficulty,
            competency=question.competency,
            relevance_reason=question.relevance_reason,
            evaluation_criteria=question.evaluation_criteria,
        )
        if question is not None
        else None
    )
    return CurrentQuestionResponse(
        interview_id=interview.id,
        interview_status=interview.status,
        current_question_index=interview.current_question_index,
        total_questions=total,
        question=question_out,
    )


@router.post(
    "/{interview_id}/answers",
    response_model=AnswerSubmitResponse,
    dependencies=[Depends(enforce_standard_rate_limit)],
)
def submit_answer(
    interview_id: UUID,
    payload: AnswerSubmitRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
    current_user: User | None = Depends(get_optional_current_user),
) -> AnswerSubmitResponse:
    interview_id_ctx.set(str(interview_id))
    engine = InterviewEngineService(settings=settings, llm_client=llm_client)
    _verify_interview_access(engine.get_interview(db, interview_id), current_user)
    return engine.submit_answer(
        db,
        interview_id=interview_id,
        question_id=payload.question_id,
        answer_text=payload.answer_text,
        answer_source=payload.answer_source,
    )


@router.post("/{interview_id}/end", response_model=InterviewResponse)
def end_interview(
    interview_id: UUID,
    payload: InterviewEndRequest | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
    video_adapter: VideoAdapterProtocol = Depends(get_video_adapter),
    current_user: User | None = Depends(get_optional_current_user),
) -> InterviewResponse:
    interview_id_ctx.set(str(interview_id))
    engine = InterviewEngineService(settings=settings, llm_client=llm_client)
    reason = payload.reason if payload else "early_exit"
    interview = engine.get_interview(db, interview_id)
    _verify_interview_access(interview, current_user)

    if interview.mode == "video" and not interview.answers:
        bey_meta = (interview.question_plan or {}).get("_bey") or {}
        conv_id, messages = video_adapter.fetch_transcript(
            agent_id=bey_meta.get("agent_id"),
            conversation_id=bey_meta.get("conversation_id"),
        )
        if messages:
            engine.sync_video_transcript(db, interview, messages=messages, conversation_id=conv_id)

    interview = engine.end_interview(db, interview_id, reason=reason)
    return _serialize_interview(interview)


@router.post(
    "/{interview_id}/video-session",
    response_model=VideoSessionResponse,
    dependencies=[Depends(enforce_standard_rate_limit)],
)
def create_video_session(
    interview_id: UUID,
    payload: VideoSessionRequest | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
    video_adapter: VideoAdapterProtocol = Depends(get_video_adapter),
    current_user: User | None = Depends(get_optional_current_user),
) -> VideoSessionResponse:
    interview_id_ctx.set(str(interview_id))
    engine = InterviewEngineService(settings=settings, llm_client=llm_client)
    interview = engine.get_interview(db, interview_id)
    _verify_interview_access(interview, current_user)

    if payload is None or not payload.consent_granted:
        raise ValidationAppError(
            "Explicit microphone and camera consent is required before initiating a video avatar session.",
            error_code="video_consent_required",
            details={"privacy_notice": PRIVACY_NOTICE},
        )

    candidate = db.get(Candidate, interview.candidate_id)
    candidate_name = candidate.name if candidate else "Candidate"
    target_role = candidate.target_role if candidate else "Target Role"
    ordered_questions = sorted(interview.questions, key=lambda q: q.sequence_number)
    resume_summary = (
        interview.resume.structured_profile.get("professional_summary")
        if interview.resume and interview.resume.structured_profile
        else None
    )

    session_resp = video_adapter.create_session(
        interview_id=interview.id,
        candidate_name=candidate_name,
        target_role=target_role,
        questions=[q.question_text for q in ordered_questions],
        resume_summary=resume_summary,
    )
    if session_resp.available:
        plan = dict(interview.question_plan or {})
        plan["_bey"] = {
            "agent_id": session_resp.agent_id,
            "conversation_id": session_resp.session_id,
        }
        interview.question_plan = plan
        interview.video_session_id = session_resp.session_id or session_resp.agent_id
        db.commit()
    return session_resp


@router.delete("/{interview_id}", response_model=InterviewDeleteResponse)
def delete_interview(
    interview_id: UUID,
    delete_resume: bool = Query(default=True),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
    video_adapter: VideoAdapterProtocol = Depends(get_video_adapter),
    current_user: User | None = Depends(get_optional_current_user),
) -> InterviewDeleteResponse:
    interview_id_ctx.set(str(interview_id))
    engine = InterviewEngineService(settings=settings, llm_client=llm_client)
    interview = engine.get_interview(db, interview_id)
    _verify_interview_access(interview, current_user)
    bey_agent_id = ((interview.question_plan or {}).get("_bey") or {}).get("agent_id")
    resp = engine.delete_interview(db, interview_id, delete_resume=delete_resume)
    if bey_agent_id:
        video_adapter.delete_agent(bey_agent_id)
    return resp
