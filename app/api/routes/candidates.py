from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.dependencies import enforce_standard_rate_limit, get_optional_current_user
from app.core.database import get_db
from app.models.candidate import Candidate
from app.models.user import User
from app.schemas.candidate import CandidateCreate, CandidateResponse

router = APIRouter(prefix="/candidates", tags=["candidates"])


@router.post(
    "",
    response_model=CandidateResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_standard_rate_limit)],
)
def create_candidate(
    payload: CandidateCreate,
    db: Session = Depends(get_db),
    current_user: User | None = Depends(get_optional_current_user),
) -> CandidateResponse:
    candidate = Candidate(
        user_id=current_user.id if current_user else None,
        name=payload.name,
        target_role=payload.target_role,
    )
    db.add(candidate)
    db.commit()
    db.refresh(candidate)
    return CandidateResponse(
        candidate_id=candidate.id,
        name=candidate.name,
        target_role=candidate.target_role,
        status="created",
        created_at=candidate.created_at,
    )
