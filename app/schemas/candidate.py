from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class CandidateCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    target_role: str = Field(..., min_length=2, max_length=120)

    @field_validator("name", "target_role", mode="before")
    @classmethod
    def strip_text(cls, value: str) -> str:
        if isinstance(value, str):
            return " ".join(value.strip().split())
        return value


class CandidateResponse(BaseModel):
    candidate_id: UUID
    name: str
    target_role: str
    status: Literal["created"] = "created"
    created_at: datetime
