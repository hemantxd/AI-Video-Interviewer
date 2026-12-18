from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class ExperienceEntry(BaseModel):
    role_title: str = "Unknown"
    organization: str = "Unknown"
    duration: str = "Unknown"
    highlights: list[str] = Field(default_factory=list)


class ProjectEntry(BaseModel):
    name: str
    description: str = ""
    technologies: list[str] = Field(default_factory=list)


class StructuredResumeProfile(BaseModel):
    candidate_name_detected: str | None = None
    professional_summary: str
    skills_by_category: dict[str, list[str]] = Field(default_factory=dict)
    relevant_experience: list[ExperienceEntry] = Field(default_factory=list)
    projects_and_technologies: list[ProjectEntry] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    notable_achievements: list[str] = Field(default_factory=list)
    seniority_estimate: Literal["junior", "mid", "senior", "lead", "unknown"] = "unknown"
    seniority_confidence: Literal["low", "medium", "high"] = "low"
    areas_to_validate: list[str] = Field(default_factory=list)
    question_opportunities: list[str] = Field(default_factory=list)
    potential_gaps: list[str] = Field(default_factory=list)


class ResumeUploadResponse(BaseModel):
    resume_id: UUID
    candidate_id: UUID
    original_filename: str
    processing_status: str
    structured_profile: StructuredResumeProfile | None = None
    created_at: datetime


class ResumeStatusResponse(BaseModel):
    resume_id: UUID
    candidate_id: UUID
    processing_status: str
    error_message: str | None = None


class ResumeProfileResponse(BaseModel):
    resume_id: UUID
    candidate_id: UUID
    original_filename: str
    processing_status: str
    structured_profile: StructuredResumeProfile | None = None
    created_at: datetime
