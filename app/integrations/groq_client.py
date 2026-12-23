import json
import time
from typing import Any, Protocol, TypeVar

import groq
from groq import Groq
from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.core.exceptions import (
    ConfigurationAppError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.core.logging import get_logger
from app.prompts.evaluation import (
    EVALUATION_SYSTEM_PROMPT,
    REPORT_SYNTHESIS_SYSTEM_PROMPT,
    build_answer_evaluation_user_prompt,
    build_report_synthesis_user_prompt,
)
from app.prompts.interviewer import (
    INTERVIEWER_SYSTEM_PROMPT,
    build_interviewer_turn_user_prompt,
)
from app.prompts.question_generation import (
    QUESTION_GENERATION_SYSTEM_PROMPT,
    build_interview_plan_user_prompt,
)
from app.prompts.resume_analysis import (
    RESUME_ANALYSIS_SYSTEM_PROMPT,
    build_resume_analysis_user_prompt,
)
from app.schemas.evaluation import AnswerEvaluationLLMOutput, FinalReportSynthesisLLMOutput
from app.schemas.interview import InterviewerTurnLLMOutput, InterviewPlanLLMOutput
from app.schemas.resume import StructuredResumeProfile

logger = get_logger(__name__)
TModel = TypeVar("TModel", bound=BaseModel)


class LLMServiceProtocol(Protocol):
    """Internal LLM service interface so providers can be swapped or mocked cleanly."""

    def analyze_resume(
        self, *, candidate_name: str, target_role: str, resume_text: str
    ) -> StructuredResumeProfile: ...

    def generate_interview_plan(
        self,
        *,
        candidate_name: str,
        target_role: str,
        structured_profile: dict[str, Any],
        question_count: int,
        rag_context: str = "",
    ) -> InterviewPlanLLMOutput: ...

    def generate_interviewer_response(
        self,
        *,
        candidate_name: str,
        target_role: str,
        answered_question: str,
        candidate_answer: str,
        next_question: str | None,
    ) -> InterviewerTurnLLMOutput: ...

    def evaluate_answer(
        self,
        *,
        target_role: str,
        question_text: str,
        category: str,
        difficulty: str,
        competency: str,
        evaluation_criteria: list[str] | dict[str, Any] | None,
        answer_text: str,
        reference_context: str = "",
    ) -> AnswerEvaluationLLMOutput: ...

    def generate_final_report(
        self,
        *,
        candidate_name: str,
        target_role: str,
        overall_score: float,
        category_scores: dict[str, float],
        answered_count: int,
        total_questions: int,
        question_evaluations: list[dict[str, Any]],
    ) -> FinalReportSynthesisLLMOutput: ...


def _make_strict_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate a JSON schema dictionary compatible with Groq structured outputs."""
    schema = model_cls.model_json_schema()

    def _normalize(node: Any) -> Any:
        if isinstance(node, dict):
            if node.get("type") == "object" and "additionalProperties" not in node:
                node["additionalProperties"] = False
            for value in node.values():
                _normalize(value)
        elif isinstance(node, list):
            for item in node:
                _normalize(item)
        return node

    return _normalize(schema)


def _strip_markdown_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class GroqLLMClient:
    """Groq API adapter with structured output validation, repair retry, and bounded backoff."""

    def __init__(self, settings: Settings, client: Groq | None = None) -> None:
        self.settings = settings
        self._client = client

    def _get_client(self) -> Groq:
        if self._client is not None:
            return self._client
        if not self.settings.groq_api_key:
            raise ConfigurationAppError(
                "GROQ_API_KEY is not configured on the server.",
                error_code="groq_not_configured",
            )
        self._client = Groq(
            api_key=self.settings.groq_api_key,
            timeout=self.settings.groq_timeout_seconds,
            max_retries=0,
        )
        return self._client

    def _request_completion(
        self,
        *,
        task_name: str,
        messages: list[dict[str, str]],
        response_format: dict[str, Any],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str:
        client = self._get_client()
        max_attempts = max(1, self.settings.groq_max_retries + 1)
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            start = time.monotonic()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.settings.groq_model,
                    "messages": messages,
                    "response_format": response_format,
                    "temperature": temperature,
                }
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens
                completion = client.chat.completions.create(**kwargs)
                elapsed_ms = round((time.monotonic() - start) * 1000, 1)
                usage = getattr(completion, "usage", None)
                logger.info(
                    "Groq completion succeeded",
                    extra={
                        "extra_fields": {
                            "task": task_name,
                            "model": self.settings.groq_model,
                            "latency_ms": elapsed_ms,
                            "prompt_tokens": getattr(usage, "prompt_tokens", None),
                            "completion_tokens": getattr(usage, "completion_tokens", None),
                            "total_tokens": getattr(usage, "total_tokens", None),
                        }
                    },
                )
                content = completion.choices[0].message.content
                if not content:
                    raise LLMProviderError("AI provider returned an empty response.")
                return content
            except groq.RateLimitError as exc:
                logger.warning("Groq rate limit hit", extra={"extra_fields": {"task": task_name}})
                raise LLMRateLimitError(
                    "AI provider is temporarily rate-limited. Your progress is saved—please retry shortly."
                ) from exc
            except groq.BadRequestError as exc:
                # Some models/endpoints reject strict json_schema; let caller fall back to json_object
                raise exc
            except groq.NotFoundError as exc:
                logger.error(
                    "Groq model not found",
                    extra={"extra_fields": {"task": task_name, "model": self.settings.groq_model}},
                )
                raise ConfigurationAppError(
                    f"Configured Groq model '{self.settings.groq_model}' is unavailable for your API key. "
                    "Update GROQ_MODEL in .env to an enabled model.",
                    error_code="groq_model_not_found",
                ) from exc
            except groq.AuthenticationError as exc:
                logger.error("Groq authentication failed", extra={"extra_fields": {"task": task_name}})
                raise ConfigurationAppError(
                    "AI provider credentials are invalid or expired.",
                    error_code="groq_auth_failed",
                ) from exc
            except groq.APITimeoutError as exc:
                last_error = exc
                logger.warning(
                    "Groq request timed out",
                    extra={"extra_fields": {"task": task_name, "attempt": attempt}},
                )
            except (groq.APIConnectionError, groq.InternalServerError) as exc:
                last_error = exc
                logger.warning(
                    "Transient Groq error",
                    extra={"extra_fields": {"task": task_name, "attempt": attempt}},
                )
            except groq.APIError as exc:
                logger.error(
                    "Groq API error",
                    extra={
                        "extra_fields": {
                            "task": task_name,
                            "status_code": getattr(exc, "status_code", None),
                            "error_type": type(exc).__name__,
                        }
                    },
                )
                raise LLMProviderError(
                    "AI provider encountered an error processing this request. Your saved data is intact."
                ) from exc

            if attempt < max_attempts:
                time.sleep(min(4.0, 0.75 * (2 ** (attempt - 1))))

        if isinstance(last_error, groq.APITimeoutError):
            raise LLMTimeoutError(
                "AI provider request timed out. Your progress is saved—please try again."
            ) from last_error
        raise LLMProviderError(
            "AI provider is temporarily unreachable. Your progress is saved—please try again."
        ) from last_error

    def _invoke_structured(
        self,
        *,
        task_name: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[TModel],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> TModel:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        schema_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_cls.__name__.lower(),
                "schema": _make_strict_json_schema(schema_cls),
            },
        }
        json_object_format = {"type": "json_object"}

        try:
            raw_content = self._request_completion(
                task_name=task_name,
                messages=messages,
                response_format=schema_format,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except groq.BadRequestError:
            # Fallback to json_object mode if the configured model does not support json_schema
            schema_hint = json.dumps(schema_cls.model_json_schema())
            fallback_messages = [
                {"role": "system", "content": f"{system_prompt}\nOutput JSON conforming to: {schema_hint}"},
                {"role": "user", "content": user_prompt},
            ]
            try:
                raw_content = self._request_completion(
                    task_name=task_name,
                    messages=fallback_messages,
                    response_format=json_object_format,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except groq.BadRequestError as exc:
                raise LLMProviderError("AI provider rejected the structured request format.") from exc

        cleaned = _strip_markdown_fences(raw_content)
        try:
            return schema_cls.model_validate_json(cleaned)
        except ValidationError as first_err:
            # Retry once with explicit repair instructions per PRD Section 12
            logger.warning(
                "Invalid LLM JSON output; attempting single repair retry",
                extra={"extra_fields": {"task": task_name}},
            )
            repair_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": cleaned},
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON failed schema validation with this error: "
                        f"{first_err.errors(include_url=False)}. "
                        "Return ONLY valid corrected JSON matching the schema."
                    ),
                },
            ]
            try:
                repaired_content = self._request_completion(
                    task_name=f"{task_name}_repair",
                    messages=repair_messages,
                    response_format=json_object_format,
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                return schema_cls.model_validate_json(_strip_markdown_fences(repaired_content))
            except (ValidationError, groq.BadRequestError) as repair_err:
                raise LLMProviderError(
                    "AI provider returned malformed structured data. Please retry the request."
                ) from repair_err

    def analyze_resume(
        self,
        *,
        candidate_name: str,
        target_role: str,
        resume_text: str,
    ) -> StructuredResumeProfile:
        return self._invoke_structured(
            task_name="analyze_resume",
            system_prompt=RESUME_ANALYSIS_SYSTEM_PROMPT,
            user_prompt=build_resume_analysis_user_prompt(candidate_name, target_role, resume_text),
            schema_cls=StructuredResumeProfile,
            temperature=0.1,
            max_tokens=900,
        )

    def generate_interview_plan(
        self,
        *,
        candidate_name: str,
        target_role: str,
        structured_profile: dict[str, Any],
        question_count: int,
        rag_context: str = "",
    ) -> InterviewPlanLLMOutput:
        return self._invoke_structured(
            task_name="generate_interview_plan",
            system_prompt=QUESTION_GENERATION_SYSTEM_PROMPT,
            user_prompt=build_interview_plan_user_prompt(
                candidate_name=candidate_name,
                target_role=target_role,
                structured_profile=structured_profile,
                question_count=question_count,
                rag_context=rag_context,
            ),
            schema_cls=InterviewPlanLLMOutput,
            temperature=0.3,
            max_tokens=1400,
        )

    def generate_interviewer_response(
        self,
        *,
        candidate_name: str,
        target_role: str,
        answered_question: str,
        candidate_answer: str,
        next_question: str | None,
    ) -> InterviewerTurnLLMOutput:
        return self._invoke_structured(
            task_name="generate_interviewer_response",
            system_prompt=INTERVIEWER_SYSTEM_PROMPT,
            user_prompt=build_interviewer_turn_user_prompt(
                candidate_name=candidate_name,
                target_role=target_role,
                answered_question=answered_question,
                candidate_answer=candidate_answer,
                next_question=next_question,
            ),
            schema_cls=InterviewerTurnLLMOutput,
            temperature=0.4,
            max_tokens=220,
        )

    def evaluate_answer(
        self,
        *,
        target_role: str,
        question_text: str,
        category: str,
        difficulty: str,
        competency: str,
        evaluation_criteria: list[str] | dict[str, Any] | None,
        answer_text: str,
        reference_context: str = "",
    ) -> AnswerEvaluationLLMOutput:
        return self._invoke_structured(
            task_name="evaluate_answer",
            system_prompt=EVALUATION_SYSTEM_PROMPT,
            user_prompt=build_answer_evaluation_user_prompt(
                target_role=target_role,
                question_text=question_text,
                category=category,
                difficulty=difficulty,
                competency=competency,
                evaluation_criteria=evaluation_criteria,
                answer_text=answer_text,
                reference_context=reference_context,
            ),
            schema_cls=AnswerEvaluationLLMOutput,
            temperature=0.1,
            max_tokens=600,
        )

    def generate_final_report(
        self,
        *,
        candidate_name: str,
        target_role: str,
        overall_score: float,
        category_scores: dict[str, float],
        answered_count: int,
        total_questions: int,
        question_evaluations: list[dict[str, Any]],
    ) -> FinalReportSynthesisLLMOutput:
        return self._invoke_structured(
            task_name="generate_final_report",
            system_prompt=REPORT_SYNTHESIS_SYSTEM_PROMPT,
            user_prompt=build_report_synthesis_user_prompt(
                candidate_name=candidate_name,
                target_role=target_role,
                overall_score=overall_score,
                category_scores=category_scores,
                answered_count=answered_count,
                total_questions=total_questions,
                question_evaluations=question_evaluations,
            ),
            schema_cls=FinalReportSynthesisLLMOutput,
            temperature=0.2,
            max_tokens=700,
        )
