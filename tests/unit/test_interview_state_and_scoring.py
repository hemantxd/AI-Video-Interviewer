import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import LLMProviderError, LLMRateLimitError
from app.integrations.groq_client import GroqLLMClient
from app.prompts.question_generation import compute_category_distribution
from app.schemas.interview import InterviewerTurnLLMOutput
from app.services.evaluation_engine import compute_weighted_scores
from app.services.interview_planner import can_transition


def test_interview_state_machine_transitions():
    assert can_transition("draft", "processing")
    assert can_transition("processing", "ready")
    assert can_transition("ready", "in_progress")
    assert can_transition("in_progress", "evaluating")
    assert can_transition("evaluating", "completed")
    assert can_transition("failed", "evaluating")

    assert not can_transition("draft", "in_progress")
    assert not can_transition("completed", "in_progress")
    assert not can_transition("abandoned", "ready")


def test_question_distribution_default_and_custom():
    dist8 = compute_category_distribution(8)
    assert dist8 == {"warmup": 2, "technical": 3, "project_deep_dive": 2, "behavioral": 1}
    assert sum(compute_category_distribution(5).values()) == 5
    assert sum(compute_category_distribution(10).values()) == 10


def test_deterministic_weighted_score_calculation():
    eval_item = {
        "dimension_scores": {
            "technical_knowledge": 80.0,
            "problem_solving": 70.0,
            "communication": 90.0,
            "practical_experience": 80.0,
            "role_alignment": 80.0,
        }
    }
    # Full interview (2 of 2 answered identically)
    overall_full, cats_full = compute_weighted_scores(
        answered_evaluations=[eval_item, eval_item],
        total_questions=2,
    )
    # 80*0.30 + 70*0.20 + 90*0.15 + 80*0.20 + 80*0.15 = 24 + 14 + 13.5 + 16 + 12 = 79.5
    assert overall_full == 79.5
    assert cats_full["technical_knowledge"] == 80.0

    # Partial interview (1 of 2 answered -> missing answer treated as 0, not 100)
    overall_partial, cats_partial = compute_weighted_scores(
        answered_evaluations=[eval_item],
        total_questions=2,
    )
    assert overall_partial == 39.75
    assert cats_partial["technical_knowledge"] == 40.0

    # Zero answered questions
    overall_zero, _ = compute_weighted_scores(answered_evaluations=[], total_questions=4)
    assert overall_zero == 0.0


def test_groq_client_invalid_json_repair_retry():
    mock_sdk = MagicMock()
    bad_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"bad": "schema"}'))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    good_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps({"acknowledgement": "Thanks for sharing.", "transition": "Next question."})
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30),
    )
    mock_sdk.chat.completions.create.side_effect = [bad_resp, good_resp]

    client = GroqLLMClient(Settings(groq_api_key="test"), client=mock_sdk)
    result = client.generate_interviewer_response(
        candidate_name="Alex",
        target_role="Backend Dev",
        answered_question="Tell me about yourself",
        candidate_answer="I build APIs",
        next_question="Explain indexing",
    )
    assert isinstance(result, InterviewerTurnLLMOutput)
    assert result.acknowledgement == "Thanks for sharing."
    assert mock_sdk.chat.completions.create.call_count == 2


def test_groq_client_rate_limit_maps_cleanly():
    mock_sdk = MagicMock()
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    mock_sdk.chat.completions.create.side_effect = groq.RateLimitError("Rate limited", response=resp, body=None)

    client = GroqLLMClient(Settings(groq_api_key="test"), client=mock_sdk)
    with pytest.raises(LLMRateLimitError):
        client.generate_interviewer_response(
            candidate_name="Alex",
            target_role="Backend Dev",
            answered_question="Q1",
            candidate_answer="A1",
            next_question=None,
        )


def test_groq_client_fails_gracefully_after_repair_failure():
    mock_sdk = MagicMock()
    bad_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="not json"))],
        usage=None,
    )
    mock_sdk.chat.completions.create.side_effect = [bad_resp, bad_resp]

    client = GroqLLMClient(Settings(groq_api_key="test"), client=mock_sdk)
    with pytest.raises(LLMProviderError):
        client.generate_interviewer_response(
            candidate_name="Alex",
            target_role="Backend Dev",
            answered_question="Q1",
            candidate_answer="A1",
            next_question=None,
        )
