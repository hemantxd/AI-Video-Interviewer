from pathlib import Path

from tests.conftest import make_sample_pdf_bytes


def _create_ready_interview(client, mode: str = "text", question_count: int = 4) -> tuple[str, str, str]:
    c_resp = client.post(
        "/api/v1/candidates",
        json={"name": "Alex Johnson", "target_role": "Python Backend Developer"},
    )
    assert c_resp.status_code == 201
    candidate_id = c_resp.json()["candidate_id"]

    pdf_bytes = make_sample_pdf_bytes(
        "Alex Johnson\nPython Backend Developer\nSkills: Python, FastAPI, PostgreSQL, Docker.\n"
        "Built RAG Assistant and REST microservices."
    )
    r_resp = client.post(
        f"/api/v1/candidates/{candidate_id}/resume",
        files={"file": ("alex_resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_resp.status_code == 201
    resume_id = r_resp.json()["resume_id"]
    assert r_resp.json()["processing_status"] == "analyzed"

    status_resp = client.get(f"/api/v1/resumes/{resume_id}/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["processing_status"] == "analyzed"

    profile_resp = client.get(f"/api/v1/resumes/{resume_id}")
    assert profile_resp.status_code == 200
    assert profile_resp.json()["structured_profile"]["seniority_estimate"] == "mid"

    iv_resp = client.post(
        "/api/v1/interviews",
        json={
            "candidate_id": candidate_id,
            "resume_id": resume_id,
            "mode": mode,
            "question_count": question_count,
        },
    )
    assert iv_resp.status_code == 201
    interview_id = iv_resp.json()["interview_id"]
    assert iv_resp.json()["status"] == "ready"
    assert iv_resp.json()["total_questions"] == question_count
    return candidate_id, resume_id, interview_id


def test_end_to_end_text_interview_idempotency_and_report(test_context):
    client = test_context["client"]
    _, _, interview_id = _create_ready_interview(client, mode="text", question_count=4)

    # Cannot submit answer before starting interview
    pre_q = client.get(f"/api/v1/interviews/{interview_id}/current-question").json()["question"]
    early_submit = client.post(
        f"/api/v1/interviews/{interview_id}/answers",
        json={"question_id": pre_q["question_id"], "answer_text": "Too early"},
    )
    assert early_submit.status_code == 409

    # Start interview
    start_resp = client.post(f"/api/v1/interviews/{interview_id}/start")
    assert start_resp.status_code == 200
    assert start_resp.json()["status"] == "in_progress"

    # Answer all 4 questions; test idempotency on Q1 and out-of-order rejection
    for idx in range(4):
        curr = client.get(f"/api/v1/interviews/{interview_id}/current-question").json()
        q = curr["question"]
        assert q["sequence_number"] == idx + 1

        if idx == 0:
            # Submitting wrong question_id is rejected
            questions = client.get(f"/api/v1/interviews/{interview_id}").json()["questions"]
            wrong_resp = client.post(
                f"/api/v1/interviews/{interview_id}/answers",
                json={"question_id": questions[2]["question_id"], "answer_text": "Wrong order"},
            )
            assert wrong_resp.status_code == 422

        ans_resp = client.post(
            f"/api/v1/interviews/{interview_id}/answers",
            json={
                "question_id": q["question_id"],
                "answer_text": f"Detailed answer for question {idx + 1} using FastAPI and PostgreSQL.",
            },
        )
        assert ans_resp.status_code == 200
        body = ans_resp.json()
        assert body["saved"] is True
        assert body["idempotent_replay"] is False

        if idx == 0:
            # Duplicate submission is idempotent and does not advance twice
            replay = client.post(
                f"/api/v1/interviews/{interview_id}/answers",
                json={
                    "question_id": q["question_id"],
                    "answer_text": "Detailed answer for question 1 using FastAPI and PostgreSQL.",
                },
            )
            assert replay.status_code == 200
            assert replay.json()["idempotent_replay"] is True
            assert replay.json()["answer_id"] == body["answer_id"]

    # After 4th answer, status transitions to evaluating -> generate report
    report_resp = client.get(f"/api/v1/interviews/{interview_id}/report")
    assert report_resp.status_code == 200
    report = report_resp.json()
    assert report["completion_status"] == "complete"
    assert report["is_partial"] is False
    assert report["answered_count"] == 4
    assert report["total_questions"] == 4
    assert report["overall_score"] == 79.75
    assert len(report["question_feedback"]) == 4

    # Subsequent report fetch uses cached immutable report without re-evaluating
    prev_eval_calls = test_context["llm"].eval_calls
    cached_resp = client.get(f"/api/v1/interviews/{interview_id}/report")
    assert cached_resp.status_code == 200
    assert test_context["llm"].eval_calls == prev_eval_calls


def test_early_exit_produces_partial_report(test_context):
    client = test_context["client"]
    _, _, interview_id = _create_ready_interview(client, mode="text", question_count=4)
    client.post(f"/api/v1/interviews/{interview_id}/start")

    # Answer only 1 question out of 4
    q1 = client.get(f"/api/v1/interviews/{interview_id}/current-question").json()["question"]
    client.post(
        f"/api/v1/interviews/{interview_id}/answers",
        json={"question_id": q1["question_id"], "answer_text": "My first answer."},
    )

    end_resp = client.post(f"/api/v1/interviews/{interview_id}/end", json={"reason": "early_exit"})
    assert end_resp.status_code == 200
    assert end_resp.json()["status"] == "evaluating"

    report = client.get(f"/api/v1/interviews/{interview_id}/report").json()
    assert report["completion_status"] == "partial"
    assert report["is_partial"] is True
    assert report["answered_count"] == 1
    assert report["total_questions"] == 4
    assert "Partial Interview" in report["disclaimer"]
    # Unanswered questions are explicitly marked
    unanswered = [item for item in report["question_feedback"] if not item["answered"]]
    assert len(unanswered) == 3
    assert unanswered[0]["score_out_of_10"] is None


def test_groq_failure_preserves_saved_answers_and_supports_retry(test_context):
    client = test_context["client"]
    llm = test_context["llm"]
    _, _, interview_id = _create_ready_interview(client, mode="text", question_count=3)
    client.post(f"/api/v1/interviews/{interview_id}/start")

    # Simulate Groq turn failure on Q1: answer must still be saved and interview continues!
    llm.fail_on_turn = True
    q1 = client.get(f"/api/v1/interviews/{interview_id}/current-question").json()["question"]
    resp = client.post(
        f"/api/v1/interviews/{interview_id}/answers",
        json={"question_id": q1["question_id"], "answer_text": "Preserved answer despite Groq error"},
    )
    assert resp.status_code == 200
    assert resp.json()["saved"] is True
    llm.fail_on_turn = False

    client.post(f"/api/v1/interviews/{interview_id}/end", json={"reason": "early_exit"})

    # Simulate Groq rate limit during report evaluation
    llm.fail_on_eval = True
    failed_report = client.get(f"/api/v1/interviews/{interview_id}/report")
    assert failed_report.status_code == 429
    assert failed_report.json()["error_code"] == "llm_rate_limit"

    # Saved answer is still intact and interview is in 'failed' state ready for retry
    iv_after_fail = client.get(f"/api/v1/interviews/{interview_id}").json()
    assert iv_after_fail["status"] == "failed"
    assert iv_after_fail["answered_count"] == 1

    # Retry succeeds without losing saved answer
    llm.fail_on_eval = False
    retry_report = client.get(f"/api/v1/interviews/{interview_id}/report")
    assert retry_report.status_code == 200
    assert retry_report.json()["answered_count"] == 1


def test_video_session_consent_and_beyond_presence_fallback(test_context):
    client = test_context["client"]
    _, _, interview_id = _create_ready_interview(client, mode="video", question_count=3)

    # Missing consent is rejected
    no_consent = client.post(
        f"/api/v1/interviews/{interview_id}/video-session",
        json={"consent_granted": False},
    )
    assert no_consent.status_code == 422
    assert no_consent.json()["error_code"] == "video_consent_required"

    # When Beyond Presence is unavailable, returns graceful text fallback
    vs_resp = client.post(
        f"/api/v1/interviews/{interview_id}/video-session",
        json={"consent_granted": True},
    )
    assert vs_resp.status_code == 200
    body = vs_resp.json()
    assert body["available"] is False
    assert body["fallback_to_text"] is True

    # Candidate can still start and complete the interview in text mode
    start_resp = client.post(f"/api/v1/interviews/{interview_id}/start")
    assert start_resp.status_code == 200


def test_video_session_transcript_sync_and_report(test_context):
    client = test_context["client"]
    video = test_context["video"]
    video._available = True
    video.transcript_messages = [
        {"sender": "ai", "message": "Tell me about your Python experience."},
        {"sender": "user", "message": "I built FastAPI microservices and SQLAlchemy models."},
        {"sender": "ai", "message": "How did you handle database reliability?"},
        {"sender": "user", "message": "I used database transactions and connection pooling."},
    ]

    _, _, interview_id = _create_ready_interview(client, mode="video", question_count=3)
    vs = client.post(
        f"/api/v1/interviews/{interview_id}/video-session",
        json={"consent_granted": True},
    )
    assert vs.status_code == 200
    assert vs.json()["available"] is True
    assert vs.json()["embed_url"] == "https://bey.chat/bp_agent_123"

    client.post(f"/api/v1/interviews/{interview_id}/start")
    end_resp = client.post(f"/api/v1/interviews/{interview_id}/end", json={"reason": "early_exit"})
    assert end_resp.status_code == 200
    assert end_resp.json()["answered_count"] == 2

    rep = client.get(f"/api/v1/interviews/{interview_id}/report")
    assert rep.status_code == 200
    assert rep.json()["answered_count"] == 2
    assert rep.json()["overall_score"] > 0


def test_delete_interview_removes_records_and_resume_file(test_context):
    client = test_context["client"]
    upload_dir: Path = test_context["upload_dir"]
    _, resume_id, interview_id = _create_ready_interview(client, mode="text", question_count=3)

    uploaded_files = list(upload_dir.glob("*.pdf"))
    assert len(uploaded_files) == 1

    del_resp = client.delete(f"/api/v1/interviews/{interview_id}?delete_resume=true")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert del_resp.json()["resume_deleted"] is True

    # Uploaded PDF file is deleted from disk
    assert list(upload_dir.glob("*.pdf")) == []

    # Interview and resume are no longer retrievable
    assert client.get(f"/api/v1/interviews/{interview_id}").status_code == 404
    assert client.get(f"/api/v1/resumes/{resume_id}").status_code == 404


def test_health_endpoint(test_context):
    client = test_context["client"]
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "AI Interviewer" in root_resp.text

    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["database"] == "ok"
    assert data["groq_configured"] is True
