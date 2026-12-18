from fastapi.testclient import TestClient

from app.core.config import Settings
from tests.conftest import make_sample_pdf_bytes


def test_neon_database_url_normalization():
    s1 = Settings(database_url="postgres://user:pass@ep-cool.neon.tech/neondb?sslmode=require")
    assert s1.database_url.startswith("postgresql+psycopg://")

    s2 = Settings(database_url="postgresql://user:pass@ep-cool.neon.tech/neondb?sslmode=require")
    assert s2.database_url.startswith("postgresql+psycopg://")

    s3 = Settings(database_url="sqlite+pysqlite:///./test.db")
    assert s3.database_url == "sqlite+pysqlite:///./test.db"


def test_signup_signin_signout_and_history_isolation(test_context):
    client: TestClient = test_context["client"]

    # Unauthenticated /auth/me -> 401
    assert client.get("/api/v1/auth/me").status_code == 401

    # Sign up user A
    signup_a = client.post(
        "/api/v1/auth/signup",
        json={"name": "Alice", "email": "alice@example.com", "password": "secret123"},
    )
    assert signup_a.status_code == 201
    assert signup_a.json()["user"]["email"] == "alice@example.com"

    # Duplicate email fails with 409
    dup = client.post(
        "/api/v1/auth/signup",
        json={"name": "Alice 2", "email": "ALICE@example.com", "password": "secret123"},
    )
    assert dup.status_code == 409

    # /auth/me succeeds with cookie set by signup
    me = client.get("/api/v1/auth/me")
    assert me.status_code == 200
    assert me.json()["name"] == "Alice"

    # Create candidate + resume + interview as Alice
    cand = client.post(
        "/api/v1/candidates",
        json={"name": "Alice", "target_role": "Backend Engineer"},
    ).json()
    pdf_bytes = make_sample_pdf_bytes(
        "Alice Johnson\nBackend Engineer\nExperience: 4 years building Python, FastAPI, PostgreSQL, and Docker microservices."
    )
    res = client.post(
        f"/api/v1/candidates/{cand['candidate_id']}/resume",
        files={"file": ("alice.pdf", pdf_bytes, "application/pdf")},
    ).json()
    iv = client.post(
        "/api/v1/interviews",
        json={
            "candidate_id": cand["candidate_id"],
            "resume_id": res["resume_id"],
            "mode": "text",
            "question_count": 3,
        },
    ).json()
    interview_id = iv["interview_id"]

    # Alice sees interview in history
    hist = client.get("/api/v1/interviews")
    assert hist.status_code == 200
    assert len(hist.json()) == 1
    assert hist.json()[0]["interview_id"] == interview_id

    # Sign out -> /auth/me is 401 and Alice's interview is protected
    assert client.post("/api/v1/auth/signout").status_code == 200
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.get(f"/api/v1/interviews/{interview_id}").status_code == 401

    # Invalid password rejected
    bad_signin = client.post(
        "/api/v1/auth/signin",
        json={"email": "alice@example.com", "password": "wrong"},
    )
    assert bad_signin.status_code == 401

    # Sign up user B -> cannot access Alice's interview -> 403
    signup_b = client.post(
        "/api/v1/auth/signup",
        json={"name": "Bob", "email": "bob@example.com", "password": "secret123"},
    )
    assert signup_b.status_code == 201
    assert client.get(f"/api/v1/interviews/{interview_id}").status_code == 403
    assert client.get("/api/v1/interviews").json() == []
