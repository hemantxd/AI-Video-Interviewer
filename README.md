# AI Interviewer — FastAPI Backend

Simple, self-contained **FastAPI** application for resume-aware mock interviews using **PyMuPDF**, **Groq**, **SQLite** (zero setup, no Docker required), and optional **Beyond Presence** video sessions.

---

## Prerequisites

- **Python 3.12+** installed and available on your PATH (`python --version`)
- **Git Bash** (or Bash on Windows)
- A **Groq API key** (`gsk_...`) from https://console.groq.com/keys

---

## Setup From Scratch (Bash on Windows)

### 1. Open the project directory

```bash
cd "/c/study/AI stuff/antigravity-ai-interviewer"
```

### 2. Create and activate a Python virtual environment

```bash
python -m venv .venv
source .venv/Scripts/activate
```

*(You should see `(.venv)` in your terminal prompt. Every time you open a new Bash window, run `source .venv/Scripts/activate` again.)*

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables (`.env`)

Copy `.env.example` to `.env` if `.env` does not already exist:

```bash
cp .env.example .env
```

Open `.env` and set your **Groq API key** (must start with `gsk_`):

```env
APP_ENV=development
APP_NAME=AI Interviewer
API_V1_PREFIX=/api/v1

# Local SQLite database (auto-created on startup, no Docker needed)
DATABASE_URL=sqlite+pysqlite:///./ai_interviewer.db

GROQ_API_KEY=gsk_your_actual_groq_key_here
GROQ_MODEL=openai/gpt-oss-120b

# Optional free RAG embeddings via Google AI Studio (gemini-embedding-001)
GEMINI_API_KEY=
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
RAG_EMBEDDING_DIM=768

# Optional Beyond Presence video avatar credentials
BEYOND_PRESENCE_API_KEY=
BEYOND_PRESENCE_AGENT_ID=
BEYOND_PRESENCE_AVATAR_ID=
BEYOND_PRESENCE_API_URL=https://api.bey.dev/v1

UPLOAD_DIR=./uploads
MAX_UPLOAD_SIZE_MB=5
FRONTEND_ORIGIN=http://127.0.0.1:8000
AUTH_SECRET_KEY=change-me-in-production
```

*(Note: `postgres://` and `postgresql://` URLs from Neon are automatically normalized to `postgresql+psycopg://`.)*

---

## Deploy for Free (Render + Neon PostgreSQL)

1. Create a free PostgreSQL database on **Neon** (`https://neon.tech`) and copy its connection string.
2. Push this repo to GitHub (never commit `.env` or `*.db`).
3. Create a free **Web Service** on **Render** (`https://render.com`) or use the included `render.yaml`:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Env Vars:** `APP_ENV=production`, `DATABASE_URL=<neon-url>`, `GROQ_API_KEY=<gsk_...>`, `GROQ_MODEL=openai/gpt-oss-120b`, `AUTH_SECRET_KEY=<random-secret>`, `FRONTEND_ORIGIN=https://<your-app>.onrender.com`, and optional `GEMINI_API_KEY=<google-ai-studio-key>` (for free RAG embeddings).

---

## Run the Application

With `(.venv)` activated:

```bash
uvicorn app.main:app --reload --port 8000
```

Once running, open in your browser:

- **Built-in Web UI:** http://127.0.0.1:8000/
- **Interactive Swagger API Docs:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/api/v1/health

### Optional RAG Endpoints (Requires `GEMINI_API_KEY`)

When `GEMINI_API_KEY` is set (free key from Google AI Studio), resumes and optional job descriptions on `POST /api/v1/interviews` are indexed automatically into `document_chunks` using `gemini-embedding-001` (exact cosine similarity in Python — no `pgvector` or extra ML libraries needed). You can also manage personal study/prep documents via:

- `POST /api/v1/knowledge` — index a prep document
- `GET /api/v1/knowledge` — list indexed knowledge documents
- `DELETE /api/v1/knowledge/{doc_group_id}` — remove a document and its chunks

*(If you edit `.env`, stop the server with `Ctrl+C` and start `uvicorn` again so the updated environment variables load.)*

---

## Run Automated Tests

```bash
pytest -v
```

## Optional: Run Alembic Database Migrations Manually

Tables are created automatically in development mode on startup, or you can apply migrations explicitly with:

```bash
alembic upgrade head
```
