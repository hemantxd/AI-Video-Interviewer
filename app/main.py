import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.api.routes import auth, candidates, health, interviews, knowledge, reports, resumes
from app.core.config import get_settings
from app.core.database import Base, get_engine
from app.core.exceptions import AppError
from app.core.logging import configure_logging, get_logger, interview_id_ctx, request_id_ctx
from app.models import Answer, Candidate, DocumentChunk, Interview, Question, Report, Resume, User  # noqa: F401
from app.schemas.common import ErrorResponse

configure_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    if settings.app_env in {"development", "test"} or settings.database_url.startswith("sqlite"):
        Base.metadata.create_all(bind=get_engine())
    logger.info("Application started", extra={"extra_fields": {"env": settings.app_env}})
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        token_req = request_id_ctx.set(req_id)
        token_int = interview_id_ctx.set(None)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            request_id_ctx.reset(token_req)
            interview_id_ctx.reset(token_int)

    @app.exception_handler(AppError)
    async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
        body = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
            request_id=request_id_ctx.get(),
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        body = ErrorResponse(
            error_code="validation_error",
            message="Request validation failed. Please verify the submitted fields.",
            details={"errors": exc.errors()},
            request_id=request_id_ctx.get(),
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error", exc_info=exc)
        body = ErrorResponse(
            error_code="internal_server_error",
            message="An unexpected error occurred. Please try again.",
            details={},
            request_id=request_id_ctx.get(),
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    prefix = settings.api_v1_prefix
    app.include_router(health.router, prefix=prefix)
    app.include_router(auth.router, prefix=prefix)
    app.include_router(candidates.router, prefix=prefix)
    app.include_router(resumes.router, prefix=prefix)
    app.include_router(interviews.router, prefix=prefix)
    app.include_router(reports.router, prefix=prefix)
    app.include_router(knowledge.router, prefix=prefix)

    static_index = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", include_in_schema=False)
    async def root_page() -> FileResponse:
        return FileResponse(static_index)

    return app


app = create_app()
