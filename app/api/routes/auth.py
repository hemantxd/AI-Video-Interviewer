from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import (
    AUTH_COOKIE_NAME,
    enforce_standard_rate_limit,
    get_current_user,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.exceptions import ConflictAppError, UnauthorizedError
from app.core.security import create_access_token, hash_password, verify_password
from app.models.user import User
from app.schemas.auth import AuthResponse, SignInRequest, SignUpRequest, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


def _set_auth_cookie(response: Response, token: str, settings: Settings) -> None:
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=settings.app_env == "production",
        max_age=settings.auth_token_ttl_hours * 3600,
        path="/",
    )


def _to_user_out(user: User) -> UserOut:
    return UserOut(
        user_id=user.id,
        name=user.name,
        email=user.email,
        created_at=user.created_at,
    )


@router.post(
    "/signup",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_standard_rate_limit)],
)
def sign_up(
    payload: SignUpRequest,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthResponse:
    existing = db.execute(select(User).where(User.email == payload.email)).scalar_one_or_none()
    if existing is not None:
        raise ConflictAppError(
            "An account with this email already exists. Please sign in instead.",
            error_code="email_already_exists",
        )

    user = User(
        name=payload.name,
        email=payload.email,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(
        str(user.id),
        settings.auth_secret_key,
        ttl_hours=settings.auth_token_ttl_hours,
    )
    _set_auth_cookie(response, token, settings)
    return AuthResponse(user=_to_user_out(user), access_token=token)


@router.post(
    "/signin",
    response_model=AuthResponse,
    dependencies=[Depends(enforce_standard_rate_limit)],
)
def sign_in(
    payload: SignInRequest,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthResponse:
    user = db.execute(select(User).where(User.email == payload.email)).scalar_one_or_none()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise UnauthorizedError("Invalid email or password.", error_code="invalid_credentials")

    token = create_access_token(
        str(user.id),
        settings.auth_secret_key,
        ttl_hours=settings.auth_token_ttl_hours,
    )
    _set_auth_cookie(response, token, settings)
    return AuthResponse(user=_to_user_out(user), access_token=token)


@router.post("/signout")
def sign_out(response: Response) -> dict[str, bool]:
    response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")
    return {"signed_out": True}


@router.get("/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)) -> UserOut:
    return _to_user_out(current_user)
