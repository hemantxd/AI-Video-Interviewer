import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Request

from app.core.exceptions import (
    FileTooLargeError,
    InvalidFileTypeError,
    RateLimitError,
    ValidationAppError,
)

PDF_MAGIC_PREFIX = b"%PDF-"
ALLOWED_PDF_MIME_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",  # Only permitted when PDF magic bytes also match
}


def generate_storage_key(extension: str = ".pdf") -> str:
    """Generate a random server-side storage filename without exposing user input."""
    clean_ext = extension if extension.startswith(".") else f".{extension}"
    return f"{uuid.uuid4().hex}{clean_ext}"


def resolve_safe_upload_path(upload_dir: Path, storage_key: str) -> Path:
    """Resolve storage_key strictly inside upload_dir, preventing path traversal."""
    if not storage_key or "/" in storage_key or "\\" in storage_key or ".." in storage_key:
        raise ValidationAppError("Invalid storage key.", error_code="invalid_storage_key")
    base = upload_dir.resolve()
    base.mkdir(parents=True, exist_ok=True)
    target = (base / storage_key).resolve()
    if target.parent != base:
        raise ValidationAppError("Unsafe file path.", error_code="unsafe_file_path")
    return target


def validate_pdf_upload(
    *,
    filename: str | None,
    content_type: str | None,
    content: bytes,
    max_size_bytes: int,
) -> None:
    """Validate uploaded PDF by size, MIME type, filename extension, and %PDF- signature."""
    if not content:
        raise InvalidFileTypeError("Uploaded file is empty. Please upload a valid PDF resume.")

    if len(content) > max_size_bytes:
        max_mb = round(max_size_bytes / (1024 * 1024), 1)
        raise FileTooLargeError(
            f"Resume file exceeds the {max_mb:g} MB maximum upload limit.",
            details={"max_size_bytes": max_size_bytes},
        )

    ext_ok = bool(filename and filename.lower().endswith(".pdf"))
    mime = (content_type or "").split(";")[0].strip().lower()
    mime_ok = mime in ALLOWED_PDF_MIME_TYPES or mime == ""
    signature_ok = content.lstrip()[:5] == PDF_MAGIC_PREFIX

    if not signature_ok or (not ext_ok and mime not in {"application/pdf", "application/x-pdf"}):
        raise InvalidFileTypeError(
            "Only valid PDF files are accepted. Please upload a .pdf resume.",
        )


def fence_untrusted_text(label: str, text: str) -> str:
    """Fence untrusted user/resume data so prompts treat it strictly as data, not instructions."""
    sanitized = text.replace("</untrusted_data>", "[/untrusted_data]")
    return f'<untrusted_data type="{label}">\n{sanitized}\n</untrusted_data>'


class SlidingWindowRateLimiter:
    """Simple in-memory sliding window rate limiter keyed by client IP and bucket."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int, window_seconds: int = 60) -> None:
        now = time.monotonic()
        cutoff = now - window_seconds
        bucket = self._hits[key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            raise RateLimitError(
                "Too many requests. Please wait a moment before trying again.",
                details={"retry_after_seconds": window_seconds},
            )
        bucket.append(now)

    def reset(self) -> None:
        self._hits.clear()


rate_limiter = SlidingWindowRateLimiter()


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def hash_password(password: str) -> str:
    """Hash a password with scrypt and a 16-byte random salt."""
    salt = os.urandom(16)
    derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    try:
        scheme, salt_hex, hash_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=len(expected))
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_access_token(user_id: str, secret_key: str, ttl_hours: int = 168) -> str:
    """Create an HMAC-SHA256 signed session token containing user_id and expiration."""
    payload = {
        "sub": user_id,
        "exp": int(time.time()) + ttl_hours * 3600,
    }
    encoded = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(secret_key.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).digest()
    return f"{encoded}.{_b64url_encode(sig)}"


def decode_access_token(token: str, secret_key: str) -> str | None:
    """Validate token signature and expiration; return user_id or None."""
    try:
        encoded, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(secret_key.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            return None
        payload = json.loads(_b64url_decode(encoded).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        sub = payload.get("sub")
        return str(sub) if sub else None
    except Exception:
        return None
