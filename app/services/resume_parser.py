import re
import unicodedata

import fitz  # PyMuPDF

from app.core.exceptions import UnreadableResumeError


def normalize_extracted_text(raw_text: str, max_chars: int) -> str:
    """Clean control characters, normalize whitespace, and bound length."""
    # Remove non-printable control chars except newline/tab
    cleaned = "".join(
        ch if ch in ("\n", "\t") or not unicodedata.category(ch).startswith("C") else " "
        for ch in raw_text
    )
    # Normalize horizontal whitespace on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    # Collapse 3+ consecutive blank lines into at most 2 newlines
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if len(normalized) > max_chars:
        normalized = normalized[:max_chars].rstrip()
    return normalized


def extract_text_from_pdf(
    pdf_bytes: bytes,
    *,
    min_chars: int = 80,
    max_chars: int = 25000,
) -> str:
    """Extract and normalize text from PDF bytes using PyMuPDF."""
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise UnreadableResumeError(
            "Unable to open this PDF file. Please verify it is a valid, uncorrupted PDF."
        ) from exc

    try:
        if doc.needs_pass:
            raise UnreadableResumeError(
                "This PDF is password-protected. Please upload an unlocked PDF resume."
            )
        if doc.page_count == 0:
            raise UnreadableResumeError("This PDF contains no pages.")

        pages_text: list[str] = []
        for page in doc:
            pages_text.append(page.get_text("text"))

        raw_text = "\n\n".join(pages_text)
        normalized = normalize_extracted_text(raw_text, max_chars=max_chars)
        if len(normalized) < min_chars:
            raise UnreadableResumeError(
                "Not enough readable text could be extracted from this PDF. "
                "Scanned or image-only PDFs are not supported yet—please upload a text-based PDF resume."
            )
        return normalized
    finally:
        doc.close()
