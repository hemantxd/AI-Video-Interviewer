import fitz
import pytest

from app.core.exceptions import UnreadableResumeError
from app.services.resume_parser import extract_text_from_pdf, normalize_extracted_text
from tests.conftest import make_sample_pdf_bytes


def test_extract_text_from_valid_pdf():
    text = (
        "Alex Johnson\nPython Backend Developer\n\n"
        "Experience: Built FastAPI microservices, PostgreSQL schemas, and RAG pipelines with Groq."
    )
    pdf_bytes = make_sample_pdf_bytes(text)
    extracted = extract_text_from_pdf(pdf_bytes, min_chars=40)
    assert "Alex Johnson" in extracted
    assert "FastAPI" in extracted


def test_reject_empty_or_image_only_pdf():
    doc = fitz.open()
    doc.new_page()  # Blank page with zero extractable text
    blank_pdf = doc.tobytes()
    doc.close()

    with pytest.raises(UnreadableResumeError):
        extract_text_from_pdf(blank_pdf, min_chars=50)


def test_reject_corrupted_pdf():
    with pytest.raises(UnreadableResumeError):
        extract_text_from_pdf(b"%PDF-1.4 corrupted-garbage", min_chars=20)


def test_normalize_extracted_text_collapses_noise():
    raw = "Line   one\x00\x01\n\n\n\nLine\t\ttwo   "
    cleaned = normalize_extracted_text(raw, max_chars=500)
    assert cleaned == "Line one\n\nLine two"
