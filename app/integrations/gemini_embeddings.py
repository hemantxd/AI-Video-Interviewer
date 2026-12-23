from typing import Protocol

import httpx

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class EmbeddingClientProtocol(Protocol):
    @property
    def is_configured(self) -> bool: ...

    def embed_texts(self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbeddingClient:
    """
    Lightweight Google AI Studio REST client for `gemini-embedding-001`.
    Uses batchEmbedContents so an entire resume or JD uses only 1 HTTP call.
    """

    def __init__(self, settings: Settings, http_client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._http_client = http_client

    @property
    def is_configured(self) -> bool:
        return bool(self.settings.gemini_api_key.strip())

    def _post(self, url: str, payload: dict) -> httpx.Response:
        if self._http_client is not None:
            return self._http_client.post(url, json=payload)
        with httpx.Client(timeout=self.settings.rag_timeout_seconds) as client:
            return client.post(url, json=payload)

    def embed_query(self, text: str) -> list[float]:
        results = self.embed_texts([text], task_type="RETRIEVAL_QUERY")
        return results[0] if results else []

    def embed_texts(self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        clean_texts = [t.strip() for t in texts if t and t.strip()]
        if not clean_texts or not self.is_configured:
            return []

        model = self.settings.gemini_embedding_model.strip() or "gemini-embedding-001"
        model_path = model if model.startswith("models/") else f"models/{model}"
        key = self.settings.gemini_api_key.strip()
        dim = self.settings.rag_embedding_dim

        try:
            if len(clean_texts) == 1:
                url = f"{GEMINI_API_BASE}/{model}:embedContent?key={key}"
                payload = {
                    "model": model_path,
                    "taskType": task_type,
                    "outputDimensionality": dim,
                    "content": {"parts": [{"text": clean_texts[0]}]},
                }
                resp = self._post(url, payload)
                if resp.status_code >= 400:
                    logger.warning(
                        "Gemini embedContent failed",
                        extra={"extra_fields": {"status_code": resp.status_code}},
                    )
                    return []
                values = resp.json().get("embedding", {}).get("values", [])
                return [values] if values else []

            # Batch multiple chunks in one free-tier request (max 100 per Google API call)
            vectors: list[list[float]] = []
            for start in range(0, len(clean_texts), 50):
                batch = clean_texts[start : start + 50]
                url = f"{GEMINI_API_BASE}/{model}:batchEmbedContents?key={key}"
                payload = {
                    "model": model_path,
                    "requests": [
                        {
                            "model": model_path,
                            "taskType": task_type,
                            "outputDimensionality": dim,
                            "content": {"parts": [{"text": txt}]},
                        }
                        for txt in batch
                    ],
                }
                resp = self._post(url, payload)
                if resp.status_code >= 400:
                    logger.warning(
                        "Gemini batchEmbedContents failed",
                        extra={"extra_fields": {"status_code": resp.status_code}},
                    )
                    return []
                embeddings = resp.json().get("embeddings", [])
                for item in embeddings:
                    vals = item.get("values", [])
                    if not vals:
                        return []
                    vectors.append(vals)
            return vectors
        except httpx.HTTPError:
            logger.warning("Gemini embedding service unreachable")
            return []
