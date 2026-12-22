"""The only file that talks to the AI models. Everything else calls embed() or chat()."""

import httpx
import numpy as np

from . import config


class ModelUnavailable(Exception):
    """Ollama is not running, is too slow, or does not have the model."""


def _post(path: str, body: dict, timeout: float) -> dict:
    try:
        response = httpx.post(config.OLLAMA_URL + path, json=body, timeout=timeout)
    except httpx.TimeoutException:
        raise ModelUnavailable("The AI model took too long to reply. Please try again.")
    except httpx.HTTPError:
        raise ModelUnavailable("Cannot reach Ollama. Start the Ollama app and try again.")
    if response.status_code == 404:
        raise ModelUnavailable(f"Model missing. Run: ollama pull {body['model']}")
    if response.is_error:
        raise ModelUnavailable(f"Ollama returned an error ({response.status_code}).")
    return response.json()


def _embed(texts: list[str]) -> np.ndarray:
    """Turn texts into vectors of length 1, so that a dot product equals cosine similarity."""
    rows = []
    for i in range(0, len(texts), 16):  # small batches keep memory use low
        body = {"model": config.EMBED_MODEL, "input": texts[i : i + 16]}
        rows += _post("/api/embed", body, timeout=120)["embeddings"]
    matrix = np.array(rows, dtype="float32")
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    lengths[lengths == 0] = 1
    return matrix / lengths


# nomic-embed-text was trained with these prefixes. Without them, search quality drops.
def embed_documents(texts: list[str]) -> np.ndarray:
    return _embed(["search_document: " + t for t in texts])


def embed_queries(texts: list[str]) -> np.ndarray:
    return _embed(["search_query: " + t for t in texts])


def chat(system: str, user: str) -> str:
    body = {
        "model": config.CHAT_MODEL,
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    return _post("/api/chat", body, timeout=180)["message"]["content"].strip()
