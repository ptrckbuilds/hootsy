"""Saves each uploaded chapter to disk, so it still works after a restart.

data/topics/<topicId>/chunks.json   the text, page numbers and headings
data/topics/<topicId>/vectors.npy   one row of numbers per chunk
"""

import hashlib
import json
import os
import re

import numpy as np

from . import config

_cache = {}


def topic_id_for(pdf_bytes: bytes) -> str:
    """The same PDF with the same settings always gets the same id, so it is stored once."""
    settings = f"{config.EMBED_MODEL}|{config.CHUNK_WORDS}|{config.OVERLAP_WORDS}"
    return hashlib.sha256(pdf_bytes + settings.encode()).hexdigest()[:12]


def _folder(topic_id: str) -> str:
    # Only ids we could have made ourselves. This blocks tricks like "../../secrets".
    if not re.fullmatch(r"[0-9a-f]{12}", topic_id):
        raise ValueError("Invalid topicId")
    return os.path.join(config.DATA_DIR, topic_id)


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    folder = _folder(topic_id)
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, "vectors.npy"), vectors)
    # chunks.json is written last: if it exists, the save was completed
    with open(os.path.join(folder, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)


def load(topic_id: str):
    """Return (chunks, vectors), or None if this topic was never uploaded."""
    folder = _folder(topic_id)
    if topic_id not in _cache:
        if not os.path.exists(os.path.join(folder, "chunks.json")):
            return None
        with open(os.path.join(folder, "chunks.json"), encoding="utf-8") as f:
            chunks = json.load(f)
        _cache[topic_id] = (chunks, np.load(os.path.join(folder, "vectors.npy")))
    return _cache[topic_id]
