"""Pick the one diagram that fits a question and its answer, or none."""

import json
import os

import numpy as np

from . import config, llm

QUESTION_WEIGHT, ANSWER_WEIGHT = 0.6, 0.4

_vectors = None


def load_images(path: str = "data/images.json") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    for item in items:
        if not os.path.exists(os.path.join("static/images", item["filename"])):
            raise FileNotFoundError(f"static/images/{item['filename']} is missing")
        item["url"] = f"/static/images/{item['filename']}"
    return items


def image_vectors(items: list[dict]) -> np.ndarray:
    """Embed each image's written description. The picture itself is never analysed."""
    global _vectors
    if _vectors is None:
        texts = [f"{i['title']}. {', '.join(i['keywords'])}. {i['description']}" for i in items]
        _vectors = llm.embed_documents(texts)
    return _vectors


def score_images(question: str, answer: str, items: list[dict]) -> np.ndarray:
    by_question, by_answer = llm.embed_queries([question, answer[:500]])
    vectors = image_vectors(items)
    return QUESTION_WEIGHT * (vectors @ by_question) + ANSWER_WEIGHT * (vectors @ by_answer)


def pick_image(question: str, answer: str, items: list[dict]) -> dict | None:
    scores = score_images(question, answer, items)
    best = int(np.argmax(scores))
    if scores[best] < config.IMG_MIN_SIM:
        return None  # a wrong picture is worse than no picture
    return {**items[best], "score": round(float(scores[best]), 3)}
