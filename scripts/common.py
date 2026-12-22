"""Helpers shared by the measuring scripts."""

import json

from app import chunker, extract, llm


def load_golden(path="tests/golden.json"):
    with open(path, encoding="utf-8") as f:
        golden = json.load(f)
    return [g for g in golden if not g.get("refuse")], [g for g in golden if g.get("refuse")]


def index(pages, **sizes):
    chunks = chunker.chunk_pages(pages, **sizes)
    return chunks, llm.embed_documents([chunker.text_to_embed(c) for c in chunks])


def pages_from_argv(argv):
    return extract.extract_pages(argv[1] if len(argv) > 1 else "Sound.pdf")
