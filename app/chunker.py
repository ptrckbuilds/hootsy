"""Clean pages -> chunks: small passages that each cover about one idea."""

import re

from . import config

HEADING = re.compile(r"^(\d{1,2}\.\d{1,2}(\.\d{1,2})?\s+[A-Z][A-Za-z ,'-]{3,80}|What you have learnt)$")
LIST_MARK = re.compile(r"^(•|\d{1,2}\.)$")
SENTENCE_END = re.compile(r"(?<=[.!?])(?<!Fig\.)\s+(?=[A-Z0-9(•])")


def _split_sections(pages: list[dict]) -> list[dict]:
    """Group the lines under their heading, remembering which page each line came from."""
    section = {"title": "Introduction", "lines": []}
    sections = [section]
    for page in pages:
        for line in page["lines"]:
            previous_is_title = not section["lines"] and section["title"].isupper()
            if HEADING.match(line):
                section = {"title": line, "lines": []}
                sections.append(section)
            elif previous_is_title and line.isupper():
                section["title"] += " " + line  # a heading that runs over two lines
            else:
                section["lines"].append((line, page["page"]))
    return sections


def _split_sentences(lines: list[tuple], max_words: int) -> list[dict]:
    """Join the short PDF lines and cut again at sentence ends or list items."""
    # 1. join lines into paragraphs; a bullet or list number starts a new one
    paragraphs = [[]]
    for line, page in lines:
        if LIST_MARK.match(line):
            paragraphs.append([])
        paragraphs[-1] += [(word, page) for word in line.split()]

    # 2. cut each paragraph into sentences
    sentences = []
    for words in paragraphs:
        position = 0
        for text in SENTENCE_END.split(" ".join(word for word, _ in words)):
            count = len(text.split())
            piece = words[position : position + count]
            position += count
            # a "sentence" longer than a whole chunk (such as a table) is cut by words
            for i in range(0, len(piece), max_words):
                part = piece[i : i + max_words]
                sentences.append(
                    {"text": " ".join(w for w, _ in part), "pages": {p for _, p in part}}
                )
    return sentences


def _size(sentences: list[dict]) -> int:
    return sum(len(s["text"].split()) for s in sentences)


def _overlap(sentences: list[dict], overlap_words: int) -> list[dict]:
    """The last whole sentences of a chunk, up to overlap_words."""
    tail = []
    for sentence in reversed(sentences):
        if _size(tail + [sentence]) > overlap_words:
            break
        tail.insert(0, sentence)
    return tail


def chunk_pages(pages, max_words=None, overlap_words=None) -> list[dict]:
    max_words = max_words or config.CHUNK_WORDS
    overlap_words = config.OVERLAP_WORDS if overlap_words is None else overlap_words
    chunks = []

    for section in _split_sections(pages):
        groups, current, new = [], [], 0  # new = sentences that are not overlap
        for sentence in _split_sentences(section["lines"], max_words):
            if new and _size(current + [sentence]) > max_words:
                groups.append(current)
                current, new = _overlap(current, overlap_words), 0
                if _size(current + [sentence]) > max_words:
                    current = []
            current.append(sentence)
            new += 1
        if new:
            # a tiny leftover joins the chunk before it instead of standing alone
            if groups and _size(current[-new:]) < 25:
                groups[-1] += current[-new:]
            else:
                groups.append(current)

        for group in groups:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "section": section["title"],
                    "pages": sorted(set().union(*(s["pages"] for s in group))),
                    "text": " ".join(s["text"] for s in group),
                }
            )

    # A figure's caption is added to the first chunk that mentions that figure.
    for caption in (c for page in pages for c in page["captions"]):
        number = re.search(r"\d+\.\d+", caption).group()
        mention = re.compile(rf"Fig\.? ?{re.escape(number)}(?!\d)")
        for chunk in chunks:
            if mention.search(chunk["text"]):
                chunk["text"] += f" [{caption}]"
                break
    return chunks


def text_to_embed(chunk: dict) -> str:
    """The heading gives a short passage its topic, so it is embedded with the text."""
    return f"{chunk['section']}. {chunk['text']}"
