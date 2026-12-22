"""PDF -> clean text, page by page, in the order a person would read it."""

import re

import pymupdf

FOOTER = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|C\s?hapter)$")
QUESTION_BOX = re.compile(r"^(Q\s*)?uestions?(\s*Q)?$")
CAPTION = re.compile(r"^Fig\.? ?\d+\.\d+:")
SUMMARY = "What you have learnt"


def _clean_lines(block_text: str) -> list[str]:
    """Drop blank lines, running headers and text that is printed twice to look bold."""
    lines = []
    for line in block_text.splitlines():
        line = " ".join(line.split())
        if line and not FOOTER.match(line) and (not lines or line != lines[-1]):
            lines.append(line)
    return lines


def _reading_order(blocks: list, middle: float) -> list:
    """Left column, then right column. A block across both columns starts a new band."""
    bands, band = [], []
    for block in sorted(blocks, key=lambda b: b[1]):
        is_wide = block[0] < middle - 60 and block[2] > middle + 60
        if is_wide or " ".join(block[4].split()) == SUMMARY:
            bands += [band, [block]]
            band = []
        else:
            band.append(block)
    bands.append(band)

    ordered = []
    for band in bands:
        ordered += sorted(band, key=lambda b: (b[0] >= middle - 20, b[1], b[0]))
    return ordered


def extract_pages(pdf_path: str) -> list[dict]:
    """Return [{"page", "lines", "captions"}]. Raise ValueError if the PDF is unusable."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception:
        raise ValueError("This PDF is damaged and cannot be opened.")
    if doc.needs_pass:
        raise ValueError("This PDF is password protected.")

    pages, seen_pages = [], set()
    for number, page in enumerate(doc, start=1):
        height = page.rect.height
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # 0 = text, 1 = image

        lines, captions = [], []
        after_question_box, caption_bottom = False, None
        for block in _reading_order(blocks, page.rect.width / 2):
            block_lines = _clean_lines(block[4])
            text = " ".join(block_lines)
            in_margin = block[1] > height * 0.88 or block[1] < height * 0.1
            if not text or text == "Q" or (in_margin and text.isdigit()):
                continue
            if QUESTION_BOX.match(text):
                after_question_box = True
                continue
            # Practice questions look like the student's question but hold no answer.
            if after_question_box and re.match(r"^\d\. ", text):
                continue
            after_question_box = False

            if caption_bottom and 0 <= block[1] - caption_bottom < 5:
                captions[-1] += " " + text  # second line of the same caption
                caption_bottom = block[3]
                continue
            caption_bottom = None

            if CAPTION.match(text):
                captions.append(re.sub(r"^(Fig\.? ?[\d.]+: )\1+", r"\1", text))
                caption_bottom = block[3]
            elif text == SUMMARY:
                lines.append(text)
            else:
                lines += block_lines

        if "Exercises" in lines and number > doc.page_count / 2:
            lines = lines[: lines.index("Exercises")]
            pages.append({"page": number, "lines": lines, "captions": captions})
            break  # everything after this heading is practice questions

        fingerprint = " ".join(lines)
        if fingerprint and fingerprint not in seen_pages:  # Sound.pdf repeats page 10
            seen_pages.add(fingerprint)
            pages.append({"page": number, "lines": lines, "captions": captions})

    if sum(len(line) for p in pages for line in p["lines"]) < 200:
        raise ValueError("No readable text found. Scanned PDFs are not supported.")
    return pages
