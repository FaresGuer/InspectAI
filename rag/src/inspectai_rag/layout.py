"""Recognize contents rows using the layout of the stored PDF."""

import re
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import pymupdf

from inspectai_rag.documents import MAX_PAGE_CHARS, normalize
from inspectai_rag.index import Evidence

CONTENTS_HEADING = re.compile(
    r"(?:table of contents|contents|sommaire|table des mati[eè]res)\s*[:.]?",
    re.IGNORECASE,
)
PAGE_NUMBER = re.compile(r"[1-9][0-9]{0,3}")
Word = tuple[float, float, float, float, str, int, int, int]


def _contents_rows(page: pymupdf.Page) -> list[str]:
    """Find a contents heading followed by titles with aligned page pointers."""
    rows: list[list[Word]] = []
    for word in sorted(page.get_text("words"), key=lambda item: (item[1], item[0])):
        if not rows or word[1] - rows[-1][0][1] > 3:
            rows.append([])
        rows[-1].append(word)
    heading = ""
    entries = []
    number_column = 0.0
    previous_page = 0
    for row in rows:
        row.sort(key=lambda item: item[0])
        text = normalize(" ".join(word[4] for word in row))
        if not heading:
            if CONTENTS_HEADING.fullmatch(text):
                heading = text
            continue

        pointer = row[-1]
        if (
            len(row) < 2
            or not PAGE_NUMBER.fullmatch(pointer[4])
            or pointer[0] - row[-2][2] < 12
            or (entries and abs(pointer[2] - number_column) > 5)
            or int(pointer[4]) < previous_page
        ):
            break
        if not entries:
            number_column = pointer[2]
        previous_page = int(pointer[4])
        entries.append(text)
    return [heading, *entries] if len(entries) >= 3 else []


def _contents_spans(page: pymupdf.Page) -> tuple[str, list[tuple[int, int]]]:
    """Locate contents rows in the same normalized text used for indexing."""
    raw = page.get_text(sort=True)
    if len(raw) > MAX_PAGE_CHARS or not any(
        CONTENTS_HEADING.fullmatch(normalize(line)) for line in raw.splitlines()
    ):
        return "", []
    text = normalize(raw)
    spans = []
    for row in _contents_rows(page):
        matches = list(re.finditer(r"(?<!\S)" + re.escape(row) + r"(?!\S)", text))
        if len(matches) == 1:
            spans.append(matches[0].span())
    return text, sorted(spans)


def _body_fragments(
    passage: Evidence, page_text: str, spans: list[tuple[int, int]]
) -> list[Evidence]:
    """Keep contiguous indexed excerpts outside the detected navigation rows."""
    start = passage.start
    if start is None:
        return [passage]
    end = start + len(passage.text)
    if not spans or page_text[start:end] != passage.text:
        return [passage]
    fragments = []
    cursor = start
    for left, right in [*spans, (end, end)]:
        if right <= cursor:
            continue
        text = page_text[cursor : min(left, end)]
        if excerpt := text.strip():
            start = cursor + len(text) - len(text.lstrip())
            fragments.append(replace(passage, text=excerpt, start=start))
        cursor = right
        if cursor >= end:
            break
    return fragments


def filter_contents(
    passages: list[Evidence], *, path_for: Callable[[str], Path]
) -> list[Evidence]:
    """Exclude contents rows from retrieved evidence using their stored source."""
    with ExitStack() as sources:
        opened: dict[str, pymupdf.Document | None] = {}
        layouts: dict[tuple[str, int], tuple[str, list[tuple[int, int]]]] = {}
        evidence = []
        for passage in passages:
            if passage.start is None:
                evidence.append(passage)
                continue
            document_id = passage.document_id
            if document_id not in opened:
                try:
                    opened[document_id] = sources.enter_context(
                        pymupdf.open(path_for(document_id))
                    )
                except (OSError, RuntimeError):
                    opened[document_id] = None
            key = (document_id, passage.page)
            if key not in layouts:
                pdf = opened[document_id]
                layouts[key] = ("", [])
                if pdf is not None and 1 <= passage.page <= pdf.page_count:
                    try:
                        layouts[key] = _contents_spans(pdf[passage.page - 1])
                    except (OSError, RuntimeError):
                        pass
            evidence.extend(_body_fragments(passage, *layouts[key]))
        return evidence
