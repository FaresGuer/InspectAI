"""Read bounded text PDFs and retain original page and token provenance."""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

import pymupdf

MAX_PAGES = 300
MAX_PAGE_CHARS = 40_000
MAX_CHUNKS = 512


@dataclass(frozen=True)
class PdfDocument:
    """Validated PDF identity with normalized text keyed by physical page number."""

    id: str
    name: str
    pages: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class Chunk:
    """A contiguous passage and its coordinates within a normalized page."""

    id: str
    page: int
    start: int
    end: int
    text: str


class TextTokenizer(Protocol):
    """Tokenizer operations needed to cut exact excerpts without re-decoding text."""

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Return content token character ranges."""
        ...

    def token_count(self, text: str) -> int:
        """Count content tokens, excluding model markers."""
        ...


def normalize(text: str) -> str:
    """Normalize PDF line breaks and spacing while preserving readable wording."""
    text = unicodedata.normalize("NFC", text).replace("\u00ad", "")
    return " ".join(text.split())


def read_pdf(path: Path, *, max_bytes: int) -> PdfDocument:
    """Read a local, unencrypted, text-based PDF within ingestion limits."""
    name = path.name
    if (
        path.suffix.lower() != ".pdf"
        or len(name) > 200
        or any(char in name for char in '\\/<>:"|?*')
        or any(unicodedata.category(char).startswith("C") for char in name)
    ):
        raise ValueError("A safe PDF filename is required")
    if not path.is_file():
        raise ValueError("PDF must be a regular file")
    with path.open("rb") as source:
        data = source.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("PDF exceeds the configured size limit")
    if re.match(rb"%PDF-\d\.\d[\r\n]", data) is None:
        raise ValueError("File has no PDF signature")
    pages = []
    chars = 0
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if not pdf.is_pdf or pdf.needs_pass or pdf.is_encrypted or pdf.is_repaired:
                raise ValueError("PDF must be valid and unencrypted")
            if not 1 <= pdf.page_count <= MAX_PAGES:
                raise ValueError(f"PDF must contain between 1 and {MAX_PAGES} pages")
            for number, page in enumerate(pdf, 1):
                raw = page.get_text(sort=True)
                chars += len(raw)
                if len(raw) > MAX_PAGE_CHARS or chars > 2_000_000:
                    raise ValueError("Extracted PDF text exceeds the size limit")
                if text := normalize(raw):
                    pages.append((number, text))
    except (RuntimeError, OSError) as error:
        raise ValueError("PDF text extraction failed") from error
    if not pages:
        raise ValueError("PDF has no extractable text")
    return PdfDocument(hashlib.sha256(data).hexdigest(), name, tuple(pages))


def chunk_document(
    document: PdfDocument,
    tokenizer: TextTokenizer,
    *,
    content_tokens: int,
    overlap: int,
) -> list[Chunk]:
    """Split pages by token offsets while preserving each excerpt verbatim."""
    if not 0 <= overlap < content_tokens:
        raise ValueError("Invalid chunk size or overlap")
    chunks = []
    for page, text in document.pages:
        offsets = tokenizer.offsets(text)
        first = 0
        while first < len(offsets):
            last = min(first + content_tokens, len(offsets))
            start = offsets[first][0]
            while last > first:
                end = offsets[last - 1][1]
                passage = text[start:end]
                if tokenizer.token_count(passage) <= content_tokens:
                    break
                last -= 1
            if last <= first:
                raise ValueError(
                    "A PDF passage could not be tokenized within the budget"
                )
            chunk_id = uuid5(
                NAMESPACE_URL, f"inspectai:{document.id}:{page}:{start}:{end}"
            )
            chunks.append(Chunk(str(chunk_id), page, start, end, passage))
            if len(chunks) > MAX_CHUNKS:
                raise ValueError(f"PDF exceeds the {MAX_CHUNKS}-chunk limit")
            if last == len(offsets):
                break
            first = max(first + 1, last - overlap)
    if not chunks:
        raise ValueError("PDF yielded no indexable tokens")
    return chunks
