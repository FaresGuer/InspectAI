"""Reproduce retrieval and answer-quality measurements on labeled PDFs."""

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import pymupdf
from pydantic import BaseModel, ConfigDict, Field

from inspectai_rag.answer import (
    EvidenceProvider,
    InspectionContext,
    ask,
    retrieval_query,
)
from inspectai_rag.config import RagSettings
from inspectai_rag.documents import PdfDocument, read_pdf
from inspectai_rag.embeddings import Embedder
from inspectai_rag.index import DocumentIndex, SourceKind


class DemoDocument(BaseModel):
    """Original fictional source text stored as reviewable page arrays."""

    model_config = ConfigDict(extra="forbid")
    filename: str = Field(pattern=r"^[a-z0-9_-]{1,60}\.pdf$")
    pages: list[str] = Field(min_length=1, max_length=10)


class Question(BaseModel):
    """Reference page and answer fragment, or a labeled unanswerable question."""

    model_config = ConfigDict(extra="forbid")
    id: str
    question: str = Field(min_length=1, max_length=800)
    document: str | None = None
    page: int | None = Field(None, ge=1)
    expected: str | list[str] | None = None
    context: InspectionContext | None = None


class DemoCorpus(BaseModel):
    """Versioned evaluation data read before any document ingestion."""

    model_config = ConfigDict(extra="forbid")
    provenance: str = Field(min_length=1, max_length=500)
    documents: list[DemoDocument] = Field(min_length=1, max_length=20)
    questions: list[Question] = Field(min_length=2, max_length=100)


class ManualCorpus(BaseModel):
    """A labeled benchmark for one immutable publisher PDF."""

    model_config = ConfigDict(extra="forbid")
    source_url: str = Field(pattern=r"^https://")
    provenance: str = Field(min_length=1, max_length=500)
    pdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    questions: list[Question] = Field(min_length=2, max_length=100)


def _read_labels(path: Path) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError("Evaluation corpus exceeds the size limit")
    return raw


def _matches_expected(question: Question, text: str) -> bool:
    if isinstance(question.expected, str):
        return (
            bool(question.expected) and question.expected.casefold() in text.casefold()
        )
    if not question.expected:
        return False
    return all(
        term.strip() and re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.I)
        for term in question.expected
    )


def _load_corpus(path: Path) -> tuple[DemoCorpus, str]:
    raw = _read_labels(path)
    corpus = DemoCorpus.model_validate_json(raw)
    pages = {doc.filename: doc.pages for doc in corpus.documents}
    if len(pages) != len(corpus.documents) or len(
        {q.id for q in corpus.questions}
    ) != len(corpus.questions):
        raise ValueError("Evaluation document names and question IDs must be unique")
    for question in corpus.questions:
        if (
            question.document is None
            and question.page is None
            and question.expected is None
        ):
            continue
        reference = pages.get(question.document)
        if (
            reference is None
            or question.page is None
            or question.page > len(reference)
            or not _matches_expected(question, reference[question.page - 1])
        ):
            raise ValueError(f"Invalid evaluation reference for {question.id}")
    if {q.document is None for q in corpus.questions} != {True, False}:
        raise ValueError("Evaluation needs answerable and unanswerable questions")
    return corpus, hashlib.sha256(raw).hexdigest()


def _load_manual(
    labels_path: Path, manual_path: Path, max_bytes: int
) -> tuple[ManualCorpus, PdfDocument, str]:
    raw = _read_labels(labels_path)
    labels = ManualCorpus.model_validate_json(raw)
    manual = read_pdf(manual_path, max_bytes=max_bytes)
    if labels.pdf_sha256 != manual.id:
        raise ValueError("PDF checksum differs from the labeled manual")
    if len({q.id for q in labels.questions}) != len(labels.questions):
        raise ValueError("Evaluation question IDs must be unique")
    if {q.page is None for q in labels.questions} != {True, False}:
        raise ValueError("Evaluation needs answerable and unanswerable questions")
    pages = dict(manual.pages)
    for question in labels.questions:
        if question.page is None:
            if question.expected or question.document:
                raise ValueError(f"Unexpected reference for {question.id}")
            question.expected = None
        else:
            if not _matches_expected(question, pages.get(question.page, "")):
                raise ValueError(f"Invalid manual reference for {question.id}")
            question.document = manual.name
    return labels, manual, hashlib.sha256(raw).hexdigest()


def _write_demo_pdf(path: Path, source: DemoDocument) -> None:
    with pymupdf.open() as pdf:
        for body in source.pages:
            page = pdf.new_page()
            if (
                page.insert_textbox(
                    pymupdf.Rect(48, 48, 547, 794),
                    f"SYNTHETIC DEMONSTRATION - fictional PCB documentation\n\n{body}",
                    fontsize=11,
                )
                < 0
            ):
                raise ValueError(f"Demo content exceeds one page: {source.filename}")
        pdf.save(path, no_new_id=True)


def evaluate(
    corpus_path: Path,
    output: Path,
    embedder: Embedder,
    settings: RagSettings,
    provider: EvidenceProvider | None,
    *,
    manual_path: Path | None = None,
    verifier: EvidenceProvider | None = None,
) -> dict:
    """Create an isolated index and write question-level traces and summary metrics."""
    max_bytes = settings.max_upload_size_mb * 1024**2
    source_kind: SourceKind = "technical" if manual_path else "synthetic"
    source_metadata = {}
    if manual_path is not None:
        labels, manual, digest = _load_manual(corpus_path, manual_path, max_bytes)
        provenance, questions = labels.provenance, labels.questions
        paths = [manual_path]
        source_metadata = {"pdf_sha256": manual.id, "source_url": labels.source_url}
        output.mkdir(parents=True, exist_ok=False)
    else:
        corpus, digest = _load_corpus(corpus_path)
        provenance, questions = corpus.provenance, corpus.questions
        output.mkdir(parents=True, exist_ok=False)
        pdf_dir = output / "pdfs"
        pdf_dir.mkdir()
        paths = []
        for source in corpus.documents:
            path = pdf_dir / source.filename
            _write_demo_pdf(path, source)
            paths.append(path)
    index = DocumentIndex(
        output / "qdrant",
        settings.qdrant_collection,
        embedder,
        chunk_size=settings.rag_chunk_size,
        overlap=settings.rag_chunk_overlap,
        max_bytes=max_bytes,
        rerank_pool=settings.rag_rerank_pool,
    )
    rows = []
    try:
        for path in paths:
            indexed = index.ingest(path, provenance, source_kind)
            if (
                source_metadata
                and indexed["document_id"] != source_metadata["pdf_sha256"]
            ):
                raise ValueError("Manual changed during indexing")
        for question in questions:
            params = {
                "limit": settings.rag_top_k,
                "min_score": settings.rag_min_score,
                "source_kind": source_kind,
            }
            shortlisted = None
            if provider is None:
                started = perf_counter()
                query = retrieval_query(question.question, question.context)
                retrieved = index.search(query, **params)
                retrieval_ms = (perf_counter() - started) * 1000
                answer = None
                generation_ms = None
            else:
                run = ask(
                    index,
                    provider,
                    question.question,
                    context=question.context,
                    sentence_limit=settings.rag_sentence_limit,
                    verifier=verifier,
                    min_question_coverage=settings.rag_min_question_coverage,
                    **params,
                )
                retrieved, answer = run.retrieved, run.answer
                shortlisted = run.shortlisted
                retrieval_ms, generation_ms = run.retrieval_ms, run.generation_ms
            rank = next(
                (
                    pos
                    for pos, item in enumerate(retrieved, 1)
                    if (item.document_name, item.page)
                    == (question.document, question.page)
                ),
                None,
            )
            citations = answer.citations if answer else []
            sources = {item.chunk_id: item for item in retrieved}
            grounded = [
                cited.excerpt in sources[cited.chunk_id].text
                if cited.chunk_id in sources
                else False
                for cited in citations
            ]
            correct = [
                (cited.document_name, cited.page) == (question.document, question.page)
                for cited in citations
            ]
            rows.append(
                {
                    "reference": question.model_dump(),
                    "rank": rank,
                    "retrieved": [asdict(item) for item in retrieved],
                    "answer": answer.model_dump() if answer else None,
                    "verbatim_citations": grounded,
                    "gold_page_citations": correct,
                    "expected_excerpt_found": any(
                        match and _matches_expected(question, cited.excerpt)
                        for match, cited in zip(correct, citations, strict=True)
                    ),
                    "shortlisted": None
                    if shortlisted is None
                    else [asdict(item) for item in shortlisted],
                    "shortlist_has_reference": None
                    if shortlisted is None
                    else any(
                        (item.document_name, item.page)
                        == (question.document, question.page)
                        and _matches_expected(question, item.text)
                        for item in shortlisted
                    ),
                    "retrieval_ms": retrieval_ms,
                    "generation_ms": generation_ms,
                }
            )
    finally:
        index.close()

    positive = [row for row in rows if row["reference"]["expected"] is not None]
    negative = [row for row in rows if row["reference"]["expected"] is None]
    summary = {
        **source_metadata,
        "corpus_sha256": digest,
        "embedding_identity": embedder.identity,
        "embedding_device": settings.embedding_device,
        "answerable": len(positive),
        "unanswerable": len(negative),
        "k": settings.rag_top_k,
        "cosine_threshold": None
        if settings.rag_rerank_pool
        else settings.rag_min_score,
        "rerank_pool": settings.rag_rerank_pool,
        "sentence_limit": settings.rag_sentence_limit,
        "min_question_coverage": settings.rag_min_question_coverage,
        "recall_at_k": mean(row["rank"] is not None for row in positive),
        "mrr_at_k": mean(1 / row["rank"] if row["rank"] else 0 for row in positive),
        "mean_retrieval_ms": mean(row["retrieval_ms"] for row in rows),
    }
    if provider is not None:
        grounded = [flag for row in rows for flag in row["verbatim_citations"]]
        correct = [flag for row in rows for flag in row["gold_page_citations"]]
        summary.update(
            {
                "ollama_model": settings.ollama_model,
                "ollama_num_gpu": settings.ollama_num_gpu,
                "verifier_model": settings.rag_verifier_model if verifier else None,
                "citations_returned": len(correct),
                "verbatim_groundedness": mean(grounded) if grounded else None,
                "citation_correctness": mean(correct) if correct else None,
                "answerable_expected_excerpt_rate": mean(
                    row["expected_excerpt_found"] for row in positive
                ),
                "answerable_abstention_rate": mean(
                    row["answer"]["abstained"] for row in positive
                ),
                "unanswerable_abstention_rate": mean(
                    row["answer"]["reason"]
                    in {
                        "no_relevant_sources",
                        "insufficient_evidence",
                        "unverified_evidence",
                    }
                    for row in negative
                ),
                "invalid_response_count": sum(
                    row["answer"]["reason"]
                    in {"invalid_citations", "invalid_verification"}
                    for row in rows
                ),
                "mean_generation_ms": mean(row["generation_ms"] for row in rows),
                "mean_total_ms": mean(
                    row["retrieval_ms"] + row["generation_ms"] for row in rows
                ),
            }
        )
        if settings.rag_sentence_limit:
            summary["answerable_shortlist_recall"] = mean(
                row["shortlist_has_reference"] for row in positive
            )
    for name, value in [("metrics.json", summary), ("predictions.json", rows)]:
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    return summary
