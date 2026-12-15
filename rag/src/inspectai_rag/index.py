"""Persistent local Qdrant index for PDF passages."""

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models

from inspectai_rag.contracts import SourceKind
from inspectai_rag.documents import chunk_document, read_pdf
from inspectai_rag.embeddings import Embedder
from inspectai_rag.reranking import rerank_passages

DOCUMENT_ID = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Evidence:
    """One retrieved passage with immutable citation metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    page: int
    text: str
    provenance: str
    source_kind: SourceKind
    score: float
    start: int | None = None


def _equals(field: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


class DocumentIndex:
    """Index and query PDF passages in one versioned local Qdrant collection."""

    def __init__(
        self,
        path: Path,
        collection: str,
        embedder: Embedder,
        *,
        chunk_size: int,
        overlap: int,
        max_bytes: int,
        rerank_pool: int = 0,
        passage_filter: Callable[[list[Evidence]], list[Evidence]] | None = None,
    ) -> None:
        self.embedder = embedder
        if not 0 <= rerank_pool <= 50:
            raise ValueError("Rerank pool must be between 0 and 50")
        self.rerank_pool = rerank_pool
        self.passage_filter = passage_filter
        self.content_tokens = (
            min(chunk_size, embedder.sequence_limit) - embedder.special_tokens
        )
        if not 0 <= overlap < self.content_tokens:
            raise ValueError("Chunk overlap exceeds the encoder's content token budget")
        self.overlap = overlap
        self.max_bytes = max_bytes
        fingerprint = f"v1:{embedder.identity}:{self.content_tokens}:{overlap}"
        suffix = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:16]
        self.collection = f"{collection}_{suffix}"
        self.client = QdrantClient(path=str(path))
        try:
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection,
                    vectors_config=models.VectorParams(
                        size=embedder.dimension, distance=models.Distance.COSINE
                    ),
                )
        except Exception:
            self.client.close()
            raise

    def close(self) -> None:
        """Release the local Qdrant storage lock."""
        self.client.close()

    def _count(self, document_id: str) -> int:
        return self.client.count(
            self.collection,
            count_filter=models.Filter(must=[_equals("document_id", document_id)]),
            exact=True,
        ).count

    def ingest(
        self,
        path: Path,
        provenance: str,
        source_kind: SourceKind,
        *,
        replace_metadata: bool = False,
    ) -> dict:
        """Validate, embed, and index a PDF once per file hash."""
        provenance = provenance.strip()
        if not 1 <= len(provenance) <= 500 or source_kind not in {
            "technical",
            "synthetic",
        }:
            raise ValueError("Provide document provenance and its source kind")
        document = read_pdf(path, max_bytes=self.max_bytes)
        chunks = chunk_document(
            document,
            self.embedder,
            content_tokens=self.content_tokens,
            overlap=self.overlap,
        )
        count = self._count(document.id)
        result = {
            "document_id": document.id,
            "chunks": len(chunks),
            "duplicate": count == len(chunks),
        }
        if result["duplicate"] and not replace_metadata:
            return result
        points = []
        for start in range(0, len(chunks), 16):
            batch = chunks[start : start + 16]
            vectors = self.embedder.passages([chunk.text for chunk in batch])
            for chunk, vector in zip(batch, vectors, strict=True):
                points.append(
                    models.PointStruct(
                        id=chunk.id,
                        vector=vector,
                        payload={
                            "document_id": document.id,
                            "document_name": document.name,
                            "chunk_id": chunk.id,
                            "page": chunk.page,
                            "start": chunk.start,
                            "end": chunk.end,
                            "text": chunk.text,
                            "provenance": provenance,
                            "source_kind": source_kind,
                            "chunk_count": len(chunks),
                        },
                    )
                )
        # A retry replaces the same stable point IDs if a local write was interrupted.
        self.client.upsert(self.collection, points=points, wait=True)
        return result

    def delete(self, document_id: str) -> int:
        """Remove only the points belonging to the requested exact document hash."""
        if DOCUMENT_ID.fullmatch(document_id) is None:
            raise ValueError("Invalid document ID")
        count = self._count(document_id)
        if count:
            self.client.delete(
                self.collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(must=[_equals("document_id", document_id)])
                ),
                wait=True,
            )
        return count

    def search(
        self,
        question: str,
        *,
        limit: int,
        min_score: float,
        document_ids: tuple[str, ...] = (),
        source_kind: SourceKind | None = None,
        rerank_pool: int | None = None,
    ) -> list[Evidence]:
        """Filter scoped cosine results or rerank a wider candidate pool."""
        pool = self.rerank_pool if rerank_pool is None else rerank_pool
        if not 1 <= limit <= 10 or not 0 <= min_score <= 1:
            raise ValueError("Invalid retrieval limit or threshold")
        if pool and not limit <= pool <= 50:
            raise ValueError("Rerank pool must be between the result limit and 50")
        if any(DOCUMENT_ID.fullmatch(doc) is None for doc in document_ids):
            raise ValueError("Invalid document ID filter")
        if source_kind not in {None, "technical", "synthetic"}:
            raise ValueError("Invalid source kind filter")
        must = []
        if document_ids:
            must.append(
                models.FieldCondition(
                    key="document_id", match=models.MatchAny(any=list(document_ids))
                )
            )
        if source_kind:
            must.append(_equals("source_kind", source_kind))
        points = self.client.query_points(
            self.collection,
            query=self.embedder.query(question),
            query_filter=models.Filter(must=must) if must else None,
            limit=pool or limit,
            with_payload=True,
            score_threshold=None if pool else min_score,
        ).points
        complete = {}
        results = []
        for point in points:
            payload = point.payload
            doc = payload["document_id"]
            if doc not in complete:
                complete[doc] = self._count(doc) == payload["chunk_count"]
            if complete[doc]:
                results.append(
                    Evidence(
                        chunk_id=payload["chunk_id"],
                        document_id=doc,
                        document_name=payload["document_name"],
                        page=payload["page"],
                        text=payload["text"],
                        provenance=payload["provenance"],
                        source_kind=payload["source_kind"],
                        score=point.score,
                        start=payload.get("start"),
                    )
                )
        if self.passage_filter is not None:
            results = self.passage_filter(results)
        return (rerank_passages(question, results) if pool else results)[:limit]
