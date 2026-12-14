"""Lexical reranking of a bounded dense retrieval shortlist."""

import re
from collections import Counter
from math import log1p
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inspectai_rag.index import Evidence

TOKEN = re.compile(r"[^\W_]+")


def rerank_passages(question: str, passages: list["Evidence"]) -> list["Evidence"]:
    """Fuse cosine order with BM25 ranks computed over the retrieved passages."""
    query = set(TOKEN.findall(question.casefold()))
    if not query or not passages:
        return passages

    counts = [Counter(TOKEN.findall(passage.text.casefold())) for passage in passages]
    lengths = [terms.total() for terms in counts]
    average_length = max(1, sum(lengths) / len(lengths))
    document_frequency = Counter(
        term for terms in counts for term in query.intersection(terms)
    )
    weights = {
        term: log1p((len(passages) - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in sorted(document_frequency.items())
    }
    lexical_scores = []
    for terms, length in zip(counts, lengths, strict=True):
        normalization = 1.2 * (0.25 + 0.75 * length / average_length)
        score = sum(
            weight * terms[term] * 2.2 / (terms[term] + normalization)
            for term, weight in weights.items()
            if terms[term]
        )
        lexical_scores.append(score)

    lexical_order = sorted(
        (index for index, score in enumerate(lexical_scores) if score > 0),
        key=lexical_scores.__getitem__,
        reverse=True,
    )
    fused = [1 / (10 + rank) for rank in range(1, len(passages) + 1)]
    for rank, index in enumerate(lexical_order, 1):
        fused[index] += 1 / (10 + rank)
    return [
        passages[index]
        for index in sorted(range(len(passages)), key=fused.__getitem__, reverse=True)
    ]
